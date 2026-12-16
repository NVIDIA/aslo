# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CUDA GPU device-code disassembler (PTX + SASS via cuobjdump).

Task-agnostic: operates on an explicit compiled object path handed in by the
caller (e.g. a `.cu.o` or a cubin/executable), with no project specifics, so it
can be reused across tasks.

This is NVIDIA GPU *device* disassembly (PTX intermediate + SASS machine ISA),
not host/x86 disassembly. It is read-only (`cuobjdump`), needs no GPU and no
sudo, and never runs the kernel -- so it is cheap and safe to call alongside a
timing run.
"""

import os
import re
import shutil
import subprocess
from typing import Optional

from mcp_utils.helpers import save_report, timeout_output


# Fallback SASS arch when GPU compute-capability probing fails. Containers
# commonly build fatbins for sm_90 (Hopper) and sm_120 (Blackwell);
# detect_cuda_arch() picks the one matching the GPU actually running the eval.
CUDA_DISASM_ARCH_FALLBACK = "sm_90"

_CUDA_ARCH_CACHE: Optional[str] = None


def detect_cuda_arch() -> str:
    """Return the SASS arch (e.g. "sm_90") of the GPU running the eval.

    A fatbin may embed several arches (e.g. sm_90 + sm_120); cuobjdump extracts
    one, so disassembly should target whichever GPU actually runs here. Probes
    nvidia-smi compute capability, caches the result, and falls back to
    CUDA_DISASM_ARCH_FALLBACK if the probe fails.
    """
    global _CUDA_ARCH_CACHE
    if _CUDA_ARCH_CACHE:
        return _CUDA_ARCH_CACHE
    arch = None
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30,
        )
        if r.returncode == 0 and r.stdout.strip():
            cap = r.stdout.strip().splitlines()[0].strip()  # e.g. "9.0"
            major, _, minor = cap.partition(".")
            arch = f"sm_{int(major)}{int(minor or 0)}"
    except Exception:
        arch = None
    _CUDA_ARCH_CACHE = arch or CUDA_DISASM_ARCH_FALLBACK
    return _CUDA_ARCH_CACHE


# Register spills are local-memory traffic (LDL/STL), flagged separately
# because they usually signal register pressure. This set is exhaustive.
_SPILL_OPCODES = ("LDL", "STL")

# Display order for the functional-category breakdown.
_CATEGORY_ORDER = ("tensor", "fp", "int", "convert", "logic/move", "compare",
                   "memory", "control", "uniform", "other")

# Explicit memberships for opcodes whose category isn't obvious from a prefix.
_MOVE_SREG = {"S2R", "S2UR", "R2UR", "R2P", "P2R", "R2B", "B2R", "CS2R", "R2C"}
_MEMORY_OPS = {"LDS", "STS", "ATOMS", "LDSM", "LDGSTS", "LDG", "STG", "LD", "ST",
               "ATOM", "ATOMG", "RED", "REDG", "LDC", "LDCU", "LDL", "STL",
               "CCTL", "CCTLL", "CCTLT", "MEMBAR", "ERRBARRIER"}
_CONTROL_OPS = {"BRA", "BRX", "JMP", "JMX", "CALL", "CAL", "RET", "EXIT", "BAR",
                "DEPBAR", "BSSY", "BSYNC", "WARPSYNC", "YIELD", "NANOSLEEP",
                "KILL", "BREAK", "BPT", "RTT", "FENCE", "ENDCOLLECTIVE",
                "ACQBULK", "ELECT", "PBK", "PCNT", "SSY", "SYNC", "BMOV",
                "RPCMOV", "NOP"}
_LOGIC_OPS = {"LOP3", "LOP", "SHF", "SHL", "SHR", "PRMT", "BFE", "BFI", "FLO",
              "POPC", "BREV", "MOV", "SEL", "SHFL", "BMSK", "PLOP3"}


def _classify_opcode(op: str) -> str:
    """Map a base SASS opcode to a universal functional category.

    Task-agnostic: groups by GPU functional unit, not by any kernel's meaning.
    Anything unrecognized falls to "other" (and is itemized in the summary), so
    coverage is total and a new ISA opcode is surfaced rather than hidden.
    """
    if "MMA" in op:                      # tensor cores: HMMA/IMMA/UTCMMA/...
        return "tensor"
    if op in _MOVE_SREG:                 # S2R/P2R/... look like X2Y but are moves
        return "logic/move"
    if re.match(r"^[A-Z]2[A-Z]", op):    # precision converts: I2F/F2I/F2FP/...
        return "convert"
    if "SETP" in op or op.endswith("SET") or op.endswith("SET2") \
            or op in {"VOTE", "VOTEU", "MATCH", "REDUX"}:
        return "compare"
    if op in _MEMORY_OPS:
        return "memory"
    if op in _CONTROL_OPS:
        return "control"
    if op.startswith("U") and len(op) > 1:   # Blackwell uniform datapath
        return "uniform"
    if op in _LOGIC_OPS:
        return "logic/move"
    if op == "MUFU" or op[:1] in {"H", "F", "D"}:   # half/single/double float
        return "fp"
    if op[:1] in {"I", "V"} or op == "LEA":          # integer + video (+ LEA)
        return "int"
    return "other"


def cuda_disasm_run(obj_path: str, *, arch: str = "sm_120", mode: str = "both",
                    function: Optional[str] = None, annotate_source: bool = False,
                    timeout: int = 300) -> dict:
    """Disassemble a compiled CUDA object. Returns a dict of raw text sections.

    mode: "sass", "ptx", or "both" (default). PTX is read directly from the
    object (the build embeds it via code=[compute_*,sm_*]); no recompile.
    SASS is demangled through c++filt when available.
    function: optional mangled-symbol filter (cuobjdump -fun); default None
    dumps every kernel in the object.
    annotate_source: if True, additionally produce a source-line-annotated SASS
    via `cuobjdump -xelf` + `nvdisasm -g` (requires the object to be built with
    --generate-line-info). `cuobjdump -sass` itself cannot emit source markers.

    Returns {"sass": <text|None>, "sass_annotated": <text|None>,
    "ptx": <text|None>, "res_usage": <text|None>, "errors": [<str>, ...]}.
    "sass" is always the cuobjdump disassembly used for the structured summary;
    "sass_annotated" (when available) is the source-mapped nvdisasm output.
    """
    result: dict = {"sass": None, "sass_annotated": None, "ptx": None,
                    "res_usage": None, "errors": []}

    cuobjdump = shutil.which("cuobjdump")
    if not cuobjdump:
        result["errors"].append("cuobjdump not found on PATH")
        return result
    cppfilt = shutil.which("c++filt")

    arch_flag = ["-arch", arch] if arch else []
    fun_flag = ["-fun", function] if function else []

    want_sass = mode in ("sass", "both")
    want_ptx = mode in ("ptx", "both")

    # Resource usage is the cheapest high-signal data; always collect it.
    res_rc, res_out = _run([cuobjdump, "-res-usage"] + arch_flag + [obj_path], timeout)
    if res_rc == 0:
        result["res_usage"] = _demangle(res_out, cppfilt)
    else:
        result["errors"].append(f"cuobjdump -res-usage exit {res_rc}: {res_out[:500]}")

    if want_sass:
        rc, out = _run([cuobjdump, "-sass"] + arch_flag + fun_flag + [obj_path], timeout)
        if rc == 0:
            result["sass"] = _demangle(out, cppfilt)
        else:
            result["errors"].append(f"cuobjdump -sass exit {rc}: {out[:500]}")
        if annotate_source:
            annotated, err = _annotated_sass(obj_path, arch, cuobjdump, cppfilt, timeout)
            if annotated:
                result["sass_annotated"] = annotated
            elif err:
                result["errors"].append(err)

    if want_ptx:
        rc, out = _run([cuobjdump, "-ptx"] + arch_flag + fun_flag + [obj_path], timeout)
        if rc == 0:
            result["ptx"] = _demangle(out, cppfilt)
        else:
            result["errors"].append(f"cuobjdump -ptx exit {rc}: {out[:500]}")

    return result


def cuda_disasm_profile(obj_path: str, sass_path: str, ptx_path: str, *,
                        arch: str = "sm_120", mode: str = "both",
                        function: Optional[str] = None,
                        annotate_source: bool = False, timeout: int = 300) -> str:
    """Disassemble, write full SASS/PTX to separate files, return a summary.

    The full dumps are written to sass_path / ptx_path (greppable, NOT returned
    inline). The returned string is a compact per-kernel summary (resource
    usage, instruction count, spill markers, a functional-category breakdown,
    and the full opcode histogram) plus breadcrumbs to the files -- so the agent
    gets the signal without flooding its context.

    annotate_source: when True (and the object was built with line info), the
    SASS file is the source-annotated nvdisasm output (with "//## File ..., line
    N" markers); the summary stats still come from the cuobjdump disassembly.
    """
    run = cuda_disasm_run(obj_path, arch=arch, mode=mode, function=function,
                          annotate_source=annotate_source, timeout=timeout)

    breadcrumbs = []
    sass_for_file = run.get("sass_annotated") or run.get("sass")
    if sass_for_file:
        save_report(sass_for_file, sass_path)
        annotated = run.get("sass_annotated") is not None
        hint = ("source-interleaved: each instr is preceded by '//## File ..., line N  |  <source>'; grep a source snippet or an opcode (e.g. spills LDL/STL, barriers BAR)"
                if annotated else
                "grep any opcode from the histogram, e.g. spills LDL/STL or barriers BAR")
        breadcrumbs.append(f"Full SASS: {sass_path}  ({hint})")
    if run.get("ptx"):
        save_report(run["ptx"], ptx_path)
        breadcrumbs.append(f"Full PTX:  {ptx_path}")

    summary = cuda_disasm_summarize(run)

    parts = []
    if summary:
        parts.append(summary)
    else:
        parts.append("## CUDA disasm\n(no parseable kernels in object)")
    if run.get("errors"):
        parts.append("Warnings:\n" + "\n".join(f"  - {e}" for e in run["errors"]))
    if breadcrumbs:
        parts.append("\n".join(breadcrumbs))
    if not breadcrumbs:
        parts.append("No disassembly produced (see warnings above).")
    return "\n\n".join(parts)


def cuda_disasm_summarize(run_result: dict) -> Optional[str]:
    """Build a compact per-kernel summary from a cuda_disasm_run() result.

    Per kernel: REG/STACK/SHARED/LOCAL (from -res-usage), SASS instruction
    count, spill markers, a universal functional-category breakdown (tensor /
    fp / int / convert / ... summing to the total, with unrecognized opcodes
    itemized under "other"), and the FULL opcode histogram. Coverage is total
    and task-agnostic -- any newly introduced instruction is always visible.
    """
    try:
        res = _parse_res_usage(run_result.get("res_usage") or "")
        sass_kernels = _parse_sass_kernels(run_result.get("sass") or "")
        ptx_entries = _parse_ptx_entries(run_result.get("ptx") or "")

        names = []
        for n in list(res.keys()) + list(sass_kernels.keys()):
            if n not in names:
                names.append(n)
        if not names:
            return None

        lines = ["## CUDA disasm summary", ""]
        for name in names:
            lines.append(f"### Kernel: {name}")
            ru = res.get(name)
            if ru:
                lines.append(
                    f"  Resources: REG={ru.get('REG','?')} "
                    f"STACK={ru.get('STACK','?')} "
                    f"SHARED={ru.get('SHARED','?')} "
                    f"LOCAL={ru.get('LOCAL','?')}")
            sk = sass_kernels.get(name)
            if sk:
                total = sk["total"]
                spills = sk["spills"]
                lines.append(f"  SASS instructions: {total}")
                if spills:
                    lines.append("  SPILLS DETECTED: "
                                 + ", ".join(f"{op}={c}" for op, c in spills.items()))
                else:
                    lines.append("  Spills: none (no LDL/STL)")
                # Functional-category breakdown: every instruction rolls up into
                # a universal category, so low-frequency but important ops (e.g.
                # tensor-core MMA) stay visible. Categories sum to the total;
                # unrecognized opcodes land in "other" and are itemized below.
                counts = sk["counts"]
                cats: dict = {}
                other_ops: dict = {}
                for op, c in counts.items():
                    cat = _classify_opcode(op)
                    cats[cat] = cats.get(cat, 0) + c
                    if cat == "other":
                        other_ops[op] = c
                present = [(cat, cats[cat]) for cat in _CATEGORY_ORDER if cats.get(cat)]
                cat_sum = sum(cats.values())
                check = "ok" if cat_sum == total else f"MISMATCH vs {total}"
                if present:
                    lines.append("  By category: "
                                 + ", ".join(f"{cat}={n}" for cat, n in present)
                                 + f"  (sum={cat_sum} {check})")
                if other_ops:
                    ordered_other = sorted(other_ops.items(), key=lambda kv: (-kv[1], kv[0]))
                    lines.append("  Uncategorized (other): "
                                 + ", ".join(f"{op}={n}" for op, n in ordered_other))
                # Full histogram: every opcode + count -- the absolute ground
                # truth beneath the categories.
                if counts:
                    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
                    lines.append(f"  Full opcode histogram ({len(ordered)} distinct): "
                                 + ", ".join(f"{op}={c}" for op, c in ordered))
            if name in ptx_entries:
                lines.append(f"  PTX instructions: {ptx_entries[name]}")
            lines.append("")

        return "\n".join(lines).rstrip()
    except Exception:
        return None


_ANNO_TEXT_RE = re.compile(r"\.text\.([A-Za-z_$][\w$]*)")
# A real `.section` directive line. Anchored so that `.sectionflags` /
# `.sectioninfo` directives and spliced source text that merely mentions
# ".section" (e.g. `hdr.sectionId`) are not mistaken for section boundaries.
_ANNO_SECTION_RE = re.compile(r"^\s*\.section\s")
_ANNO_INSTR_RE = re.compile(r"/\*([0-9a-fA-F]+)\*/\s*(.*?)\s*;?\s*$")


def parse_annotated_sass(text: str) -> dict:
    """Parse source-annotated SASS into structured per-kernel instructions.

    Input is the `sass_annotated` text produced by cuda_disasm_run(): the
    `nvdisasm -g` disassembly with source text spliced onto each `//## File
    "...", line N` marker (see _splice_source). Output is task-agnostic and lets
    a profiler fuse per-instruction data onto it (see
    ncu.merge_sampling_with_annotated_sass).

    Returns {kernel_name: [{"addr","sass","file","line","source"}, ...]} in
    program (address) order. `addr` is the relative hex offset string (e.g.
    "0a30"); `file`/`line` come from the nearest preceding marker (None before
    the first one); `source` is the spliced source snippet after "  |  "
    (empty when nvdisasm emitted no line info or the file was unreadable).
    """
    out: dict = {}
    if not text:
        return out
    cur = None
    cur_file = None
    cur_line = None
    cur_src = ""
    for ln in text.splitlines():
        t = _ANNO_TEXT_RE.search(ln)
        is_section = bool(_ANNO_SECTION_RE.match(ln))
        # Any other section (.nv.global.init, .nv.shared.*, .nv.constant*, ...)
        # ends the current kernel: what follows is data, not that kernel's code.
        if is_section and not t:
            cur = None
            cur_file, cur_line, cur_src = None, None, ""
            continue
        # A kernel boundary is the section directive or the section label, not
        # the decorative "//---- .text.NAME ----" banner (which setdefault would
        # dedupe anyway, but we skip it to avoid resetting source state).
        if t and (is_section or ln.rstrip().endswith(":")):
            cur = t.group(1)
            out.setdefault(cur, [])
            cur_file, cur_line, cur_src = None, None, ""
            continue
        m = _FILE_MARKER_RE.search(ln)
        if m:
            cur_file = m.group(1)
            cur_line = int(m.group(2))
            cur_src = ln.split("|", 1)[1].strip() if "|" in ln else ""
            continue
        im = _ANNO_INSTR_RE.search(ln)
        if im and cur is not None and im.group(2).strip():
            # nvdisasm stamps the same /*addr*/ comment on data as on code. A
            # data section's rows must never land on a kernel -- a header-only
            # constant table (cuFFTDx's twiddle LUTs, cuPHY's CRC LUTs: tens of
            # thousands of ".byte 0x.., ..." lines) swamps the real
            # instructions and breaks the join against a profiler's instruction
            # rows. The non-.text section check above already ends the kernel;
            # this is the backstop for data emitted without a section directive
            # we recognize. Assembler directives always start with '.'; SASS
            # opcodes never do.
            if im.group(2).lstrip().startswith("."):
                continue
            out[cur].append({
                "addr": im.group(1),
                "sass": im.group(2).strip(),
                "file": cur_file,
                "line": cur_line,
                "source": cur_src,
            })
    return {k: v for k, v in out.items() if v}


# ---------------------------------------------------------------------------
# Kernel-name helpers (shared with ncu_source + the task servers)
# ---------------------------------------------------------------------------


def kernel_base_name(raw: str) -> str:
    """Reduce a (possibly demangled) symbol to its bare kernel name.

    Drops a leading ``void``, template args (``<...>``), the argument list
    (``(...)``), and any namespace/class qualification -- e.g.
    ``void cuphy::channel_eq<float>(...)`` -> ``channel_eq``. A mangled symbol
    (no template/paren/namespace structure) passes through unchanged, so callers
    should demangle first (see :func:`demangle_symbols`) when they need the base.
    """
    return _clean_name(raw)


def demangle_symbols(symbols: list) -> list:
    """Demangle a list of C++ symbols via c++filt (one symbol per line).

    Order-preserving with exactly one output per input. Falls back to the raw
    symbols when c++filt is missing, errors, or returns a mismatched line count,
    so ``extern "C"`` / already-demangled names pass through unchanged.
    """
    syms = list(symbols)
    if not syms:
        return []
    cppfilt = shutil.which("c++filt")
    if not cppfilt:
        return syms
    try:
        r = subprocess.run([cppfilt], input="\n".join(syms),
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                           text=True, timeout=60)
    except Exception:
        return syms
    if r.returncode != 0 or not r.stdout.strip():
        return syms
    out = r.stdout.splitlines()
    return out if len(out) == len(syms) else syms


def kernel_filter_names(symbols: list) -> list:
    """Reduce raw ``.text.<symbol>`` names to deduped demangled base names.

    ncu's ``--kernel-id ::regex:...`` matches the demangled function base, not
    the mangled symbol, so a device-kernel filter must be built from these.
    Order-preserving and de-duplicated; ``extern "C"`` symbols pass through.
    """
    out: list = []
    for name in demangle_symbols(list(symbols)):
        base = kernel_base_name(name)
        if base and base not in out:
            out.append(base)
    return out


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _run(cmd: list[str], timeout: int) -> tuple[int, str]:
    try:
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, timeout=timeout)
        return r.returncode, r.stdout
    except subprocess.TimeoutExpired as e:
        return -1, timeout_output(e) + f"\n[timed out after {timeout}s]"
    except Exception as e:  # pragma: no cover - defensive
        return -1, str(e)


def _annotated_sass(obj_path: str, arch: str, cuobjdump: str,
                    cppfilt: Optional[str], timeout: int) -> tuple:
    """Source-line-annotated SASS via cuobjdump -xelf + nvdisasm -g.

    `cuobjdump -sass` has no line-info option, so to get "//## File ..., line N"
    markers we extract the arch-matching cubin and run `nvdisasm -g` on it. The
    object must have been built with --generate-line-info. Returns
    (annotated_text, None) or (None, error_reason).
    """
    nvdisasm = shutil.which("nvdisasm")
    if not nvdisasm:
        return None, "nvdisasm not found on PATH (no source-annotated SASS)"
    import glob
    import tempfile
    tmpdir = tempfile.mkdtemp(prefix="cuda_disasm_")
    try:
        # cuobjdump -xelf writes the extracted cubins into CWD, so run it inside
        # the temp dir to avoid littering the caller's workspace. obj_path is
        # absolute, so it resolves regardless of cwd.
        rc, out = _run_cwd([cuobjdump, "-xelf", "all", obj_path], tmpdir, timeout)
        cubins = sorted(glob.glob(os.path.join(tmpdir, f"*.{arch}.cubin")))
        if not cubins:
            return None, f"no {arch} cubin extracted for annotated SASS "\
                         f"(cuobjdump -xelf exit {rc}: {out[:200]})"
        rc, out = _run([nvdisasm, "-g", cubins[0]], timeout)
        if rc != 0:
            return None, f"nvdisasm -g exit {rc}: {out[:300]}"
        # Drop the leading .debug_line / .nv_debug_line_sass data dumps; keep
        # from the first code section so the file is just annotated assembly.
        lines = out.splitlines()
        start = next((i for i, ln in enumerate(lines) if ".text." in ln), 0)
        trimmed = "\n".join(lines[start:])
        return _splice_source(_demangle(trimmed, cppfilt)), None
    except Exception as e:  # pragma: no cover - defensive
        return None, f"annotated SASS failed: {e}"
    finally:
        import shutil as _sh
        _sh.rmtree(tmpdir, ignore_errors=True)


_FILE_MARKER_RE = re.compile(r'//## File "(.+?)", line (\d+)')


def _splice_source(text: str) -> str:
    """Append the actual source text to each nvdisasm `//## File ..., line N`
    marker (objdump -S style), reading the referenced files from disk.

    nvdisasm only emits the file:line reference, not the code, so we splice in
    the real line as `... line N  |  <source>`. Each file is read once and
    cached; markers whose file is unreadable or whose line is out of range are
    left untouched.
    """
    cache: dict = {}

    def source_line(path: str, n: int) -> Optional[str]:
        if path not in cache:
            try:
                with open(path, "r", errors="replace") as f:
                    cache[path] = f.read().splitlines()
            except OSError:
                cache[path] = None
        lines = cache[path]
        if not lines or n < 1 or n > len(lines):
            return None
        return lines[n - 1].strip()

    out = []
    for ln in text.splitlines():
        m = _FILE_MARKER_RE.search(ln)
        if m:
            src = source_line(m.group(1), int(m.group(2)))
            if src:
                ln = f"{ln}  |  {src}"
        out.append(ln)
    return "\n".join(out)


def _run_cwd(cmd: list[str], cwd: str, timeout: int) -> tuple[int, str]:
    try:
        r = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, timeout=timeout)
        return r.returncode, r.stdout
    except Exception as e:  # pragma: no cover - defensive
        return -1, str(e)


def _demangle(text: str, cppfilt: Optional[str]) -> str:
    if not cppfilt or not text:
        return text
    try:
        r = subprocess.run([cppfilt], input=text, stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL, text=True, timeout=60)
        return r.stdout if r.returncode == 0 and r.stdout else text
    except Exception:
        return text


def _clean_name(raw: str) -> str:
    """Reduce a (possibly demangled) symbol to a short readable kernel name."""
    name = raw.strip()
    # An anonymous namespace demangles as "(anonymous namespace)::" (c++filt)
    # or "<unnamed>::" (ncu, nsys); either would be cut as args/template args.
    name = re.sub(r"(\(anonymous namespace\)|<unnamed>)::", "", name)
    name = re.sub(r"^void\s+", "", name)
    name = re.sub(r"<.*", "", name)   # drop template args
    name = re.sub(r"\(.*", "", name)  # drop function args
    parts = name.rsplit("::", 1)
    return (parts[-1] if parts else name).strip()


def _parse_res_usage(text: str) -> dict:
    """Parse `cuobjdump -res-usage` into {clean_name: {REG,STACK,SHARED,LOCAL}}."""
    out: dict = {}
    if not text:
        return out
    cur = None
    for line in text.splitlines():
        fm = re.search(r"Function\s+(.+?):\s*$", line.strip())
        if fm:
            cur = _clean_name(fm.group(1))
            out.setdefault(cur, {})
            continue
        if cur is None:
            continue
        for key in ("REG", "STACK", "SHARED", "LOCAL"):
            m = re.search(rf"\b{key}:(\d+)", line)
            if m:
                out[cur][key] = m.group(1)
    return {k: v for k, v in out.items() if v}


def _parse_sass_kernels(text: str) -> dict:
    """Parse `cuobjdump -sass` into per-kernel instruction stats.

    Returns {clean_name: {total, spills, buckets, top}}.
    """
    out: dict = {}
    if not text:
        return out

    # Split into per-function blocks on the cuobjdump "Function : <name>" header.
    blocks = re.split(r"^\s*(?:Function|Kernel)\s*:\s*(.+?)\s*$", text, flags=re.MULTILINE)
    # blocks = [pre, name1, body1, name2, body2, ...]
    for i in range(1, len(blocks), 2):
        name = _clean_name(blocks[i])
        body = blocks[i + 1] if i + 1 < len(blocks) else ""
        stats = _sass_block_stats(body)
        if stats["total"]:
            out[name] = stats

    if not out:
        # No function headers (e.g. -fun filtered or unusual format): treat
        # the whole text as a single anonymous block if it has instructions.
        stats = _sass_block_stats(text)
        if stats["total"]:
            out["(object)"] = stats
    return out


def _sass_block_stats(body: str) -> dict:
    """Count SASS instructions + full opcode histogram in one function body.

    `counts` is the complete per-opcode histogram (every opcode that appears),
    so coverage is total -- a worker introducing a new instruction always shows
    up there. `highlights` is just a curated convenience subset; `spills` is
    exhaustive by definition (spills are always LDL/STL).
    """
    counts: dict = {}
    total = 0
    # SASS instruction lines look like:  /*0010*/  @!P0 IMAD.MOV ... ;
    for m in re.finditer(r"/\*[0-9a-fA-F]+\*/\s*(?:@!?\w+\s+)?([A-Z][A-Z0-9_.]*)",
                         body):
        op = m.group(1).split(".")[0]
        counts[op] = counts.get(op, 0) + 1
        total += 1

    spills = {op: counts[op] for op in _SPILL_OPCODES if counts.get(op)}
    return {"total": total, "spills": spills, "counts": counts}


def _parse_ptx_entries(text: str) -> dict:
    """Map PTX .entry kernel name -> instruction count in its body.

    Counts `;`-terminated PTX instructions inside the body braces. The body's
    opening `{` sits several lines below the `.entry` line (after the param
    list), so brace-depth tracking only starts once the first `{` is seen.
    """
    out: dict = {}
    if not text:
        return out
    lines = text.splitlines()
    for idx, line in enumerate(lines):
        m = re.search(r"\.entry\s+([A-Za-z_$][\w$]*)", line)
        if not m:
            continue
        name = _clean_name(m.group(1))
        depth = 0
        started = False
        instrs = 0
        for j in range(idx, len(lines)):
            body_line = lines[j]
            opens = body_line.count("{")
            closes = body_line.count("}")
            if opens:
                started = True
            if started:
                depth += opens - closes
                # PTX instructions/directives end in ';'; skip label lines.
                if ";" in body_line:
                    instrs += body_line.count(";")
                if depth <= 0:
                    break
        out[name] = instrs
    return out
