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

"""Source-level correlation of Nsight Compute (ncu) PC sampling.

Standalone from ncu.py (the full-report runner/summarizer): this module turns a
saved ncu report's per-instruction warp-stall PC sampling into "which source
line / SASS instruction costs cycles, and why." It pairs ncu's per-instruction
sample counts with the source-annotated SASS produced by
cuda_disasm.parse_annotated_sass(), so the only shared contract is that
structured-SASS dict shape -- there is no overlap with ncu.py's section parsing.

Task-agnostic: the caller supplies the report path and the structured SASS; the
merge writes nothing and references no project specifics.
"""

import csv
import io
import re
import shutil
import subprocess
from typing import Optional

from mcp_utils.cuda_disasm import demangle_symbols, kernel_base_name


def ncu_source_rows(rep_path: str, timeout: int = 300) -> tuple[dict, Optional[str]]:
    """Extract per-instruction PC-sampling rows from a saved ncu report.

    Imports the report's Source page as CSV (`--page source --print-source
    sass`) and parses the per-instruction warp-state sample counts. Samples are
    aggregated by absolute address, so profiling several launches of the same
    kernel (ncu emits one CSV block per profiled launch) accumulates into a
    single, denser series.

    Kernel names are imported mangled (`--print-kernel-base mangled`) so they
    match the mangled `.text.<symbol>` keys of cuda_disasm.parse_annotated_sass()
    exactly -- including distinct template instantiations of the same kernel.

    Requires the report to have been collected with PC sampling (e.g. the
    SourceCounters section). Returns
    ({kernel_name: [{"addr","sass","samples","stalls":{reason:count}}, ...]},
    None) ordered by address, or ({}, "FAILURE: ...") on error.
    """
    ncu_bin = shutil.which("ncu") or "ncu"
    try:
        r = subprocess.run(
            [ncu_bin, "--import", rep_path, "--page", "source",
             "--print-source", "sass", "--print-kernel-base", "mangled", "--csv"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {}, f"FAILURE: ncu source-page import timed out after {timeout}s"
    except Exception as e:  # pragma: no cover - defensive
        return {}, f"FAILURE: ncu source-page import failed to launch: {e}"
    if r.returncode != 0:
        return {}, (f"FAILURE: ncu source-page import exit {r.returncode}\n\n"
                    f"{r.stdout[:1500]}")
    try:
        return _parse_ncu_source_csv(r.stdout), None
    except Exception as e:  # pragma: no cover - defensive
        return {}, f"FAILURE: could not parse ncu source CSV: {e}"


def diagnose_empty_profile(raw: str, source: str, klist: list,
                           report_path: str, context: str = "") -> Optional[str]:
    """Turn ncu's opaque "no kernels profiled" failure into an actionable message.

    Nsight Compute exits 0 with only a `==WARNING== No kernels were profiled`
    when the `--kernel-id` filter matches no kernel that actually launched, so the
    real failure only surfaces downstream as a missing report ("could not open
    report file"). That terse message hides the cause: the requested `source` (and
    the kernel filter derived from it) names a kernel this config never runs.

    Given the ncu sampling-run stdout `raw`, returns a descriptive failure string
    naming the filter that was searched, the `source` it came from, and the
    kernels that actually ran (parsed from ncu's own "Available Kernels:" list).
    Returns None when `raw` shows no empty-profile signature, so the caller should
    fall back to its generic message.
    """
    if "No kernels were profiled" not in raw:
        return None
    available = _parse_available_kernels(raw)
    lines = ["FAILURE: ncu profiled no kernels -- the kernel filter matched "
             "nothing that launched."]
    searched = ", ".join(klist) if klist else "(none)"
    lines.append(f"  Searched for: {searched}  (derived from source={source!r})")
    if context:
        lines.append(f"  Profiled: {context}")
    if available:
        lines.append("  Kernels that actually ran for this config:")
        lines.extend(f"    - {k}" for k in available)
        lines.append("  Fix: re-run with source= (or kernels=) naming one of the "
                     "kernels above -- i.e. the .cu this config actually "
                     "dispatches to (see run_nsys_profile to confirm the hot kernel).")
    else:
        lines.append("  Fix: re-run with source= (or kernels=) naming the kernel "
                     "this config actually launches (see run_nsys_profile output).")
    lines.append(f"  Full ncu log: {report_path}")
    return "\n".join(lines)


def _parse_available_kernels(raw: str) -> list:
    """Extract kernel names from ncu's numbered 'Available Kernels:' block."""
    out: list = []
    in_block = False
    for line in raw.splitlines():
        s = line.strip()
        if not in_block:
            if s.startswith("Available Kernels:"):
                in_block = True
            continue
        m = re.match(r"^\d+\.\s+(.+)$", s)
        if m:
            out.append(m.group(1).strip())
        elif s:
            break  # left the numbered list
    return out


def merge_sampling_with_annotated_sass(sass_struct: dict, sampling: dict,
                                       top_n: int = 15) -> dict:
    """Fuse ncu per-instruction sampling onto source-annotated SASS.

    sass_struct: output of cuda_disasm.parse_annotated_sass() (kernel -> ordered
    instructions carrying file/line/source).
    sampling: output of ncu_source_rows() (kernel -> ordered instructions
    carrying samples + per-reason warp-stall counts).

    Both lists are in address order and, for a kernel built from the same
    sources, are identical instruction sequences, so they are joined positionally
    (with an address-based join and a sampling-only mode as fallbacks). Returns
    {"summary": <compact Top-N text>, "full": <per-instruction listing>,
    "warnings": [<str>, ...]} -- task-agnostic; the caller writes "full" to a
    file and surfaces "summary" inline.
    """
    summary_parts: list[str] = []
    full_parts: list[str] = []
    warnings: list[str] = []

    # Demangle the annotated-SASS keys once (their base names drive the only
    # fallback match); kernel names are demangled per-kernel for display.
    keys = list(sass_struct)
    key_bases = [kernel_base_name(d) for d in demangle_symbols(keys)]

    for kname in sampling:
        samp_list = sampling[kname]
        sass_list, match_note, w = _match_kernel(kname, sass_struct, keys, key_bases)
        if w:
            warnings.append(w)

        merged, align, aw = _align_rows(sass_list, samp_list)
        if aw:
            warnings.append(f"{kname}: {aw}")

        # ncu reports the mangled symbol; demangle it for readable report headers.
        disp = demangle_symbols([kname])[0]
        total = sum(m["samples"] for m in merged)
        hot = sum(1 for m in merged if m["samples"])
        summary_parts.append(
            _source_summary(disp, merged, total, hot, align, top_n))
        full_parts.append(_full_listing(disp, merged, total, align))

    if not summary_parts:
        summary_parts.append("## ncu source hotspots\n"
                             "(no sampled kernels found in report)")

    return {
        "summary": "\n\n".join(summary_parts),
        "full": "\n\n".join(full_parts),
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _parse_ncu_source_csv(text: str) -> dict:
    """Parse `ncu --page source --print-source sass --csv` into sampling rows.

    Accumulates by absolute address across repeated kernel blocks (one block per
    profiled launch). Columns are located by header name, not position, so the
    parser tolerates ncu version differences in column ordering/membership.
    """
    agg: dict = {}  # kernel -> {addr_int: {"addr","sass","samples","stalls"}}
    reader = csv.reader(io.StringIO(text))
    rows = [r for r in reader if r]
    i = 0
    n = len(rows)
    while i < n:
        row = rows[i]
        if row[0] != "Kernel Name":
            i += 1
            continue
        kname = row[1] if len(row) > 1 else "(unknown)"
        i += 1
        if i >= n:
            break
        header = rows[i]
        i += 1
        col = {h: j for j, h in enumerate(header)}
        samp_idx = col.get("# Samples")
        stall_cols = [(j, h[len("stall_"):]) for h, j in col.items()
                      if h.startswith("stall_") and not h.endswith("(Not Issued)")]
        kagg = agg.setdefault(kname, {})
        while i < n and rows[i][0] != "Kernel Name":
            r = rows[i]
            i += 1
            if not r[0].startswith("0x"):
                continue
            try:
                addr_int = int(r[0], 16)
            except ValueError:
                continue
            samples = _csv_int(r, samp_idx)
            slot = kagg.setdefault(addr_int, {
                "addr": r[0], "sass": (r[1].strip() if len(r) > 1 else ""),
                "samples": 0, "stalls": {}})
            slot["samples"] += samples
            for j, reason in stall_cols:
                c = _csv_int(r, j)
                if c:
                    slot["stalls"][reason] = slot["stalls"].get(reason, 0) + c

    out: dict = {}
    for kname, kagg in agg.items():
        out[kname] = [kagg[a] for a in sorted(kagg)]
    return out


def _csv_int(row: list, idx: Optional[int]) -> int:
    if idx is None or idx >= len(row):
        return 0
    try:
        return int(row[idx])
    except (ValueError, TypeError):
        return 0


def _sass_base_op(s: str) -> str:
    """Reduce a SASS line to its base opcode (drop predicate + modifiers)."""
    s = re.sub(r"^@!?U?P[T0-9]+\s+", "", s.strip())
    parts = s.split()
    return parts[0].split(".")[0] if parts else ""


def _match_kernel(kname: str, sass_struct: dict, keys: list,
                  key_bases: list) -> tuple[list, str, Optional[str]]:
    """Find the annotated-SASS instruction list for an ncu kernel name.

    ncu reports the mangled symbol (imported with --print-kernel-base mangled),
    which equals the mangled `.text.<symbol>` keys, so an exact match handles the
    normal case -- including multiple template instantiations of one kernel. The
    only fallback is a *unique* demangled base-name match; it abstains on any
    collision, so it never mis-associates two distinct kernels. `_align_rows`
    then validates the chosen list (opcode agreement) downstream.
    """
    if kname in sass_struct:
        return sass_struct[kname], "exact", None
    target = kernel_base_name(demangle_symbols([kname])[0])
    cands = [k for k, b in zip(keys, key_bases) if b == target]
    if len(cands) == 1:
        return sass_struct[cands[0]], "base-name", None
    return [], "none", (f"{kname}: no unique annotated-SASS kernel match "
                        f"(have {keys}); sampling-only")


def _align_rows(sass_list: list, samp_list: list) -> tuple[list, str, Optional[str]]:
    """Join annotated SASS with sampling rows. Returns (merged, mode, warning).

    Primary: positional zip (validated identical sequences). Fallbacks:
    address-based join (relative offset), then sampling-only (no source).
    """
    def make(sass_entry, samp_entry):
        return {
            "addr": (sass_entry or samp_entry).get("addr", ""),
            "sass": (sass_entry or {}).get("sass") or (samp_entry or {}).get("sass", ""),
            "samples": (samp_entry or {}).get("samples", 0),
            "stalls": (samp_entry or {}).get("stalls", {}),
            "file": (sass_entry or {}).get("file"),
            "line": (sass_entry or {}).get("line"),
            "source": (sass_entry or {}).get("source", ""),
        }

    if sass_list and len(sass_list) == len(samp_list):
        n = len(sass_list)
        agree = sum(1 for a, b in zip(sass_list, samp_list)
                    if _sass_base_op(a["sass"]) == _sass_base_op(b["sass"]))
        if n and agree / n >= 0.9:
            return [make(a, b) for a, b in zip(sass_list, samp_list)], \
                   f"positional ({100*agree/n:.0f}% opcode match)", None

    if sass_list:
        base = min(int(s["addr"], 16) for s in samp_list) if samp_list else 0
        by_off = {}
        for s in samp_list:
            try:
                by_off[int(s["addr"], 16) - base] = s
            except ValueError:
                pass
        hits = 0
        merged = []
        for a in sass_list:
            try:
                off = int(a["addr"], 16)
            except ValueError:
                off = None
            b = by_off.get(off)
            if b:
                hits += 1
            merged.append(make(a, b))
        if sass_list and hits / len(sass_list) >= 0.5:
            return merged, f"address-join ({hits}/{len(sass_list)} matched)", \
                   (f"instruction counts differ (SASS {len(sass_list)} vs "
                    f"sampling {len(samp_list)}); used address join")

    return [make(None, b) for b in samp_list], "sampling-only", \
           ("could not align with annotated SASS (counts "
            f"{len(sass_list)} vs {len(samp_list)}); showing SASS without source")


def _loc(m: dict) -> str:
    if not m.get("file"):
        return ""
    fn = m["file"].rsplit("/", 1)[-1]
    return f"{fn}:{m['line']}"


def _dom_stall(stalls: dict) -> str:
    if not stalls:
        return "-"
    return max(stalls.items(), key=lambda kv: kv[1])[0]


def _source_summary(kname: str, merged: list, total: int, hot: int,
                    align: str, top_n: int) -> str:
    lines = [f"## ncu source hotspots: {kname}",
             f"Sampling: {total} warp-state samples over {len(merged)} "
             f"instructions ({hot} sampled); alignment: {align}."]
    if total == 0:
        lines.append("No samples collected -- the kernel may run too briefly, "
                     "or be launched via a CUDA graph (per-instruction sampling "
                     "unavailable). Try run_ncu_profile / run_nsys_profile.")
        return "\n".join(lines)
    lines.append("Stall reason = where sampled warps were waiting (a proxy for "
                 "the per-line bottleneck); 'selected'/'not_selected' just mean "
                 "the line issues often.")

    byline: dict = {}
    for m in merged:
        if not m["samples"]:
            continue
        key = (m.get("file"), m.get("line"))
        d = byline.setdefault(key, {"samples": 0, "stalls": {}, "source": m.get("source", "")})
        d["samples"] += m["samples"]
        for r, c in m["stalls"].items():
            d["stalls"][r] = d["stalls"].get(r, 0) + c

    lines.append("")
    lines.append(f"Top {top_n} source lines by samples:")
    top_lines = sorted(byline.items(), key=lambda kv: -kv[1]["samples"])[:top_n]
    for (f, ln), d in top_lines:
        loc = f"{f.rsplit('/',1)[-1]}:{ln}" if f else "(no line info)"
        src = d["source"][:60]
        lines.append(f"  {100*d['samples']/total:5.1f}%  {d['samples']:5d}  "
                     f"{_dom_stall(d['stalls']):<13} {loc}   {src}")

    lines.append("")
    lines.append(f"Top {top_n} instructions by samples:")
    top_instr = sorted(merged, key=lambda m: -m["samples"])[:top_n]
    for m in top_instr:
        if not m["samples"]:
            break
        loc = _loc(m)
        loc = f"  @ {loc}" if loc else ""
        lines.append(f"  {100*m['samples']/total:5.1f}%  {m['samples']:5d}  "
                     f"{_dom_stall(m['stalls']):<13} /*{m['addr']}*/ "
                     f"{m['sass'][:46]}{loc}")
    return "\n".join(lines)


def _full_listing(kname: str, merged: list, total: int, align: str) -> str:
    lines = [f"### Kernel: {kname}  ({total} samples, {len(merged)} "
             f"instructions, alignment={align})",
             "# columns: <samples>smp <dominant-stall>  /*addr*/ <SASS>; "
             "source lines (//##) precede the instructions they generated", ""]
    prev = None
    for m in merged:
        key = (m.get("file"), m.get("line"))
        if key != prev and m.get("file"):
            lines.append(f"//## {m['file'].rsplit('/',1)[-1]}:{m['line']}"
                         f"  {m.get('source','')}")
            prev = key
        if m["samples"]:
            ann = f"{m['samples']:>5}smp {_dom_stall(m['stalls']):<13}"
        else:
            ann = " " * 19
        lines.append(f"  {ann} /*{m['addr']}*/ {m['sass']}")
    return "\n".join(lines)
