#!/usr/bin/env python3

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

"""Shared, stdlib-only managed image planner and builder (Linux Docker hosts).

plan_build() only reads local files. build_image() returns verified immutable
identity and writes evidence even when Docker or version verification fails.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import uuid

DIRECTORY = Path(__file__).resolve().parent
MANIFEST = DIRECTORY / "versions.json"
OUTPUT = DIRECTORY / "output"
DEFAULT_TAGS = {"cpu": "agent_wrappers_cpu:latest", "gpu": "agent_wrappers_gpu:latest"}
VERSION_KEYS = {"claude", "codex", "node", "mcp", "cuda"}
# Nsight Systems ships as a standalone .deb per architecture; Nsight Compute is
# an apt package. Both are verified afterwards against the package/version pins.
DEB_ARCHES = ("arm64", "amd64")
GPU_KEYS = {"nsight_systems_package", "nsight_systems_version",
            "nsight_compute_package", "nsight_compute_version",
            *(f"nsight_systems_{field}_{arch}" for field in ("url", "sha256") for arch in DEB_ARCHES)}
BASE_KEYS = ("node_base", "cpu_base", "gpu_base")
KEYS = VERSION_KEYS | GPU_KEYS | set(BASE_KEYS)
OVERRIDES = {"CLAUDE_VERSION": "claude", "CODEX_VERSION": "codex"}


class BuildError(RuntimeError):
    """Build or verification failed; evidence_path contains retained details."""

    def __init__(self, message, evidence_path):
        super().__init__(f"{message}; evidence: {evidence_path}")
        self.evidence_path = evidence_path


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _require_match(value, pattern, message):
    if not isinstance(value, str) or not re.fullmatch(pattern, value):
        raise ValueError(message)


def _validate_manifest(manifest):
    if not isinstance(manifest, dict) or set(manifest) != KEYS:
        raise ValueError("Manifest must contain exactly the documented schema keys")
    for key in VERSION_KEYS:
        _require_match(manifest[key], r"\d+\.\d+\.\d+",
                       f"Manifest {key} must be an exact release version")
    for key in BASE_KEYS:
        _require_match(manifest[key], r"[a-z0-9./:_-]+@sha256:[a-f0-9]{64}",
                       f"Manifest {key} must be a digest-pinned public image")
    for tool, name in (("systems", "nsight-systems-cli"), ("compute", "nsight-compute")):
        package = f"nsight_{tool}_package"
        version = f"nsight_{tool}_version"
        _require_match(manifest[package], rf"{name}-\d+\.\d+\.\d+",
                       f"Invalid manifest {package}")
        _require_match(manifest[version], r"\d[0-9.a-z+-]+",
                       f"Invalid manifest {version}")
    for arch in DEB_ARCHES:
        _require_match(manifest[f"nsight_systems_url_{arch}"], r"https://[A-Za-z0-9./_%-]+\.deb",
                       f"Manifest nsight_systems_url_{arch} must be an https .deb URL")
        _require_match(manifest[f"nsight_systems_sha256_{arch}"], r"[a-f0-9]{64}",
                       f"Manifest nsight_systems_sha256_{arch} must be a SHA-256 digest")


def plan_build(kind="cpu", *, tag=None, fresh=False, manifest_path=MANIFEST,
               overrides=None):
    """Read inputs and return a serializable plan without calling Docker.

    Overrides are limited to exact Claude/Codex release versions. No arbitrary
    Docker flags, environment expansion, build arguments, or credentials.
    """
    if kind not in DEFAULT_TAGS:
        raise ValueError("Image kind must be cpu or gpu")
    tag = tag or DEFAULT_TAGS[kind]
    if not re.fullmatch(r"[a-z0-9][a-z0-9._/-]*(?::[A-Za-z0-9_][A-Za-z0-9_.-]*)?", tag):
        raise ValueError("Invalid local image tag")
    raw = Path(manifest_path).read_bytes()
    manifest = json.loads(raw)
    _validate_manifest(manifest)
    effective = dict(manifest)
    overrides = dict(overrides or {})
    for name, value in overrides.items():
        if name not in OVERRIDES:
            raise ValueError("Only CLAUDE_VERSION and CODEX_VERSION overrides are supported")
        effective[OVERRIDES[name]] = value
    _validate_manifest(effective)
    args = {"NODE_BASE": effective["node_base"], "MCP_VERSION": effective["mcp"],
            "CLAUDE_VERSION": effective["claude"], "CODEX_VERSION": effective["codex"]}
    if kind == "cpu":
        args["CPU_BASE"] = effective["cpu_base"]
    if kind == "gpu":
        args["GPU_BASE"] = effective["gpu_base"]
        args.update({key.upper(): effective[key] for key in GPU_KEYS})
    filenames = (f"Dockerfile.{kind}", "install-common.sh", "install-clis.sh", "probe.py")
    sources = {name: (DIRECTORY / name).read_text() for name in filenames}
    hashes = {name: _sha(content.encode()) for name, content in sources.items()}
    fingerprint = _sha(json.dumps({"args": args, "sources": hashes}, sort_keys=True).encode())
    return {"kind": kind, "tag": tag, "fresh": bool(fresh),
            "manifest": manifest, "manifest_sha256": _sha(raw),
            "effective_versions": effective, "overrides": overrides,
            "build_args": args, "source_sha256": hashes, "sources": sources,
            "input_sha256": fingerprint}


def build_command(plan, context, iidfile, *, retention_tag=None):
    command = ["docker", "build", "--progress=plain", "--iidfile", str(iidfile),
               "--tag", plan["tag"], "--file", str(context / f"Dockerfile.{plan['kind']}")]
    if retention_tag is not None:
        command += ["--tag", retention_tag]
    if plan["fresh"]:
        command += ["--pull", "--no-cache"]
    for name, value in sorted(plan["build_args"].items()):
        command += ["--build-arg", f"{name}={value}"]
    return command + [str(context)]


@contextmanager
def _tag_lock(tag):
    # Host/user-wide locking works across checkouts and different evidence dirs.
    # External Docker clients can still retag. A unique retained tag keeps our
    # iidfile identity addressable when containerd discards an untagged index.
    import fcntl
    folder = Path(tempfile.gettempdir()) / f"agent-wrappers-build-locks-{os.getuid()}"
    folder.mkdir(mode=0o700, exist_ok=True)
    with (folder / (_sha(tag.encode()) + ".lock")).open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _capture(command, *, evidence_path=None):
    result = subprocess.run(command, text=True, capture_output=True, timeout=120)
    if evidence_path is not None:
        evidence_path.write_text(json.dumps({"command": command, "returncode": result.returncode,
                                            "stdout": result.stdout, "stderr": result.stderr}, indent=2) + "\n")
    if result.returncode:
        raise RuntimeError(f"Docker verification failed: {result.stderr.strip() or result.stdout.strip()}")
    return result.stdout


def verify_versions(actual, expected, kind):
    patterns = {"claude": r"(\d+\.\d+\.\d+)(?:\s|$)",
                "codex": r"codex-cli\s+(\d+\.\d+\.\d+)(?:\s|$)",
                "node": r"v(\d+\.\d+\.\d+)$", "mcp": r"(\d+\.\d+\.\d+)$"}
    for name, pattern in patterns.items():
        match = re.fullmatch(pattern + (r".*" if name in {"claude", "codex"} else ""), actual.get(name, ""))
        if not match or match.group(1) != expected[name]:
            raise ValueError(f"Installed {name} version mismatch: expected {expected[name]}, got {actual.get(name)!r}")
    if kind == "gpu":
        packages = actual.get("nvidia_packages", "").splitlines()
        for tool in ("systems", "compute"):
            package = expected[f"nsight_{tool}_package"]
            version = expected[f"nsight_{tool}_version"]
            if f"{package}={version}" not in packages:
                raise ValueError(f"Installed {package} package does not match pin {version}")
        # CUDA's nvcc build number does not use the toolkit patch version.
        cuda_release = ".".join(expected["cuda"].split(".")[:2])
        if f"release {cuda_release}," not in actual.get("cuda", ""):
            raise ValueError("Installed CUDA compiler does not match the declared release")


def build_image(plan, *, output_dir=OUTPUT):
    """Build one plan, verify its immutable image ID, and retain JSON/log files.

    Call once per required kind per invocation. This deliberately performs a
    Docker cached build on every invocation rather than trusting an old tag.
    """
    output = Path(output_dir).resolve() / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                                         + f"-{plan['kind']}-{uuid.uuid4().hex[:8]}")
    output.mkdir(parents=True)
    record_path = output / "record.json"
    retention_tag = "agent_wrappers_build:" + uuid.uuid4().hex
    record = {"status": "building", "plan": plan, "log": str(output / "build.log"),
              "record": str(record_path), "retention_tag": retention_tag,
              "started_at": datetime.now(timezone.utc).isoformat()}
    def save():
        record_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    save()
    try:
        with _tag_lock(plan["tag"]), tempfile.TemporaryDirectory(prefix="agent-wrappers-context-") as directory:
            context = Path(directory)
            # Only the exact planned recipe/scripts enter Docker's context.
            # An unrelated secret placed in this directory cannot leak.
            for name, content in plan["sources"].items():
                target = context / name
                target.write_text(content)
                # A caller may use umask 077. Context inputs are public,
                # and COPY modes must not depend on the caller's umask (cache
                # keys and nonroot access to the copied probe depend on them).
                target.chmod(0o644)
            iidfile = output / "image.id"
            # Tag the export atomically with both names: a later retag must not
            # remove the sole reference before this invocation can inspect it.
            command = build_command(plan, context, iidfile, retention_tag=retention_tag)
            record["command"] = command
            save()
            print(f"Building {plan['kind']} as {plan['tag']}; log: {record['log']}", file=sys.stderr)
            with (output / "build.log").open("w") as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f"Docker build exited {result.returncode}")
            image_id = iidfile.read_text().strip()
            if not re.fullmatch(r"sha256:[a-f0-9]{64}", image_id):
                raise RuntimeError("Docker did not return a valid immutable image ID")
            record["image_id"] = image_id
            info = json.loads(_capture(["docker", "image", "inspect", image_id]))[0]
            if info["Id"] != image_id:
                raise RuntimeError("Inspected image differs from the build result")
            record["architecture"] = info["Architecture"]
            record["os"] = info["Os"]
            record["base_images"] = {key: value for key, value in plan["build_args"].items() if key.endswith("_BASE")}
            name = "agent-wrappers-verify-" + uuid.uuid4().hex
            try:
                observed = _capture(["docker", "run", "--rm", "--name", name,
                                     "--network", "none", "--entrypoint", "/opt/test-python/bin/python",
                                     image_id, "/opt/container-probe.py", plan["kind"]],
                                    evidence_path=output / "probe-command.json")
                (output / "probe.json").write_text(observed)
                record["actual_versions"] = json.loads(observed)
            finally:
                subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=30)
                remaining = _capture(["docker", "ps", "--all", "--filter", f"name=^/{name}$",
                                      "--format", "{{.ID}}"])
                if remaining.strip():
                    raise RuntimeError(f"Verification container cleanup failed: {name}")
                record["probe_container_removed"] = True
            verify_versions(record["actual_versions"], plan["effective_versions"], plan["kind"])
        record["status"] = "passed"
    except (Exception, KeyboardInterrupt) as exc:
        record["status"] = "failed"
        record["error"] = str(exc)
        raise BuildError(str(exc), record_path) from exc
    finally:
        record["finished_at"] = datetime.now(timezone.utc).isoformat()
        save()
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("cpu", "gpu", "both"), nargs="?", default="cpu")
    parser.add_argument("--fresh", action="store_true", help="Pull declared bases and disable cache; retain exact pins")
    parser.add_argument("--tag", help="Candidate local image tag; requires cpu or gpu")
    parser.add_argument("--cpu-tag")
    parser.add_argument("--gpu-tag")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--plan", action="store_true", help="Print local plans without Docker or output files")
    parser.add_argument("--build-arg", action="append", default=[], metavar="CLI_VERSION=VERSION",
                        help="Development override: CLAUDE_VERSION or CODEX_VERSION only")
    options = parser.parse_args(argv)
    if options.tag and (options.kind == "both" or options.cpu_tag or options.gpu_tag):
        parser.error("--tag requires one image kind and cannot combine with --cpu-tag/--gpu-tag")
    try:
        overrides = {}
        for item in options.build_arg:
            name, value = item.split("=", 1)
            if name in overrides:
                raise ValueError("Duplicate build override")
            overrides[name] = value
        kinds = ("cpu", "gpu") if options.kind == "both" else (options.kind,)
        plans = [plan_build(kind, tag=options.tag or getattr(options, kind + "_tag"),
                            fresh=options.fresh, manifest_path=options.manifest, overrides=overrides)
                 for kind in kinds]
        if len({plan["tag"] for plan in plans}) != len(plans):
            raise ValueError("CPU and GPU images require different tags")
        result = plans if options.plan else [build_image(plan, output_dir=options.output_dir) for plan in plans]
        print(json.dumps(result, indent=2, sort_keys=True))
    except (ValueError, OSError, BuildError) as exc:
        print(f"container builder: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
