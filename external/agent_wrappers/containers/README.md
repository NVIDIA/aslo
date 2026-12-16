# Shared CPU/GPU image builder

The shared container workflow supplies two managed recipes and one stdlib
Python builder. Both images contain Claude and
Codex. The GPU image adds CUDA and Nsight Systems/Compute.
The example builder delegates here for CPU builds; the example runner prepares
CPU once and passes the verified immutable image ID to both Docker examples.
Only `Dockerfile.cpu` and `Dockerfile.gpu` are maintained runtime recipes.

From any working directory, invoke this directory's `build.sh` by its path.
Python 3.10+, Linux, and a working Docker CLI/daemon are required.
No pytest or library installation is needed to build.

```bash
# Local file reads only: no Docker calls, output directories, or credentials.
bash containers/build.sh both --plan

# Cached builds, default tags agent_wrappers_cpu:latest / agent_wrappers_gpu:latest.
bash containers/build.sh cpu
bash containers/build.sh gpu
bash containers/build.sh both

# Build under candidate tags to leave the current images in place.
bash containers/build.sh both --fresh \
  --cpu-tag agent_wrappers_cpu:candidate --gpu-tag agent_wrappers_gpu:candidate

# A single-image candidate and an explicit development CLI override.
bash containers/build.sh cpu --tag agent_wrappers_cpu:experiment \
  --build-arg CLAUDE_VERSION=2.1.270
```

`--fresh` adds `--pull --no-cache`; it rebuilds the declared versions. It does not
upgrade a CLI. `--build-arg` accepts only `CLAUDE_VERSION` and `CODEX_VERSION`,
with exact three-part release versions. Arbitrary Docker arguments, credentials,
and environment expansion are not accepted. Use a candidate tag for development
overrides. `--manifest /path/to/versions.json` supports a complete alternative
manifest with the same strict schema. No publishing or host-tool updates occur.

`versions.json` is the single source of version pins. Dockerfiles have no version
defaults and should be built through this helper. Common installation scripts
are shared by both recipes; GPU toolchain and common Python layers precede the
CLI layer. Changing a CLI pin invalidates the CLI installation while retaining
expensive stable layers. The builder snapshots only its selected Dockerfile and
three installation/probe files into an isolated temporary Docker context. It
never sends the repository, caller credentials, or other files in this directory.
These public context files use mode `0644` regardless of the caller's umask,
preserving cache behavior and nonroot access under a restrictive umask.

Both recipes start from a digest-pinned Ubuntu base: `cpu_base`, and the CUDA
`gpu_base`. Each copies the official Node release binary and npm installation
from the digest-pinned Node image (`node_base`); Node 22's Linux glibc minimum
is 2.28, which both bases satisfy. Both builds execute npm and the final probe
executes Node. Both bases keep Ubuntu's `ubuntu` user at UID 1000, which
provisioning reuses for a caller at that UID; sudo is granted by UID, so the
agent gets passwordless sudo either way. The reused account keeps its own
primary group (GID 1000), so such a caller whose host GID differs creates
bind-mount files with GID 1000. Python uses an image-local venv available
through PATH; no externally-managed system Python packages are overwritten.

Claude's `DISABLE_AUTOUPDATER=1` and `DISABLE_UPDATES=1` block background and manual
CLI updates, respectively, using the supported
[Claude environment controls](https://code.claude.com/docs/en/env-vars).
Codex is installed as an exact npm package, with no background updater service.
These are managed defaults, not an isolation boundary against a user deliberately
changing software inside a container. The builder verifies actual versions
rather than inferring a CLI version from a mutable tag or a host binary.

## Results and failure evidence

Successful stdout is JSON containing one record per requested image. Diagnostics
and the build-log path go to stderr. Each invocation retains `record.json`,
`build.log`, `image.id`, `probe-command.json`, and `probe.json` beneath
`containers/output/<timestamp>-<kind>-<unique-id>/`. Override the root
with `--output-dir`. Records include source contents/hashes, manifest and effective
pins/overrides, build command, declared digest-pinned bases, final image ID,
architecture/OS, observed CLI/Node/npm/Python/MCP versions, tool inventory, GPU
compiler/profiler versions and installed Nsight package revisions. Build logs
retain Docker's base-resolution details. Failures return nonzero and retain a
failed record plus available logs and observations; a version mismatch cannot
be reported as success. The no-network verification container is removed and
its absence confirmed against the daemon. GPU probing here inventories tools.

Builds targeting the same tag coordinate through a per-user host lock shared
across checkouts and evidence directories. Each build resolves its own result
from Docker's `--iidfile`, and verifies/runs by that immutable ID. The initial
build also attaches a unique `agent_wrappers_build:<uuid>` tag, recorded as
`retention_tag`. This keeps its identity addressable when later builds replace
the candidate tag, including Docker containerd stores where even a cached build
can produce a new attestation/index ID. Callers must also execute
`record["image_id"]`, since external Docker clients can still retag an image.
Retained tags are left in place after successful builds and verification
failures. Once all consumers of a record have finished, explicitly remove only
its recorded retention tag with `docker image rm agent_wrappers_build:<uuid>`.
Removing the current candidate tag is a separate caller decision. The builder
does not prune images or infer when another process has finished using one;
repeated builds therefore accumulate small references and potentially image
layers until their owner removes them. Removing a retention tag while a caller
still needs its image invalidates this lifetime guarantee.

The Python API is `plan_build(kind, ...)`, then
`build_image(plan, output_dir=...)`. Planning only reads source inputs.

## Updating pins and reproducibility limits

Update [versions.json](versions.json) to change the managed CPU/GPU image pins;
the Docker examples use the same manifest. Resolve base-image digests with
`docker buildx imagetools inspect <image>:<tag>` and verify dependency platform
requirements and package availability for the target architecture. Build under
candidate tags and run compatibility checks before adopting the new images.
Git history records pin changes and their rationale.

Nsight Compute is pinned as a CUDA apt package. Nsight Systems is pinned as a
standalone `.deb` per architecture: `nsight_systems_url_<arch>` with its
`nsight_systems_sha256_<arch>`, for `arm64` and `amd64`. The GPU build checks
the download against that SHA-256 and the installed package against
`nsight_systems_package`/`nsight_systems_version`; the verification probe then
checks both Nsight packages again. One package name and version covers both
architectures, so both `.deb` files must carry the same `Package` and `Version`.
When updating it, record the new SHA-256 of each architecture's `.deb`
(`sha256sum <file>`) and confirm its package name and version
(`dpkg-deb -f <file> Package Version`).

Digest-pinned bases, exact CLIs, exact direct MCP dependency and exact Nsight
packages constrain updates. OS packages, Python transitive dependencies, npm
transitive dependencies and package-manager versions are not independently
locked. Fresh builds can therefore differ; retained image IDs identify the
actual artifacts. Python's base distribution version and Node's bundled npm are
recorded rather than separately installed from another source. The CUDA toolkit
patch comes from the base digest; nvcc reports the release and compiler build
number, which uses a different patch numbering scheme. Pin changes require
compatibility testing. The current validation target is Linux ARM64 with 64 KiB
pages; metadata availability for amd64 does not establish runtime validation there.

## Examples

`bash examples/build_container.sh [--fresh]` delegates to `build.sh cpu` and
preserves its JSON stdout, diagnostics, retained records and failure status.
`bash examples/run_examples.sh docker_claude docker_codex` builds CPU once and
passes its `image_id` as `AGENT_WRAPPERS_EXAMPLE_IMAGE` to both scripts. The runner
displays that ID and the retained record path; the complete JSON stays on disk. Direct
Python invocation resolves the existing CPU tag to an immutable ID, or accepts
that environment variable as an exact `sha256:...` ID. It never builds or pulls.
Use the scripts' absolute paths when invoking them outside the repository.

Examples require no pytest or test-runner execution. Host-only selections never
contact Docker, even with `--fresh`. Docker examples use image CLIs, while host
examples require their CLI on PATH. First-party examples take a token file per
backend (`--claude-token-file`, `--codex-token-file`), which the library checks
at execution; provider mode uses `PROVIDER_API_KEY`.
