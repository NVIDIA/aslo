# agent_wrappers

> **agent_wrappers 0.2 is a research preview**, released with ASLO 0.2. Its
> config format and Python interface may change between versions.

Unified interface for running agent sessions across multiple CLI backends.
Currently supports **Claude Code** and **Codex CLI**. The factory layer is
designed for additional backends later, but the accepted `model.backend` values
today are `claude` and `codex`.

## The interface

Check one config, create a container, create an agent, send a message, wait.
The same flow runs either backend. Here is the `config.json` used below:

```json
{
  "config_version": 1,
  "model": {"backend": "claude", "name": "claude-opus-5-5",
            "token_file": "~/tokens/claude.token"},
  "container": {
    "image": "agent_wrappers_cpu:latest",
    "workdir": "/workspace",
    "mounts": [
      {"host": "./my_project", "container": "/workspace", "mode": "rw"}
    ]
  }
}
```

```python
from agent_wrappers import (
    CheckTier, check_config, load_config,
    create_container, create_agent, remove_container,
)

config = load_config("config.json")
config["log_dir"] = "./runs/fix-build"  # where the run's journals and snapshots go

check_config(config, tier=CheckTier.HOST).raise_for_errors()
ctr = create_container(config)          # workspace comes from config["container"]["mounts"]
try:
    agent = create_agent(config, container=ctr)
    agent.send_message("Fix the build errors in /workspace")
    agent.wait()
    print(agent.result, agent.cost_usd)
finally:
    remove_container(ctr.name)
```

A run uses two directories. The workspace holds the files the agent reads and
edits. `log_dir` is where the wrapper writes its own record of the run:
`journal.txt`, the raw JSONL streams, and snapshots of the config and system
prompt ([full list](#log-directory-output)).

## Features

`agent_wrappers` is for orchestrating repeatable agent runs, especially
parallel runs in Docker containers for optimization sweeps, benchmark
evaluations, or GPU workloads. It provides the infrastructure around the agent
CLI:

| Feature | What it provides |
|---------|------------------|
| Unified backend API | One `create_agent()` flow for Claude Code and Codex CLI |
| Cumulative readiness checks | `check_config()` validates config, host prerequisites, and optionally one live turn |
| Docker lifecycle | `create_container(config)` / `remove_container(name)` with GPU, mounts, memory, PID limits, and non-root user provisioning |
| Wall-clock timeout | `"timeout": 1800` with graceful interrupt and kill fallback |
| Scheduled wrapup | `agent.schedule_wrapup(delay, msg)` (live injection on Claude; journal-only on Codex) |
| Session journaling | `journal_stdout.jsonl`, `journal_stdin.jsonl`, and human-readable `journal.txt` |
| MCP integration | Copy an MCP server into the workspace and generate backend-specific config |
| Run snapshots | `agent_config.json` and `system_prompt.txt` snapshots in `log_dir` |
| First-party tokens | `model.token_file` names a file holding a vendor token, which reaches the CLI only as the vendor's variable |
| Host isolation | Host runs get a fresh CLI config directory and an allowlisted environment, matching a container |
| External providers | `model.provider` routes either backend through an LLM gateway instead of a first-party token |

## Installation

Requires Python 3.10+.

```bash
cd /path/to/agent_wrappers

# Optional, but recommended for local development
python3 -m venv .venv
source .venv/bin/activate

pip install -e .
```

The library itself has no third-party dependencies.
Install `pip install -e .` for Docker examples; host examples additionally need
`pip install -e ".[mcp]"` because their MCP server runs on the host.

## Quick Start

### 1. Authenticate

For host examples, use Node.js **22.23.2** and the CLI versions below to match
the container images in [versions.json](containers/versions.json).
Install at least one backend CLI and create a token file for it, as
[Creating a token file](#creating-a-token-file) describes:

- **Claude:** `npm install -g @anthropic-ai/claude-code@2.1.322`, or the native
  installer, `curl -fsSL https://claude.ai/install.sh | bash -s 2.1.322`, which
  puts `claude` in `~/.local/bin`.
- **Codex:** `npm install -g @openai/codex@0.167.0`.

Name the token file in the model block as `model.token_file`;
[First-party tokens](#first-party-tokens) describes what the library does with
it. Check `node --version` and the installed CLI's `claude --version` or
`codex --version`. The example runner uses the host's installed CLIs
and does not update them; host runs set `DISABLE_AUTOUPDATER=1`, as the images do.

The CLI still has to be installed either way, but the token does not: to run
against an external gateway, name a [provider](#providers) on the model.
[docs/providers.md](docs/providers.md)
describes the provider file and how to add one for your gateway.

> **Claude Code terms:** agent_wrappers launches Anthropic's Claude Code CLI as
> its Claude backend. Claude Code is not included in or distributed with
> agent_wrappers. You install it on the host yourself, and the shared
> images download it from npm (`@anthropic-ai/claude-code`) when you
> build them. Claude Code is proprietary Anthropic software. Its use is subject
> to [Anthropic's legal agreements](https://code.claude.com/docs/en/legal-and-compliance),
> including the terms that apply to the account your token or key belongs to.
> You are responsible for reviewing and accepting those terms before using
> agent_wrappers with the Claude backend.

> **Codex CLI terms:** agent_wrappers launches OpenAI's Codex CLI as its Codex
> backend. The Codex CLI is not included in or distributed with agent_wrappers.
> You install it on the host yourself, and the shared images download it from
> npm (`@openai/codex`) when you build them. The Codex CLI is open source
> (Apache-2.0), but use of OpenAI's services through it is subject to
> [OpenAI's terms](https://openai.com/policies/) for the account your token or
> key belongs to. You are responsible for reviewing and accepting those terms
> before using agent_wrappers with the Codex backend.

> **Note:** The Claude backend has two permission modes, selected via
> `model.permission_mode`:
>
> - `"auto"` (default) launches with `--permission-mode auto`.
> - `"bypass"` launches with `--dangerously-skip-permissions`.
>
> If, within 5 seconds of the first message, Claude Code reports a permission
> mode other than `auto` or `bypassPermissions` (for example `default`), the
> wrapper restarts the session, up to five times, and then raises
> `PermissionModeError`.
>
> ```jsonc
> {
>   "model": {
>     "backend": "claude",
>     "permission_mode": "auto"   // or "bypass"
>   }
> }
> ```

### 2. Run the examples

Each example script calls an MCP tool and verifies the result.  The runner
skips unavailable host CLIs or Docker with a clear message. Docker examples use
the image's CLIs and do not require host CLI installations. Authentication is
validated during execution; missing or invalid credentials fail the example.
An explicitly named example that cannot run makes the runner exit nonzero:

```bash
TOKENS="--claude-token-file ~/tokens/claude.token --codex-token-file ~/tokens/codex.token"
bash examples/run_examples.sh $TOKENS              # run all examples (host + Docker)
bash examples/run_examples.sh $TOKENS host_claude  # run a single example
bash examples/run_examples.sh $TOKENS --fresh      # rebuild the image from scratch
PROVIDER_API_KEY=<key> bash examples/run_examples.sh   # via a provider; see below
```

First-party examples need the token file for each backend they include
(`host_claude` needs only `--claude-token-file`); the runner stops before
building anything when one is missing. Run an example directly with the same
flag, for example `python3 examples/host_claude.py --claude-token-file PATH`.

All examples default to **Claude Opus 5.5** (`claude-opus-5-5`) and
**GPT-6 Astra** (`gpt-6-astra`), whether launched through the runner or directly
with Python. These defaults apply to both first-party and provider
authentication. Set `CLAUDE_MODEL` or `CODEX_MODEL` to override them.

Docker examples prepare the shared CPU image once per runner invocation and both
execute its verified immutable image ID. Cached builds are the default. `--fresh`
pulls the declared bases and disables the cache while retaining the exact CLI
versions in [versions.json](containers/versions.json). It does not
upgrade the CLIs. Host-only selections make no Docker calls, including with
`--fresh`. No GPU image is needed for these examples.

Build and run a Docker example directly:

```bash
bash examples/build_container.sh
python3 examples/docker_claude.py --claude-token-file ~/tokens/claude.token
python3 examples/docker_codex.py --codex-token-file ~/tokens/codex.token
```

Direct scripts inspect `agent_wrappers_cpu:latest` and resolve an immutable ID;
they do not build or pull. The runner sets `AGENT_WRAPPERS_EXAMPLE_IMAGE` to its
build record's `image_id`; direct callers can set it to a retained immutable ID
to reuse that exact image. Both shell entry points also work by absolute path
from another directory. Activate the environment containing `agent_wrappers`,
or put its Python on PATH, before running examples.

The example builder delegates to [the shared builder](containers/README.md)
and emits its JSON record on stdout. Logs and evidence paths go to stderr;
records and version observations remain under `containers/output/`.
The example runner displays the immutable image ID and retained record path.
Example logs use fixed directories under `examples/output/`; archive them before
repeating a run if you need to retain evidence from both auth modes.

With a provider's key exported, the examples set `model.provider` and the one
key serves both backends; no token file is needed. The examples use the
provider whose key is exported; if keys for several are exported,
`EXAMPLE_PROVIDER` names one. `--first-party` runs them first-party even with
a key exported. Model names must be covered by that provider's file. See
`examples/provider_block.py`.

The Claude examples honor the `PERMISSION_MODE` environment variable (`auto`
by default, or `bypass`), so you can exercise either permission mode:

```bash
PERMISSION_MODE=auto bash examples/run_examples.sh --claude-token-file PATH host_claude
```

See `examples/` for the full source of each script.

### 3. Host-only usage

```python
from agent_wrappers import create_agent

agent = create_agent({
    "model": {"backend": "claude", "name": "claude-opus-5-5",
              "token_file": "~/tokens/claude.token"},
    "timeout": 300,
}, workspace_dir="./workspace")

agent.send_message("Summarize this workspace.")
agent.wait()
print(agent.result)
```

For Codex, switch to `{"backend": "codex", "name": "gpt-6-astra", "token_file": ...}`
with a Codex token file. Anything the task needs in the CLI's environment
(`CUDA_VISIBLE_DEVICES`, a venv's `PATH`) goes in
`create_agent(..., env_vars={...})`, since a host run inherits only an
allowlist (see [First-party tokens](#first-party-tokens)). Codex uses
`codex exec`, so each agent accepts one prompt; call `send_message()` once,
then `wait()`. See `examples/host_claude.py` and `examples/host_codex.py` for
complete runnable versions with MCP and post-run diagnostics.

### 4. With a Docker container

```python
from agent_wrappers import create_container, create_agent, remove_container

config = {
    "model": {"backend": "claude", "name": "claude-opus-5-5",
              "token_file": "~/tokens/claude.token"},
    "container": {
        "image": "agent_wrappers_cpu:latest",
        "workdir": "/workspace",
        "mounts": [{"host": "./my_project", "container": "/workspace", "mode": "rw"}],
    },
    "timeout": 300,
}

ctr = create_container(config)
try:
    agent = create_agent(config, container=ctr)
    agent.send_message("Fix the build errors in /workspace")
    agent.wait()
    print(agent.result)
finally:
    remove_container(ctr.name)
```

Build the shared CPU image with `bash examples/build_container.sh`. See
`examples/docker_claude.py` and `examples/docker_codex.py` for complete
runnable versions with MCP and container cleanup.

> **Container user provisioning:** `create_container()` provisions a non-root
> user inside the container matching the host UID/GID, so bind-mount
> permissions work transparently. Both backends run agents as this user.
> If the image already has an account at that UID (e.g. `ubuntu` at 1000 in
> Ubuntu 24.04 images), that account is reused with its own name and home.
> If the container image includes `sudo`, the agent's UID gets passwordless
> sudo, whether the account was created or reused. Install the agent CLIs where
> that user can run them (for example under `/usr/local`); `/root` is normally
> not readable by it.

**MCP server environment:** an MCP server that either CLI starts in a
container sees the container's own environment: the image's `ENV` plus
`create_container(env_vars=)`. Codex does not pass its environment to an MCP
server by default, so the Codex backend names the container's variables in
each server's `env_vars` setting, leaving out credential-shaped names.

**Container privileges:** `"privileged"` in the `container` block (default
`false`) selects the security flags a container starts with:

| `privileged` | Every container | Codex containers also get |
|--------------|-----------------|---------------------------|
| `false` | `--cap-add PERFMON` | `--security-opt apparmor=agent-bwrap --security-opt seccomp=unconfined` |
| `true` | `--privileged` | `--security-opt apparmor=agent-bwrap` |

The Codex column applies only when the host has the `agent-bwrap` profile
(`scripts/install-agent-apparmor.sh`); Codex's read-only sandbox needs it.
`PERFMON` is what perf needs. For ncu, an unprivileged container also needs
the host's NVIDIA driver to allow GPU profiling without `CAP_SYS_ADMIN`:
`scripts/enable-gpu-profiling.sh` is an example that sets it. The driver
reads the setting when it loads, so reload the NVIDIA driver or reboot the
host after running the script; `scripts/enable-gpu-profiling.sh --status`
shows the loaded driver's setting. `true` gives root in the container
root-level access to the host; set it only where that is acceptable. With
`false` the container is still not a hardened sandbox: the agent is root
through sudo, and `PERFMON` lets perf in the container measure the host's
other processes.

`--cap-add PERFMON` needs Docker Engine 23.0 or later and Linux 5.8 or later.
An Ubuntu generic kernel older than 6.8.0-98 (24.04) or 5.15.0-170 (22.04)
also refuses perf in these containers at Ubuntu's default
`kernel.perf_event_paranoid=4`
([Launchpad bug 2131046](https://bugs.launchpad.net/bugs/2131046), which
lists the fixed versions of Ubuntu's other kernels): update the kernel or
set `kernel.perf_event_paranoid=3` on the host.

Known costs of `false`, measured on an Ubuntu 24.04 arm64 host: a second
`perf record` that overlaps another one anywhere on the host fails
(`Permission error mapping pages`), perf has no tracepoint events or kernel
symbol names, and `numactl` fails (`get_mempolicy: Operation not permitted`)
under Docker's seccomp profile. Anything else that needs a capability Docker
does not grant by default also needs `true`.

## Config Format

Configs loaded from JSON must include `"config_version": 1`. `load_config()`
checks the version and backend. `check_config()` applies strict validation for
top-level keys, model keys, `access_level`, providers, and MCP compatibility.
Programmatically constructed configs do not need `config_version`.

Readiness checks are cumulative:

```python
check_config(config)                              # config only
check_config(config, tier=CheckTier.HOST)         # + credentials/CLI/Docker
check_config(config, tier=CheckTier.LIVE)         # + temporary real turn
```

`LIVE` uses a temporary workspace, a 120-second timeout, and a real model turn,
so it can incur a small charge. It removes task-specific prompts and MCP
configuration and asks the model to reply `OK`. It passes only when the turn
exits cleanly and the reply, with surrounding whitespace and punctuation
removed, is `OK` in any case; a failure shows the reply it got, truncated.
With a container config, the turn runs in a temporary container that is removed
afterwards with `docker rm -f`; if that command times out or can't be run, the
error is printed and the result is unchanged.

For full config examples with container and MCP settings, see
`examples/docker_claude.py` and `examples/docker_codex.py`.

### Session settings

Top-level keys for agent behavior:

| Key | Description |
|-----|-------------|
| `config_version` | Required in JSON config files; current value is `1` |
| `label` | Display name for console output and journal prefixes |
| `log_dir` | Host path for journal output files |
| `timeout` | Hard timeout in seconds |
| `verbose` | Full content in journal (no truncation) |
| `system_prompt` | Custom instructions (`--append-system-prompt-file` for Claude; `developer_instructions` for Codex); persistence through compaction has not been live-validated |
| `add_dirs` | Extra directories for `--add-dir` (list of container/host paths) |
| `mcp_server` | Host path to an MCP server script copied into the agent workdir |
| `mcp_config_path` | Direct path to a pre-existing MCP JSON config (fallback if `mcp_server` not set) |

### Model settings

Keys inside the `model` block:

| Key | Backends | Description |
|-----|----------|-------------|
| `backend` | all | `claude` or `codex` (required) |
| `name` | all | Model name passed to the CLI (`--model`) |
| `effort` | all | Reasoning effort level (`--effort`) |
| `access_level` | all | `full` (default), `read`, or `none`; restricts tool access. MCP requires `full` |
| `provider` | all | Name of a [provider](#providers) to route through. Omit to authenticate with `token_file` |
| `token_file` | all | Path to a file holding the first-party token (`~` expanded, relative to the working directory). Required without `provider`; not allowed with it. See [First-party tokens](#first-party-tokens) |
| `permission_mode` | claude | `auto` (default) → `--permission-mode auto`; `bypass` → `--dangerously-skip-permissions` |
| `max_thinking_tokens` | claude | Caps extended-thinking tokens (`0` = unset) |
| `max_output_tokens` | claude | Caps output tokens (`0` = unset) |
| `show_thinking_summaries` | claude | Pass `--thinking-display summarized` (default `true`) |
| `config_overrides` | codex | Extra `-c key=value` Codex config overrides; cannot re-enable account apps or plugins (see below) |

With `access_level="none"`, both backends automatically prepend the same
capability notice before caller instructions:

> This session is configured for no tool access. Only invoke tools actually provided to you. Do not claim an operation occurred without a confirming tool result.

Claude appends the combined text to its built-in system prompt; Codex receives
it through `developer_instructions`. An explicit Codex
`config_overrides.developer_instructions` still takes precedence over
`system_prompt`, with the notice prepended to that override. User messages are
unchanged. The notice accompanies the existing tool restrictions; `read` and
`full` receive no automatic notice.

Claude always runs with `--strict-mcp-config`, so only the wrapper's own MCP
config loads; in host mode this also ignores your user- and project-scope MCP
servers, matching Codex's `--ignore-user-config`. Codex account apps and
plugins are never loaded, at any access level, in host or container mode. A
Codex token's account otherwise brings ChatGPT apps and remote plugins into the
session; org policy is unaffected. Codex always runs with `features.apps`,
`features.plugins` and `features.remote_plugin` set to `false`; these are
passed after `config_overrides`, so a caller cannot turn them back on. Other
`features` keys in `config_overrides` are unaffected. Codex's
`shell_environment_policy.exclude` always lists `CLAUDE_CODE_OAUTH_TOKEN`,
`CODEX_ACCESS_TOKEN` and, in provider mode, the provider's key variable, so the
agent's shell commands do not see them; these are added to any exclusions in
`config_overrides`.

### Log directory output

When `log_dir` is set, each run writes:

| File | Contents |
|------|----------|
| `journal.txt` | Human-readable session log with timestamps |
| `journal_stdout.jsonl` | Raw JSONL events from the agent CLI |
| `journal_stdin.jsonl` | Messages sent to the agent |
| `agent_config.json` | Snapshot of the caller-supplied config; it records `token_file`'s path, never the token |
| `system_prompt.txt` | Snapshot of the custom prompt, including the automatic notice in `none` mode; excludes CLI built-in instructions |
| `provider_resolved.json` | What `model.provider` resolved to. Absent on a first-party run |

## First-party tokens

Without a provider, a model authenticates with the token in `model.token_file`
([Creating a token file](#creating-a-token-file) says how to make one):

| Backend | Token | Variable the CLI gets |
|---------|-------|-----------------------|
| `claude` | from `claude setup-token` | `CLAUDE_CODE_OAUTH_TOKEN` |
| `codex` | a Codex access token | `CODEX_ACCESS_TOKEN` |

The library reads the file each time it starts a CLI process, so a replaced
file is picked up by the next launch. It decodes the file as UTF-8 and strips
surrounding whitespace, and does nothing else with the contents: whether they
are a valid token is for the CLI to decide. Before a launch, the HOST check and
`create_container` look only at the file's metadata, and reject a file that is
missing, not a regular file, unreadable, readable by group or others, or
empty. A launch also rejects a file that is not UTF-8 text or holds only
whitespace. A launch or `create_container` that rejects the file raises
`TokenFileError`, a `FileNotFoundError` whose `issue` holds the message and the
remedy, on the host and in containers alike; the HOST and LIVE checks report it
as a `token_file` problem. Each message names the backend and the path, never
any part of the file.

The token reaches the CLI only as its variable. On the host the library sets
it in the CLI's environment. For a container it sets it in the environment of
a `docker exec -e NAME` client, and Docker passes it to the CLI (for Claude,
through an `sh -c` that `exec`s it), so it is never on a command line, never
in `docker inspect`, and never reaches the container's PID 1. The library
keeps no copy after the launch and writes the token nowhere;
`agent_config.json` records the path. The CLIs' own login files are never
read, copied or refreshed.

Journal lines, the CLI's stderr, Codex's reply file, and the config and system
prompt copies under `log_dir` pass through a filter that replaces any string
shaped like an Anthropic or OpenAI credential
(`journal.JOURNAL_CREDENTIAL_SHAPES`: Anthropic keys and OAuth tokens, OpenAI
keys, Codex access tokens, JWTs, also right after an escape in a JSON line or
after non-ASCII text) with `[REDACTED]`. The filter holds no copy of the
token. It also applies to `agent.result` and `agent.stderr`, so a reply that
contains such a string comes back masked.

Host runs get the same controlled environment as a container:

- A fresh config directory per launch, `CLAUDE_CONFIG_DIR` or `CODEX_HOME`,
  created (mode 0700) under `~/.cache/agent-wrappers/` and removed when the
  agent finishes or fails to start. The operator's `~/.claude` and `~/.codex`
  (stored logins, settings, hooks, instructions) do not reach the run.
- An allowlisted environment instead of this process's: `PATH`, `HOME`,
  `USER`, `LOGNAME`, `SHELL`, `LANG`, `LC_*`, `TZ`, `TMPDIR`, `TERM`, the
  proxy variables in either case, `SSL_CERT_FILE`, `SSL_CERT_DIR`,
  `REQUESTS_CA_BUNDLE` and `NODE_EXTRA_CA_CERTS`, plus the library's own
  variables (the token or provider settings, the config directory,
  `DISABLE_AUTOUPDATER=1`). Pass anything task-specific with
  `create_agent(..., env_vars=)`, as `create_container(..., env_vars=)` does
  for a container.

Every Claude launch, host and container, passes `--setting-sources user`, so
Claude loads settings only from its config directory. A `.claude/settings.json`,
`.claude/settings.local.json` or `CLAUDE.md` in the working directory or a
parent is not loaded. Managed (organization) settings still apply.

### Creating a token file

A token file holds just the token and must not be readable by group or others.
Use your own token. Don't share token files or use them to run agents for
other people, and keep them out of repositories.

**Claude.** Run `claude setup-token`. It opens a browser to approve access,
then prints a token that starts with `sk-ant-oat`. It doesn't save the token
anywhere. See Anthropic's
[Generate a long-lived token](https://code.claude.com/docs/en/authentication#generate-a-long-lived-token).

**Codex.** Codex access tokens exist in ChatGPT Business and Enterprise
workspaces whose owner allows members to create them and to use Codex locally
(Workspace settings > Permissions & roles).

1. Open [Access tokens](https://chatgpt.com/admin/access-tokens) and select
   **Create**.
2. Enter a name, select **Codex** if the dialog shows scopes, and choose a
   finite validity period rather than **No expiration**.
3. Select **Create** and copy the token, which starts with `at-`. It is shown
   only once.

See OpenAI's [Access tokens](https://learn.chatgpt.com/docs/enterprise/access-tokens).

**Saving it.** This command writes `~/tokens/claude.token` with mode 600 (use
`~/tokens/codex.token` for Codex); paste the token, press Enter, then Ctrl-D:

```bash
(umask 077 && mkdir -p ~/tokens && install -m 600 /dev/null ~/tokens/claude.token && cat > ~/tokens/claude.token)
```

`install` sets the mode before the token is written, also when the file
already exists, and a failed step stops the ones after it. The token never
appears on the command line.

## Providers

Without a provider an agent authenticates with its first-party token and talks
to its vendor's API. Naming a provider on the model routes it through an
external gateway instead:

```json
{"model": {"backend": "claude", "name": "claude-opus-5-5", "effort": "low",
           "provider": "my_gateway"}}
```

Note what `name` means here: with a provider set it is a key from the provider
file, not a vendor model name, and the file maps it to the gateway route. A
vendor model name works with a provider only if the provider file has an entry
by that name; otherwise it is a config error.

There are exactly two modes: with `model.provider` and without. Set it and the
key comes from the variable the provider file names. Omit it and
`model.token_file` is required.

First-party runs additionally reject an exported variable that would outrank
or redirect the token for the selected backend: `ANTHROPIC_BASE_URL`,
`ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_API_KEY`, `CLAUDE_CODE_USE_BEDROCK`,
`CLAUDE_CODE_USE_VERTEX`, `CLAUDE_CODE_USE_FOUNDRY` on `claude`;
`OPENAI_API_KEY`, `CODEX_API_KEY` on `codex`. An exported
`CLAUDE_CODE_OAUTH_TOKEN` or `CODEX_ACCESS_TOKEN` is neither rejected nor used:
the library sets the variable from `token_file`. That guard is specific to
first-party auth; provider mode does not check these. Provider mode removes
both token variables from the CLI's environment, and a host run in either mode
sees only the allowlisted environment.

There is no inherited default: every model that wants a gateway names one. A
config with eight model blocks says it eight times. The alternative is a
precedence rule, and a precedence rule is how one stage of eight ends up quietly
on a different auth path.

A provider is one JSON file. A reference file ships at
[`agent_wrappers/providers/examples/example_gateway.json`](agent_wrappers/providers/examples/example_gateway.json);
copy it as the starting point for your gateway. See
[docs/providers.md](docs/providers.md).

```bash
python3 -c "from agent_wrappers import available_providers; print(available_providers())"
```

A provider owns the facts a task should not have to repeat: the gateway route
each model name resolves to, its context window, the reasoning efforts it
accepts, and the backend it is paired with. A task names a provider, a model,
and an effort; it cannot override any of those. So the same model name means the
same thing in every task, and a route's quirks are recorded once where they were
discovered rather than copied into each config that uses it.

The effort a task asks for is snapped into the set its route accepts, so it is
not always the effort that gets sent: `max` means whatever that route's highest
rung is, and an unaccepted value steps down to the nearest one below it. The
value actually sent is recorded in `provider_resolved.json`. See
[docs/providers.md](docs/providers.md#effort-snapping).

Each entry names exactly one backend. A route worth running on both appears
twice under `-claude` and `-codex` keys, because the per-backend facts genuinely
differ — the two CLIs do not even share an effort vocabulary — and one row
cannot state both.

Adding a gateway means writing one JSON file and putting its directory on
`AGENT_WRAPPERS_PROVIDERS` (searched before the bundled directory, so it also
shadows bundled files). The filename is the provider name.
[docs/providers.md](docs/providers.md) has the schema and the reasoning behind
each field.

Resolution happens before launch, so an unmapped model name or a model on the
wrong backend is a config error rather than a failure two minutes into a run. A
backend mismatch names the twin entry to use; an unmapped name lists the entries
the provider does have. When `log_dir` is set, each run also writes
`provider_resolved.json` recording the route, window, and post-snap effort it
actually used, so a finished run stays readable after the provider file changes.

Each launch reads the key and, for a container, sets it in the environment of
a value-less `docker exec -e`, as for a first-party token: Claude gets it as
`ANTHROPIC_AUTH_TOKEN`, Codex under the name in `api_key_env`. The value is
never on a command line, in the image or in `docker inspect`, and never reaches
the container's PID 1. It must be exported on the host; creating a container
or launching with it unset or empty raises a `ValueError` naming it. As
journal lines arrive, the key is replaced wherever it appears, before the
credential-shape filter, because an agent that runs `env` for any innocent
reason would otherwise echo it into the logs; treat that as a safety net and
keep provider keys rotatable.

## MCP Server Setup

Point `mcp_server` at a Python script using `FastMCP`:

```json
"mcp_server": "/path/to/my_server.py"
```

The infrastructure copies the script into the agent's working directory,
generates backend-specific MCP configuration, and wires it into the CLI. See
`examples/example_mcp_server.py` and any of the runnable example scripts
(`examples/host_claude.py`, etc.) for end-to-end MCP usage. The Python
environment that runs the server needs `mcp[cli]` installed -- on the host via
`pip install -e ".[mcp]"`, or in the image for containerized agents.

MCP currently requires `model.access_level` to be `full`; restricted access
levels are rejected during config validation.

Only this server is loaded, in host mode too: Claude ignores your user- and
project-scope MCP servers, Codex your user config, and Codex account apps never
load (see [Model settings](#model-settings)).

## Public API Notes

Common entry points are exported from `agent_wrappers`:

- `load_config(path)` reads JSON and checks `config_version` plus
  `model.backend`.
- `check_config(config, tier=CheckTier.CONFIG)` returns a `CheckResult`.
  `HOST` adds machine prerequisites, including the token file, whose problems
  have kind `"token_file"` and the backend's `token_hint` as their remedy;
  `LIVE` adds one temporary real turn.
- `CheckResult.ok` is false when fatal problems were found;
  `raise_for_errors()` converts them to `ValueError`.
- `create_agent(config, container=None, workspace_dir=None, env_vars=None)`
  creates a `ClaudeAgent` or `CodexAgent`. `env_vars` is the extra environment
  of a host run, under the same rule as `create_container`'s; it is an error
  together with `container`.
- `create_container(config, name=None, env_vars=None)` creates a backend-specific
  Docker container. `env_vars` rejects credential-shaped names (anything ending
  `_API_KEY`, `_TOKEN`, `_SECRET`, `_PASSWORD`, `_KEY`, plus the provider's own
  key) and the variables the ambient guard watches, such as
  `ANTHROPIC_BASE_URL`; the library sets the credential variables itself. It enforces
  backend and credential safety at the execution boundary, but it is not a
  substitute for the complete config validation performed by `check_config()`
  or `load_config()`.
- `reject_credential_env_vars(env_vars, api_key_env=None)` raises on the
  `env_vars` names those two reject, so a caller can check them before
  starting anything.
- `remove_container(name, timeout=30)` removes a Docker container.
- `BACKEND_SPECS` maps each backend to its `BackendSpec`, including
  `credential_env` (the token variable), and the `token_hint` and `token_kind`
  that token-file messages use.

First-party runs use `model.token_file`. An unusable token file raises
`TokenFileError`, a `FileNotFoundError` subclass whose `issue` holds the
message and the remedy.

For providers:

- `available_providers()` lists the provider names found on the search path.
- `load_provider(name)` returns a validated provider file as a dict.
- `resolve_provider(config)` returns `(provider, route, entry)` for a config's
  model, or `({}, "", {})` when it names no provider.
- `check_ambient_credentials(config, env=None)` raises when a variable that
  would outrank or redirect the token is exported and no provider is named.
- `ProviderError` is the `ValueError` subclass every provider misconfiguration
  raises, so `except ValueError` handlers keep working.

## Project Structure

The modules are split by dependency level. `backend_specs.py` contains inert,
backend-specific facts that auth, validation, and preflight can import without
loading a runtime adapter. `auth.py`, `validation.py`, and `container.py` own
shared policy and mechanics. The `*_cli.py` adapters contain backend behavior:
process launch, setting the credential variable, event parsing, and session
lifecycle. `host.py` builds a host run's environment and config directory.
`preflight.py` coordinates those lower-level checks, while `wrapper.py` exposes
the unified execution API.

```
agent_wrappers/
├── __init__.py       # public API exports
├── auth.py           # shared credential policy: ambient guard, provider keys,
│                     #   token files
├── backend_specs.py  # dependency-light BackendSpec registry: CLI names,
│                     #   token variables, hints, and default images
├── host.py           # host runs: allowlisted environment, fresh config directory
├── preflight.py      # CheckTier, Problem, CheckResult, check_config
├── validation.py     # machine-independent config validation
├── container.py      # ContainerInfo dataclass + shared container provisioning
│                     #   (start_container, provision_agent_user, get_agent_uid_gid,
│                     #   exec_env, credential-safe Docker arguments)
├── journal.py        # filters applied to agent output before it is journaled:
│                     #   credential masking, codex catalog-noise drop
├── providers.py      # provider registry: search path, file schema, resolution,
│                     #   provider_resolved.json record
├── providers/        # site-local bundled provider files, left out of releases;
│                     #   examples/ holds the reference file, never loaded
├── prompts.py        # shared no-tool capability notice and prompt composition
├── wrapper.py        # AgentBackend Protocol, config loading, unified dispatchers
├── codex_cli.py      # Codex adapter: launch, events, token variable, lifecycle
└── claude_cli.py     # Claude adapter: launch, events, token variable, lifecycle

examples/
├── build_container.sh        # delegates to the shared CPU builder
├── run_examples.sh           # selects examples and prepares CPU once
├── container_image.py        # resolves immutable images for Docker examples
├── host_claude.py             # host-only Claude example with MCP
├── host_codex.py              # host-only Codex example with MCP
├── docker_claude.py           # Docker Claude example with MCP and cleanup
├── docker_codex.py            # Docker Codex example with MCP and cleanup
├── provider_block.py          # auth selection: a provider key or a token-file flag
└── example_mcp_server.py      # MCP server used by the example scripts

containers/
├── build.sh          # entry point for the shared CPU/GPU image builder
├── build.py          # plans, builds and verifies an image; retains its record
├── Dockerfile.cpu    # CPU image recipe
├── Dockerfile.gpu    # GPU image recipe: adds CUDA and Nsight
├── install-common.sh # installation steps shared by both recipes
├── install-clis.sh   # installs the pinned Claude and Codex CLIs
├── probe.py          # reports the built image's tools and versions
└── versions.json     # version pins for both images
```

## Contribution Guidelines
- This project is not accepting contributions at this time.

## Security
- Vulnerability disclosure: [SECURITY.md](SECURITY.md)
- **Do not file public issues for security reports.**

## License
This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

**Note**: Some dependencies may have different licenses. The Docker images used by this project download NVIDIA and third-party software governed by their own licenses and terms.
