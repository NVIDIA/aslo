# Providers

Without a provider an agent authenticates with the first-party token in `model.token_file` and
talks to its vendor's API. A *provider* routes it through an external gateway instead. A provider
is one JSON file that maps the model names a task uses to
the gateway's routes, along with the facts neither CLI can infer for a gateway route: the context
window, the reasoning efforts the route accepts, and the backend it is paired with.

A reference file ships at
[`agent_wrappers/providers/examples/example_gateway.json`](../agent_wrappers/providers/examples/example_gateway.json).
It is never loaded; copy it as the starting point for your own.

## Quick start

Put your provider file in a directory of its own and add that directory to the search path. The
filename is the provider name:

```bash
mkdir -p ~/agent_wrappers_providers
cp agent_wrappers/providers/examples/example_gateway.json ~/agent_wrappers_providers/my_gateway.json
# edit base_url, api_key_env and the models to match your gateway
export AGENT_WRAPPERS_PROVIDERS=~/agent_wrappers_providers
export PROVIDER_API_KEY=<your-key>      # the variable the file names in api_key_env
```

Then name the provider on the model. What follows is a model block, which an agent config nests
under `model`:

```json
{"backend": "claude", "name": "claude-opus-5-5", "effort": "high", "provider": "my_gateway"}
```

That is the whole change. `name` becomes a key from the provider file instead of a first-party
model name; a provider also excludes `token_file`, which is an error alongside it. Omit `provider`
and the config needs a `token_file` instead (see the README's "First-party tokens").

There is no inherited default, and nothing carries a provider from one model block to another: a
caller running eight agents through a gateway names it on all eight. That is deliberate. The
alternative is a precedence rule, and a precedence rule is how one of those eight ends up quietly on
a different auth path. Callers that drive several agents at once should surface the resolved auth
path per agent before starting, so a partial declaration is visible up front rather than after.

To check a file resolves before using it:

```bash
python3 -c "
from agent_wrappers import available_providers, resolve_provider
print(available_providers())
print(resolve_provider({'model': {'backend': 'codex', 'name': 'gpt-6-astra', 'provider': 'my_gateway'}}))
"
```

To list a provider's entries:

```bash
python3 -c "
from agent_wrappers import load_provider
for name, e in sorted(load_provider('my_gateway')['models'].items()):
    print(f\"{name:24} {e['backend']:7} {e['route']:40} {e['context_window']:>9,}\")
"
```

## Where provider files live

`AGENT_WRAPPERS_PROVIDERS` is an `os.pathsep`-separated list of directories searched **before** the
package's own `agent_wrappers/providers/` directory, so it both adds new providers and shadows
bundled ones without editing the package. First match wins. Only files directly in a searched
directory are providers; subdirectories such as `providers/examples/` are not searched.

Files placed directly in `agent_wrappers/providers/` are treated as site-local: they work in a
checkout, and source releases leave them out. The search path is the supported way to add a
provider.

The filename is the provider name (`my_gateway.json` -> `"provider": "my_gateway"`), which is why
there is no `name` field: one place to change it, no way for the two to disagree. It must match
`[A-Za-z0-9_-]+` and must not be `openai`, `oss`, or `azure`, which are Codex's own provider table
ids.

## The file

The reference file:

```json
{
  "base_url": "https://llm-gateway.example.com",
  "api_key_env": "PROVIDER_API_KEY",
  "wire_api": "responses",
  "models": {
    "claude-opus-5-5": {"route": "anthropic/claude-opus-5-5", "context_window": 200000, "backend": "claude"},
    "claude-opus-5-5-1m": {"route": "anthropic/claude-opus-5-5[1m]", "context_window": 1000000, "backend": "claude"},

    "gpt-6-astra": {"route": "openai/gpt-6-astra", "context_window": 400000, "backend": "codex", "efforts": ["low", "medium", "high", "xhigh"]},

    "open-model-claude": {"route": "example-org/open-model", "context_window": 262144, "backend": "claude", "efforts": ["low", "high"]},
    "open-model-codex": {"route": "example-org/open-model", "context_window": 262144, "backend": "codex", "efforts": ["none", "low", "high"]}
  }
}
```

The file is strict JSON, and unknown keys are rejected by name at both levels -- there is nowhere to
put a `//` comment or a `"comment"` key.

At the top level:

- `base_url` -- required. The gateway root. Codex gets `/v1` appended automatically.
- `api_key_env` -- required. The **name** of the environment variable holding the key, never the
  key. Each launch reads the value; for a container it is passed by name on `docker exec` (as
  `ANTHROPIC_AUTH_TOKEN` on claude, under this name on codex), so it stays off every command line
  and out of `docker inspect`. It must be a valid shell identifier
  (`^[A-Za-z_][A-Za-z0-9_]*$`), and it may not be a variable the ambient-credential guard
  watches for a backend that uses it -- on `claude` that is `ANTHROPIC_BASE_URL`,
  `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_API_KEY`, `CLAUDE_CODE_USE_BEDROCK`, `CLAUDE_CODE_USE_VERTEX`,
  and `CLAUDE_CODE_USE_FOUNDRY`; on `codex`, `OPENAI_API_KEY` and
  `CODEX_API_KEY`. Nor may it be either first-party token variable on any backend
  (`CLAUDE_CODE_OAUTH_TOKEN`, `CODEX_ACCESS_TOKEN`), since provider mode strips both. These rules are
  checked when a config selects the provider, not when the file loads. If you use more than one
  provider, give each its own variable.
- `models` -- required. A non-empty object of entries, keyed by the name a task will use.
- `wire_api` -- optional, `"responses"` (default) or `"chat"`. Codex only; a gateway that offers
  only chat completions has to say so.

A key holding the secret itself (`api_key`, `token`, `auth_token`, `secret`, `key`) is rejected with
a message saying so, as is a `name` key -- the filename is the provider name.

In each `models` entry:

- `route` -- required. What actually goes on the wire. Two entries may share one, as
  `open-model-claude` and `open-model-codex` do above.
- `context_window` -- required, a positive integer. Neither CLI can infer it for a gateway route,
  and both fail unhelpfully: codex dies on `context_window_exceeded`, and Claude Code silently
  clamps to 200,000.
- `backend` -- required, exactly one of `claude` or `codex`. The backend that completed a real turn
  on this route. Establish it by running one, not by assuming. A route worth running on both gets
  two entries.
- `efforts` -- every reasoning effort this pairing accepts, drawn from `none`, `low`, `medium`,
  `high`, `xhigh`, `max` on a codex entry, and from that set **minus `none`** on a claude entry,
  which Claude Code rejects before the request leaves the CLI. Required on a `codex` entry, since
  accepted values differ across Codex routes. Optional on a `claude` entry, needed only where the
  route validates the value itself. Order does not matter, since it is sorted on use, but it may
  not be empty and may not repeat a value. See [Effort snapping](#effort-snapping).

Files are validated on load, so a mistake surfaces as a message naming the file and the entry rather
than as a failed run. A few rules are stricter than they look, and each is a silent failure made
loud:

- **An Anthropic route on a claude entry must declare exactly 200,000**, or 1,000,000 with a `[1m]`
  suffix, because Claude Code sets that window from the route name and ignores what you declare.
  "Anthropic route" is a text test on the route: it contains `anthropic/`, or its last `/`-delimited
  segment begins with `claude-`. That catches `vendor/claude-clone` too, so a non-Anthropic model
  whose name starts with `claude-` will be held to the same window.
- **A window below 100,000 is rejected on a claude entry**, because Claude Code raises it silently.
- **A `[1m]` route cannot be paired with `codex`**, which would forward the literal suffix. On a
  claude entry `[1m]` forces the 1,000,000 window only when the route is also an Anthropic one; on
  any other route it is just a string the codex ban still applies to.

None of these apply to a codex entry, so a codex entry may name an Anthropic route with any window
it likes.

## Naming entries

Each key is a model paired with exactly one backend. A useful convention, followed by the reference
file:

- **Models only one backend drives get bare keys**: `claude-opus-5-5`, `gpt-6-astra`.
- **Models driven from either backend carry an explicit `-claude` or `-codex` suffix**:
  `open-model-claude` and `open-model-codex` are the same route reached two ways.
- **`-1m`** marks the `[1m]` form of an Anthropic route, which raises its window to 1,000,000.

The suffix is not decoration on the shared entries. The two CLIs do not share an effort vocabulary
-- Claude Code rejects `none`, while Codex can send it to routes that accept it; support for `max`
also varies by route -- so a single row cannot state the accepted efforts for both. One entry per
pairing keeps every field unambiguous.

Naming a model on the wrong backend is a config error that lists the entries available on the
requested backend. When the name has a twin on that backend, the error points straight at it
instead: `open-model-claude` on codex ends `Try: open-model-codex`.

## Effort snapping

`efforts` records the verified reasoning efforts for a route/backend pairing. It is a list rather
than a ceiling because a ceiling cannot describe a route that accepts rungs on both sides of one it
rejects: a ceiling above the rejected rung would send it and fail the turn. This is also why a non-Anthropic route reached through Claude Code needs
the field: such a route validates effort at the gateway just like its codex twin.

A requested effort is snapped into the list rather than passed through:

- `max` means *the most this route offers*, so it lands on the highest listed rung. That lets a task
  ask for maximum reasoning without knowing that one route spells its top `xhigh` and another
  spells it `max`.
- Anything else steps **down** to the nearest listed rung, so a task asking for less is never
  silently billed for more. It steps up only when nothing lower exists, since an unsupported value
  fails the turn outright and a more expensive answer beats no answer.
- A value the ladder does not know passes through unchanged, to fail at the gateway rather than be
  quietly rewritten.

The effort actually used is recorded per run; see [What a run records](#what-a-run-records).

Two limits on how much a green run proves about these lists:

- **A passing claude turn is not evidence the effort was honored.** Claude Code does not validate
  `--effort` against anything: an unrecognized value draws a warning and the turn proceeds. Only the
  *recorded* effort is checkable on claude entries; only codex entries, and non-Anthropic routes
  reached through Claude Code, fail loudly on an effort the gateway rejects.
- **A list can go stale in the permissive direction.** A gateway may start accepting a rung it
  rejected when the list was written. Nothing breaks -- a request for that rung steps to a listed
  one instead -- but the snap then costs more or less than asked for no reason. Re-walk a route's
  ladder before treating its list as current.

## What provider mode sets

Not optional tuning. Each is applied automatically -- listed here so the behavior is explicable, not
so you configure it.

On the claude backend, as environment variables:

| Variable | Value |
|----------|-------|
| `ANTHROPIC_BASE_URL` | the provider's `base_url` |
| `ANTHROPIC_AUTH_TOKEN` | the key itself, read from `api_key_env` at each launch. In a container it is set by name on the `docker exec`, so the value never reaches a command line or `docker inspect` |
| `ANTHROPIC_DEFAULT_HAIKU_MODEL`, `..._SONNET_MODEL`, `..._OPUS_MODEL` | the resolved route |
| `CLAUDE_CODE_MAX_CONTEXT_TOKENS` | the entry's `context_window` |
| `CLAUDE_CODE_NO_MODEL_FALLBACK` | `1` |
| `CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS` | `1` |

On the codex backend, as `-c` config overrides rather than environment:

| Override | Value |
|----------|-------|
| `cli_auth_credentials_store` | `ephemeral`, preventing provider turns from loading or refreshing first-party stored credentials |
| `model_provider` | the provider name |
| `model_providers.<name>.{name,base_url,env_key,wire_api}` | from the provider file; `base_url` gets `/v1` appended |
| `model_context_window` | the entry's `context_window` |
| `model_auto_compact_token_limit` | 90% of that window, so compaction fires before the wall rather than at it |
| `model_reasoning_effort` | the snapped effort, **only when the config names one** |
| `review_model` | the resolved route |

Host runs, provider runs included, get a fresh `CODEX_HOME` (and for Claude a fresh
`CLAUDE_CONFIG_DIR`) under `~/.cache/agent-wrappers/`, removed afterwards, and an allowlisted
environment; the README's "First-party tokens" lists it. Provider turns also force
`cli_auth_credentials_store="ephemeral"`, so they never load or persist a first-party login; the
override takes precedence over caller storage settings. No credential files are copied.

Provider runs strip the first-party token variables, `CLAUDE_CODE_OAUTH_TOKEN` and
`CODEX_ACCESS_TOKEN`, from the CLI's environment on both backends. Codex reads `CODEX_ACCESS_TOKEN`
even under ephemeral storage, so an exported token would otherwise reach a provider turn. A
provider's `api_key_env` therefore may not name either variable, on any backend.

On the codex backend, `shell_environment_policy.exclude` always lists both token variables and, in
provider mode, the provider's `api_key_env`, so the agent's shell commands do not see them. Codex's
default policy would pass them through. The wrapper adds these names to any exclusions the config
already sets.

Both backends pass the resolved route as `--model`.

Why the non-obvious ones:

- **`CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1`.** Claude Code sends a `clear_thinking` context-
  management beta that some gateway routes reject with a 400. The flag fixes them and
  `MAX_THINKING_TOKENS` does not. Prompt caching still works with it set.
- **Reasoning effort has to be snapped per route.** Some routes reject `max`; others accept `max`
  and reject rungs below it. See [Effort snapping](#effort-snapping). Note the gap in the codex
  table above: a codex config that names no effort at all emits no override, so Codex's own default
  reaches the gateway. Name an effort on codex entries.
- **`CLAUDE_CODE_MAX_CONTEXT_TOKENS` is set on every claude run**, to the entry's declared window.
  It is load-bearing for non-Anthropic routes, which honor it. It is inert for Anthropic routes,
  which Claude Code normalizes back to a recognized `claude-` name before applying the override, so
  it is set unconditionally rather than branched on route shape.
- **`[1m]` is therefore the only way to raise an *Anthropic* route's window.** The plain route
  reports `contextWindow: 200000` regardless of the variable, while the `[1m]` form reports
  `1000000`. The suffix changes the window Claude Code believes it has, and therefore when it
  auto-compacts; picking the plain key on a 1M-capable model does not fail, it just compacts around
  200k.
- **`CLAUDE_CODE_NO_MODEL_FALLBACK=1`**, so an overload retarget cannot land on an unmapped name.
- **`ANTHROPIC_DEFAULT_{HAIKU,SONNET,OPUS}_MODEL`** pinned to the resolved route. Claude Code's
  built-in background defaults are native names with no gateway route; unpinned, session titling
  emits `[claude-code:unrecognized_model]`.
- **`review_model`** pinned for the same reason: an unmapped name would otherwise reach the gateway
  if `/review` ever fired.

## What a run records

A run whose model names a provider writes `log_dir/provider_resolved.json` beside
`agent_config.json`, whenever a `log_dir` is configured at all:

```json
{
  "provider": "my_gateway",
  "source": ".../my_gateway.json",
  "base_url": "https://llm-gateway.example.com",
  "api_key_env": "PROVIDER_API_KEY",
  "wire_api": "responses",
  "route": "anthropic/claude-opus-5-5",
  "context_window": 200000,
  "backend": "claude",
  "efforts": null,
  "effort": "high"
}
```

`agent_config.json` holds only the provider's name, so without this a finished run stops being
readable the moment the provider file changes. It also settles what the snap did: `effort` is the
value actually sent, after snapping into the route's `efforts`. It is omitted entirely when the
config named no effort. The key's variable is named; its value never appears.

Its absence is also information -- no file means the run used a first-party token. A first-party run
removes any record it finds rather than leaving one behind, so a reused log directory cannot end up
claiming a gateway route that this run did not take.

## Known noise

Codex warns `Model metadata for <route> not found. Defaulting to fallback metadata; this can degrade
performance and cause issues` on every provider-mode run, because a gateway route name is not in its
catalog. It is one line, and the degradation it warns about is what `context_window` on each entry
exists to prevent -- codex is told the window explicitly rather than inferring it from metadata it
could not find.

Separately, and only sometimes: when codex refreshes its model catalog from a gateway that returns
an OpenAI-style `{"data": [...]}` instead of the `{"models": [...]}` it expects, it fails:

```
ERROR codex_models_manager::manager: failed to refresh available models:
  failed to decode models response: missing field `models`
```

It then dumps the gateway's entire model list to stderr, which would dominate captured logs.
`agent_wrappers` filters those lines out of both streams. The match requires a line to carry both
`codex_models_manager` and `failed to refresh available models`, so a real error mentioning either
one on its own survives.

## Caveats

- **`modelUsage[*].provider` reads `firstParty` on gateway routes**, so it is *not* a
  gateway-versus-first-party discriminator. The reliable signal is the model name in `modelUsage`,
  which is the full gateway route.
- `total_cost_usd` is computed by the CLI, not reported by the gateway, so do not compare provider
  run costs against first-party runs.
- Token counts depend on both the model and the input. Size context budgets using measured token
  usage rather than a fixed characters-per-token ratio.
