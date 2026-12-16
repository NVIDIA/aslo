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

"""How the examples authenticate: a provider, or a first-party token file.

With a provider: register a provider file (see ``docs/providers.md``) and
export the key its ``api_key_env`` names::

    export AGENT_WRAPPERS_PROVIDERS=/path/to/your/providers
    export PROVIDER_API_KEY=<your-key>

Exporting a provider's key selects it: the examples route through the
provider whose ``api_key_env`` variable is set. If keys for several are
exported, name one in ``EXAMPLE_PROVIDER``. Model overrides must name entries
in that provider's file for the selected backend.

First-party: pass the token file for the example's backend on its command
line, as ``run_examples.sh`` does::

    python3 examples/host_claude.py --claude-token-file ~/tokens/claude.token
    python3 examples/host_codex.py --codex-token-file ~/tokens/codex.token

With no provider key exported that is the path taken; ``--first-party``
takes it even when one is. The file holds just the token (``chmod 600``); the
library reads it and passes it to the CLI as the vendor's variable.

There is no route table here. The routes, context windows, per-route effort
sets, and the backend each route is paired with live in the provider file,
which is the single source of truth. The examples only name a provider and a
model.
"""

import argparse
import json
import os
import sys

from agent_wrappers import ProviderError, available_providers, load_provider

SELECT_ENV = "EXAMPLE_PROVIDER"
TOKEN_FLAGS = {"claude": "--claude-token-file", "codex": "--codex-token-file"}
TOKEN_HINTS = {
    "claude": "run 'claude setup-token' and save the token to a file, chmod 600",
    "codex": "create a Codex access token in your ChatGPT workspace settings "
             "and save it to a file, chmod 600",
}


def _options(argv=None):
    """The auth flags from *argv* (default: this script's own arguments)."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--first-party", action="store_true")
    for flag in TOKEN_FLAGS.values():
        parser.add_argument(flag)
    options, _rest = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    return options


def _declared_key(name: str) -> str:
    """The ``api_key_env`` a provider file declares, read without validating it."""
    from agent_wrappers.providers import provider_search_path
    for directory in provider_search_path():
        path = directory / f"{name}.json"
        if path.is_file():
            try:
                return str(json.loads(path.read_text(encoding="utf-8")).get("api_key_env") or "")
            except (ValueError, AttributeError):
                return ""
    return ""


def _key_is_exported(name: str) -> bool:
    try:
        return bool(os.environ.get(load_provider(name)["api_key_env"]))
    except ProviderError:
        # A file that does not load is an error only when its key is exported:
        # then the caller meant to use it, and a first-party run would hide the
        # mistake. Otherwise it must not break first-party runs.
        if os.environ.get(_declared_key(name)):
            raise
        return False


def selected(argv=None) -> str:
    """The provider the examples route through, or ``""`` for first-party.

    ``--first-party`` wins, then ``EXAMPLE_PROVIDER``. Otherwise it is the
    provider on the search path whose key is exported. Several raise rather
    than guess an auth path.
    """
    if _options(argv).first_party:
        return ""
    name = os.environ.get(SELECT_ENV, "")
    if name:
        return name
    keyed = [n for n in available_providers() if _key_is_exported(n)]
    if len(keyed) > 1:
        raise ValueError(f"keys for several providers are exported ({', '.join(keyed)}); "
                         f"set {SELECT_ENV} to choose one")
    return keyed[0] if keyed else ""


def token_file(backend: str, argv=None) -> str:
    """The first-party token file given for *backend*; exits naming the flag if none."""
    path = getattr(_options(argv), TOKEN_FLAGS[backend].lstrip("-").replace("-", "_"))
    if not path:
        sys.exit(f"First-party {backend} examples need {TOKEN_FLAGS[backend]} PATH "
                 f"({TOKEN_HINTS[backend]}), or a provider key exported for provider mode.")
    return path


def token_file_problems(backends, argv=None) -> list:
    """The library's check of the token file given for each of *backends*.

    Lets a runner stop before building anything; messages name the path and
    the kind of token, never any part of the file.
    """
    from agent_wrappers.auth import token_file_issue
    options = _options(argv)
    problems = []
    for backend in backends:
        path = getattr(options, TOKEN_FLAGS[backend].lstrip("-").replace("-", "_"))
        issue = path and token_file_issue({"model": {"backend": backend, "token_file": path}})
        if issue:
            problems.append(str(issue))
    return problems


def provider_key_problem(argv=None) -> str:
    """Why the selected provider's key is missing, or ``""`` when it is exported.

    Lets a runner stop before building anything. Only ``EXAMPLE_PROVIDER`` can
    select a provider whose key is not exported; otherwise a provider is
    selected because its key is.
    """
    name = selected(argv)
    if not name:
        return ""
    key = load_provider(name)["api_key_env"]
    if os.environ.get(key):
        return ""
    return (f"{SELECT_ENV} selects provider {name!r}, but ${key} is not exported; "
            "export it, or pass --first-party with token files")


def auth_kwargs(backend: str, argv=None) -> dict:
    """``{"provider": NAME}`` or ``{"token_file": PATH}`` for an example's model block.

    Spread into the ``model`` block. The provider is not keyed by backend --
    each provider entry already names the backend it is paired with -- but a
    token file is, since each backend has its own token.
    """
    name = selected(argv)
    return {"provider": name} if name else {"token_file": token_file(backend, argv)}


def mode_banner(argv=None) -> str:
    """Short description of how the turn will authenticate; paths only, never tokens."""
    name = selected(argv)
    if not name:
        options = _options(argv)
        given = [f"{backend} {getattr(options, flag.lstrip('-').replace('-', '_'))}"
                 for backend, flag in TOKEN_FLAGS.items()
                 if getattr(options, flag.lstrip("-").replace("-", "_"))]
        return "first-party token files: " + (", ".join(given) or "none given")
    return f"provider {name!r} via ${load_provider(name)['api_key_env']}"
