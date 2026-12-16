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

"""Journal file names, and filters applied to agent output before it is journaled.

The filters are two independent concerns, both belonging at the point a line
arrives rather than at each write, because every backend fans one incoming line
out to several destinations.
"""

from __future__ import annotations

import re

JOURNAL_FILE = "journal.txt"
"""The human-readable journal every backend writes to its log directory."""

SYSTEM_PROMPT_FILE = "system_prompt.txt"
"""The system prompt as the agent got it: a snapshot in the log directory, and
for Claude also the file the CLI reads it from in the workdir."""

REDACTED = "[REDACTED]"
"""Marker left in place of a secret.  Deliberately visible: a silent deletion
looks like the agent printed nothing, which is harder to debug than an obvious
redaction.  It names no kind of secret, so it reads the same whichever one was
removed."""

CREDENTIAL_SHAPES = re.compile(
    r"sk-ant-[a-z]+\d{2}-[A-Za-z0-9_-]{20,}|"
    r"\bsk-(?:proj|svcacct|admin)-[A-Za-z0-9_-]{20,}|\bsk-[A-Za-z0-9]{40,}\b|"
    r"\bat-(?=[A-Za-z0-9_-]*\d)(?=[A-Za-z0-9_-]*[A-Z])[A-Za-z0-9_-]{24,}|"
    r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}",
    re.ASCII)
"""Strings shaped like an Anthropic or OpenAI credential: Anthropic keys and
OAuth tokens (``sk-ant-``), OpenAI keys (``sk-``), Codex access tokens
(``at-``) and JWTs.  ASCII word boundaries, so one right after non-ASCII text
still matches."""

JOURNAL_CREDENTIAL_SHAPES = re.compile(CREDENTIAL_SHAPES.pattern.replace(
    r"\b", r"(?:\b|(?<=\\[nrtbf])|(?<=\\u[0-9a-fA-F]{4}))"), CREDENTIAL_SHAPES.flags)
""":data:`CREDENTIAL_SHAPES`, also matching right after an escape inside a JSON
string.  Journal lines are JSON, and in ``"…\\nat-…"`` the ``n`` of the escape
is a word character, so ``\\b`` alone would not see the credential start."""


def redact(text: str | None, *secrets: str) -> str | None:
    """Replace credentials in *text* with :data:`REDACTED`.

    Each of *secrets* (a provider key) is replaced wherever it appears, then
    every match of :data:`JOURNAL_CREDENTIAL_SHAPES`. The shapes name no
    particular credential, so a first-party token is masked by its form alone
    and the library holds no copy of it. Secrets go first so that a key whose
    start happens to match a shape is still removed whole.

    A safety net, not a guarantee. An agent runs at ``access_level: "full"``
    with the key or token in its CLI's environment, so an agent that prints a
    process environment puts it into the journal, and from there into anything
    a caller derives from it. Keys should still be rotatable.

    Longer secrets are replaced first, so one secret that contains another is
    still removed whole rather than leaving its remainder in the text.

    Empty secrets are skipped. The guard is load-bearing rather than
    defensive: ``str.replace("", x)`` inserts the marker between every
    character, so an unset key would corrupt every line instead of passing
    them through.
    """
    if not text:
        return text
    for secret in sorted({s for s in secrets if s}, key=len, reverse=True):
        text = text.replace(secret, REDACTED)
    return JOURNAL_CREDENTIAL_SHAPES.sub(REDACTED, text)


# Both must be present. Codex logs many real errors on this stream, and
# matching either marker alone -- or just "ERROR" -- would swallow them.
_CATALOG_NOISE_MARKERS = (
    "codex_models_manager",
    "failed to refresh available models",
)


def is_model_catalog_noise(line: str) -> bool:
    """True for Codex's model-catalog refresh failure.

    When Codex refreshes its catalog from a gateway it can fail, because it
    expects ``{"models": [...]}`` while an OpenAI-compatible gateway can return
    ``{"data": [...]}``, and it logs the failure with the gateway's entire model
    list inlined. Across a long campaign that is a lot of noise in files already
    thousands of lines long, and it buries the real output.

    Whether it happens at all is version- or config-dependent, so the filter is
    kept as cheap insurance rather than removed -- it is two string matches on a
    stream that is already being walked, and
    :func:`drop_model_catalog_noise` reports a count, so if it ever fires again
    that is visible rather than mysterious.

    Dropped rather than truncated because nothing in the payload is
    diagnostic: the same list is available from ``/v1/models`` on demand.
    """
    return all(marker in line for marker in _CATALOG_NOISE_MARKERS)


def drop_model_catalog_noise(text: str | None) -> tuple[str | None, int]:
    """Strip catalog-noise lines from *text*, returning it and the drop count.

    The count is returned so the suppression can be recorded rather than being
    mysterious -- a reader who diffs against a raw codex run should be able to
    see that something was removed on purpose.
    """
    if not text:
        return text, 0
    kept = []
    dropped = 0
    for line in text.splitlines(keepends=True):
        if is_model_catalog_noise(line):
            dropped += 1
        else:
            kept.append(line)
    if not dropped:
        return text, 0
    return "".join(kept), dropped
