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

"""Session capability guidance shared by the CLI backends."""

NO_TOOLS_NOTICE = (
    "This session is configured for no tool access. "
    "Only invoke tools actually provided to you. "
    "Do not claim an operation occurred without a confirming tool result."
)


def with_access_notice(prompt: str, access_level: str) -> str:
    if access_level == "none":
        return NO_TOOLS_NOTICE + ("\n\n" + prompt if prompt else "")
    return prompt
