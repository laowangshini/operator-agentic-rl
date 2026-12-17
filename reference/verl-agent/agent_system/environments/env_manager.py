# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Environment registration point for the chapter's returns task."""
from agent_system.environments.base import EnvironmentManagerBase


def make_envs(config):
    # The launcher and Ray worker hook install native_adapter.make_envs here.
    raise RuntimeError(
        "Use the operator-agentic-rl launcher (run.py) to register the task environment."
    )
