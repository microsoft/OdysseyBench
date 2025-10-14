# tools/office_tool.py

import json
from typing import List, Dict, Any
from pydantic import BaseModel, Field
from autogen_core import CancellationToken, Component, ComponentModel
from autogen_core.tools import BaseTool
from typing_extensions import Self


# -----------------------
# Input + Output Schemas
# -----------------------

class OfficeActionInput(BaseModel):
    actions: List[Dict[str, Any]] = Field(
        description=("List of one or more structured json action dictionaries to apply. Each dictionary represents an action to the OfficeTool."
                     "Example: [{\"app\": \"shell\", \"action\": \"command\", \"command\": \"ls /testbed/data\"}, "
                     "{\"app\": \"excel\", \"action\": \"read_file\", \"file\": \"sheet.xlsx\"}]"
        )
    )

class StepResult(BaseModel):
    action: Dict[str, Any]
    observation: str
    reward: float = 0.0
    done: bool = False
    info: Dict[str, Any] = {}

class OfficeActionResult(BaseModel):
    steps: List[StepResult]


# -----------------------
# Config Schema
# -----------------------

class OfficeToolConfig(BaseModel):
    env: ComponentModel
    description: str = "Interact with the OfficeBench environment using structured action dictionaries."


# -----------------------
# Office Tool
# -----------------------

class OfficeTool(BaseTool[OfficeActionInput, OfficeActionResult], Component[OfficeToolConfig]):
    component_config_schema = OfficeToolConfig
    component_provider_override = "tools.office_tool.OfficeTool"

    def __init__(self, env):
        super().__init__(
            OfficeActionInput,
            OfficeActionResult,
            name="OfficeTool",
            description="Tool for applying one or more actions to the Office environment."
        )
        self._env = env
        self.action_history = []
        self.env_history = []

    async def run(self, args: OfficeActionInput, cancellation_token: CancellationToken) -> OfficeActionResult:
        results = []
        print ('-'*30)
        for action in args.actions:
            obs, reward, done, info = self._env.step(json.dumps(action))
            # logging the history of actions and observations
            self.action_history.append(action)
            self.env_history.append(obs)
            print ('-'*30)
            print ('OBSERVATION', obs)
            print ('ACTION', str(action))
            print ('-'*30)
            results.append(StepResult(
                action=action,
                observation=str(obs),
                reward=reward,
                done=done,
                info=info or {}
            ))
            if done:
                break

        return OfficeActionResult(steps=results)

    def _to_config(self) -> OfficeToolConfig:
        return OfficeToolConfig(env=self._env.dump_component())

    @classmethod
    def _from_config(cls, config: OfficeToolConfig) -> Self:
        raise NotImplementedError("OfficeTool does not support config loading.")

