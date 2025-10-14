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

class TaskActionInput(BaseModel):
    task_specs: Dict[str, Any] = Field(
        description=("Tool for logging the generated task specifications as a json object which contains the (ground truth) task_description as a string, the evaluation_criteria as a list of json objects, the ground_truth_memory as a list of important information for later expanding into the chat histories by other agents, and the query_sentence as a string."
                     f"To use this tool for logging, use function calling with the tool named TaskTool, and provide the task specs as a json object as arguments  {{'task_specs': <the json object with the above fields>}}. NOTE THAT the json object should be valid with double quotes on the keys and values."
        )
    )

class Result(BaseModel):
    observation: str

class TaskActionResult(BaseModel):
    result: Result

# -----------------------
# Config Schema
# -----------------------

class TaskToolConfig(BaseModel):
    description: str = "Logging down the task specs."

# TaskTool 
class TaskTool(BaseTool[TaskActionInput, TaskActionResult], Component[TaskToolConfig]):
    component_config_schema = TaskToolConfig
    component_provider_override = "tools.task_tool.TaskTool"

    def __init__(self, task_id, subtask_id, generated_task_dir):
        super().__init__(
            TaskActionInput,
            TaskActionResult,
            name="TaskTool",
            description="Tool for logging the generated task specs."
        )
        self.task_id = task_id
        self.subtask_id = subtask_id
        self.generated_task_dir = generated_task_dir

    async def run(self, args: TaskActionInput, cancellation_token: CancellationToken) -> TaskActionResult:
        try:
            task_specs = args.task_specs
            with open(f'{self.generated_task_dir}/task_specs.json', 'w') as f:
                json.dump(task_specs, f, indent=4)
            task_specs_str = json.dumps(task_specs, indent=4)
            return TaskActionResult(result=Result(observation=f'Task specs written successfully: {task_specs_str}'))
        except Exception as e:
            print(f"Error writing task specs: {e}")
            return TaskActionResult(result=Result(observation=f'Error writing to task specs {e}'))


    def _to_config(self) -> TaskToolConfig:
        return TaskToolConfig()

    @classmethod
    def _from_config(cls, config: TaskToolConfig) -> Self:
        raise NotImplementedError("TaskTool does not support config loading.")

