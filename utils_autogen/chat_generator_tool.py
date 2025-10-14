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

class ChatActionInput(BaseModel):
    chat_history: List[Dict[str, Any]] = Field(
        description=("Tool for logging the generated chat histories, the chat_history is JSON list of dictionaries, where each dictionary is a turn of conversation."
                     "Example: [{\"role_play\": \"Bob\", \"text\": \"Hey, how's it going?\", \"ts\": \"2020-04-27 09:00\"}, {\"role_play\": \"AI\", \"text\": \"I'm good, Bob! How about you?\", \"ts\": \"2020-04-27 09:02\"}, ....]"
                     "Make sure to generate AROUND 100-120 TURNS PER DAY, and with the ground truth memories scattered across the conversations."
        )
    )

class Result(BaseModel):
    observation: str

class ChatActionResult(BaseModel):
    result: Result

# -----------------------
# Config Schema
# -----------------------

class ChatToolConfig(BaseModel):
    description: str = "Logging down the chat histories."

# ChatTool 
class ChatTool(BaseTool[ChatActionInput, ChatActionResult], Component[ChatToolConfig]):
    component_config_schema = ChatToolConfig
    component_provider_override = "tools.chat_tool.ChatTool"

    def __init__(self, task_id, subtask_id, generated_task_dir):
        super().__init__(
            ChatActionInput,
            ChatActionResult,
            name="ChatTool",
            description="Tool for logging the generated chat history."
        )
        self.chat_histories_per_day = []
        self.chat_history_day_counter = 0 
        self.task_id = task_id
        self.subtask_id = subtask_id
        self.generated_task_dir = generated_task_dir

    async def run(self, args: ChatActionInput, cancellation_token: CancellationToken) -> ChatActionResult:
        try:
            chat_history = args.chat_history
            with open(f'{self.generated_task_dir}/chat_history_day_{self.chat_history_day_counter}.json', 'w') as f:
                json.dump(chat_history, f, indent=4)
            self.chat_histories_per_day.append(chat_history)
            self.chat_history_day_counter += 1
            return ChatActionResult(result=Result(observation=f'Chat history for day {self.chat_history_day_counter-1} written'))
        except Exception as e:
            print(f"Error writing chat history for day {self.chat_history_day_counter}: {e}")
            return ChatActionResult(result=Result(observation=f'Error writing to chat history {e}'))


    def _to_config(self) -> ChatToolConfig:
        return ChatToolConfig()

    @classmethod
    def _from_config(cls, config: ChatToolConfig) -> Self:
        raise NotImplementedError("ChatTool does not support config loading.")

