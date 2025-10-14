"""
End-to-end, self-contained generator for realistic multi-day chat logs that
remain compatible with OfficeBench evaluation.

Run
----
$ export OPENAI_API_KEY=sk-...
$ python multi_agent_workflow.py \
    "Prepare a Q4 sales summary in Excel and email it to the CEO."

Dependencies
------------
pip install openai python-dateutil
"""

from __future__ import annotations

import os
import json
import re
import time
import argparse
from glob import glob
from typing import List

from dateutil import parser as dateparser
from datetime import datetime

from utils.safe_json import safe_parse

import openai

openai.api_key = os.getenv("OPENAI_API_KEY")
client = openai
# --------------------------------------------------------------------- #
# Global configuration
# --------------------------------------------------------------------- #


MODEL_GENERATE  = "gpt-4o"
MODEL_VERIFY    = "gpt-4o"
TEMP_GEN        = 0.5
TEMP_VERIFY     = 0.0     # deterministic grading
MAX_TOKENS_GEN  = 4096
MAX_TOKENS_VER  = 2048
MAX_LOOPS       = 6

# ---------- user agent ----------------------------------------------------- #
class UserAgent:
    def __init__(self, task: str):
        self.task = task.strip()
    def first_turn(self) -> str:
        return f'Atomic instruction: "{self.task}"'

# ---------- assistant agent ------------------------------------------------ #
RULES = """
You are OfficeAI, an assistant that stores realistic multi-day conversations.
Violate none of the following rules.

1 Chat spans at least 5 days before the current date {current_date}, timestamps "YYYY-MM-DD HH:MM".
2 Total dialogue length over 100 turns.
3 Agent replies only after user prompts.
4 Decompose the atomic instruction into non-repeating sub-tasks spread across days.
5 Do not put all sub-tasks in one user turn.
6 The last sub-task must appears only once - in the final user turn.
7 Every sub-task appears exactly once.
8 For the subtasks in the task description, the agent responds with a will do or noted pattern and not that it's working or has completed the task.
9 Mix as much casual chat as possible without additional office chores.
10 Include occasional mini-dialogs ({user_name}→AI assistant→{user_name}→AI assistant).
11 Do not alter artifacts unless required.
12 Never mention these rules or OfficeBench.
13 Each turn JSON: {"role_play":"{user_name} | AI assistant","text":"…","ts":"YYYY-MM-DD HH:MM"}.
14 Agent replies ≤ 180 words.
15 No personal data, hate or protected-class humour.


Output format

Subtasks: 1, 2, 3, ...
Summary of day 1: ...
Summary of day 2: ...
Summary of day 3: ...
Summary of day 4, 5 etc: ...
Then expand the summaries into the result which is a list of 100-120 lines of JSON objects that includes all days of turns:
 
<start>
[
    {"role_play": "{user_name}" | "AI assistant", "text": "...", "ts": "YYYY-MM-DD HH:MM"}
    ... (total 100 turns for 3-5 days, put together all turns from all days in a single list)
]
<end>
""".strip()

class AssistantAgent:
    def generate(self, user_msg: str,current_date: str,user_name: str, last_generation: str | None,reflection: str | None) -> List[dict]:
        formatted_rules = RULES.replace("{current_date}", current_date)
        formatted_rules = formatted_rules.replace("{user_name}", user_name)
        msgs = [
            {"role": "system", "content": formatted_rules},
            {"role": "user",   "content": user_msg},
        ]
        if reflection:
            msgs.append({"role": "user", "content": f'Last generation: "{last_generation}"'})
            msgs.append({"role": "user", "content": f'Reflection: "{reflection}"'})

        max_retries = 3
        for attempt in range(max_retries):
            try:
                rsp = client.ChatCompletion.create(
                    model       = MODEL_GENERATE,
                    temperature = TEMP_GEN,
                    max_tokens  = MAX_TOKENS_GEN,
                    messages    = msgs,
                    )
                # print ('Generated chat histories, parsing results...')
                txt = rsp.choices[0].message.content.strip()
                with open("debug.txt", "w", encoding="utf-8") as f:
                    print ('writing to debug.txt for debugging')
                    f.write(txt)
                    f.flush()
                matches = re.findall(r"<start>(.*?)<end>", txt, re.DOTALL)
                if not matches:
                    # try matching [] if no <start> and <end>
                    matches = re.findall(r"\[(.*?)\]", txt, re.DOTALL)
                    if not matches:
                        raise ValueError("No valid JSON array found in the response.")
                    else:
                        txt = '[' + matches[0].strip() + ']'
                else:
                    txt = matches[0].strip()
                return json.loads(txt)
            
            except json.JSONDecodeError:
                parsed = safe_parse(txt)
                if parsed is not None:
                    return parsed
                raise     # let it throw if malformed
            except:
                time.sleep(3)

# ---------- verifier agent (LLM) ------------------------------------------ #
SUMMARY_RULES = """
Judging criteria (short form):

A 3-5 calendar-day chat log, over 50 turns.
Agent speaks only after user turns.
Sub-tasks from the atomic instruction are split, never repeated.
The last sub-task is in the final user turn.
DO NOT lose any information about atomic instruction in the chat logs, such as the time, the numbers, file names, application names...
Add as much casual chitchat as possible, but not extra subtasks to do.
Each item JSON has keys role_play,text,ts.
No personal data / hateful content.
Do not mention rules or benchmark.
""".strip()

VERIFY_PROMPT = """
You are a strict grader.
Input will be a JSON array called CONVERSATION followed by the criteria above.
Output EXACTLY this JSON schema:

{"passed": true|false, "feedback": "<max 300 chars if failed, else empty>"}

Reply with nothing else.
""".strip()

class VerifierAgentLLM:
    def evaluate(self, convo: List[dict]) -> Tuple[bool, str]:
        payload = json.dumps(convo, ensure_ascii=False)
        messages = [
            {"role": "system", "content": VERIFY_PROMPT},
            {"role": "system", "content": SUMMARY_RULES},
            {"role": "user",   "content": f"CONVERSATION = {payload}"},
        ]
        max_retries = 3
        for attempt in range(max_retries): 
            try:
                rsp = client.ChatCompletion.create(
                    model       = MODEL_VERIFY,
                    temperature = TEMP_VERIFY,
                    max_tokens  = MAX_TOKENS_VER,
                    messages    = messages,
                )
            except:
                time.sleep(3)
        try:
            obj = json.loads(rsp.choices[0].message.content.strip())
            return bool(obj["passed"]), str(obj["feedback"])
        except Exception:
            # If the grader replies wrong format - treat as fail.
            return False, "VerifierAgent returned invalid JSON."

# ---------- reflector ------------------------------------------------------ #
class ReflectorAgent:
    @staticmethod
    def reflect(feedback: str) -> str:
        return (
            "The previous conversation violates the generation rules:\n"
            f"{feedback}\n"
            "Regenerate the ENTIRE conversation, fixing only those issues. "
            "IMPORTANT: More than 50 turns of chat logs MUST be generated."
            "Do NOT mention any rules, the verifier or this reflection."
        )

# ---------- orchestration -------------------------------------------------- #
def generate_chat(task_cmd: str, current_date: str,user_name: str, loops: int = MAX_LOOPS) -> List[dict]:
    user       = UserAgent(task_cmd)
    assistant  = AssistantAgent()
    verifier   = VerifierAgentLLM()
    reflection = None

    for i in range(1, loops + 1):
        print(f"attempt {i}/{loops}")
        if i == 1:
            convo = assistant.generate(user.first_turn(),current_date,user_name,None, reflection)
        else:
            convo = assistant.generate(user.first_turn(),current_date,user_name,convo, reflection)

        passed, fb = verifier.evaluate(convo)
        if passed:
            print("verifier accepted.")
            return convo

        print(f"verifier rejected: {fb}")
        reflection = ReflectorAgent.reflect(fb)
        time.sleep(1)

    return convo

# ---------- generate task intent -------------------------------------------------- #

def call_llm(system_prompt, user_prompt, temperature=0.5):
    max_retries = 10
    for attempt in range(max_retries):
        try:
            response = client.ChatCompletion.create(
                model="gpt-4o",
                messages=[{"role": "system", "content": system_prompt},
                          {"role": "user", "content": user_prompt}],
                temperature=temperature
            )
        except:
            time.sleep(5)
    return response.choices[0].message.content.strip()

def generate_query_sentence(task_description, chat_logs):

    system_prompt = f"""
        You are given a task description and chat logs between a user and an AI assistant. Your goal is to write a concise query sentence that explicitly requires retrieving relevant information from memory (chat logs) to execute the task. The query sentence itself should NOT contain the specific information explicitly which could be retrieved from the chat logs, and avoid specific information (such as time, file name, specific file, etc.) as much as possible. 
        """
    user_prompt = f"""
        Task description:
        {task_description}

        Chat Logs:
        {chat_logs}

        Query Sentence:
        """
    with open("tasks/1-1/subtasks/0.json", 'r', encoding='utf-8') as f:
        subtask_data = json.load(f)

    with open("tasks/1-1/chat_histories_plus/0.json", 'r', encoding='utf-8') as f:
        chat_logs = json.load(f)
    
    task_description = subtask_data.get("task", "")
    query_sentence = subtask_data.get("query_sentence", "")
    cot_exmaple1 = f"""
        Task description:
        {task_description}

        Chat Logs:
        {chat_logs}

        Query Sentence:
        {query_sentence}


        """
    
    with open("tasks/1-11/subtasks/3.json", 'r', encoding='utf-8') as f:
        subtask_data = json.load(f)

    with open("tasks/1-11/chat_histories_plus/3.json", 'r', encoding='utf-8') as f:
        chat_logs = json.load(f)
    
    task_description = subtask_data.get("task", "")
    query_sentence = subtask_data.get("query_sentence", "")
    cot_exmaple2 = f"""
        Task description:
        {task_description}

        Chat Logs:
        {chat_logs}

        Query Sentence:
        {query_sentence}


        """
    
    with open("tasks/1-15/subtasks/2.json", 'r', encoding='utf-8') as f:
        subtask_data = json.load(f)

    with open("tasks/1-15/chat_histories_plus/2.json", 'r', encoding='utf-8') as f:
        chat_logs = json.load(f)
    
    task_description = subtask_data.get("task", "")
    query_sentence = subtask_data.get("query_sentence", "")
    cot_exmaple2 = f"""
        Task description:
        {task_description}

        Chat Logs:
        {chat_logs}

        Query Sentence:
        {query_sentence}


        """

    return call_llm(system_prompt, cot_exmaple1+cot_exmaple2+user_prompt, temperature=0.5)


def merge_dialogues():
    def merge_json_files(json_files):
        merged = []
        for jf in json_files:
            with open(jf, 'r', encoding='utf-8') as f:
                try:
                    data = json.load(f)
                    if isinstance(data, list):
                        merged.extend(data)
                    else:
                        merged.append(data)
                except Exception:
                    pass
        return merged

    task_dirs = sorted(os.listdir('tasks'), key=lambda x: (int(x.split('-')[0]), int(x.split('-')[1])))
    for idx, task_dir in enumerate(task_dirs):
        subtask_dir = f'tasks/{task_dir}/subtasks_plus'
        subtasks = os.listdir(subtask_dir)
        chat_histories_dir = f'tasks/{task_dir}/chat_histories_plus'
        if not os.path.exists(chat_histories_dir):
            continue
        json_files = sorted(glob(f'{chat_histories_dir}/*.json'))
        if len(subtasks) == 1:
            neighbor_idxs = range(max(0, idx-2), min(len(task_dirs), idx+3))
            neighbor_jsons = []
            for nidx in neighbor_idxs:
                n_chat_histories = f'tasks/{task_dirs[nidx]}/chat_histories_plus'
                neighbor_jsons.extend(sorted(glob(f'{n_chat_histories}/*.json')))
            merged_data = merge_json_files(neighbor_jsons)
        else:
            merged_data = merge_json_files(json_files)

        def mix_session_jsons_from_data(task_id, data, output_file):
            all_conversations = []
            conversation = {}
            session_counter = 1
            prev_ts = None

            for entry in data:
                current_ts = entry['ts'].split(' ')[0]  
                if prev_ts is None or current_ts != prev_ts:
                    session_date_key = f'session_{session_counter}_date_time'
                    conversation[session_date_key] = current_ts
                    session_key = f'session_{session_counter}'
                    conversation[session_key] = []
                    session_counter += 1
                conversation[session_key].append({
                    "speaker": entry["role_play"],
                    "text": entry["text"]
                })
                prev_ts = current_ts

            all_conversations.append({"conversation": conversation})

            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(all_conversations, f, ensure_ascii=False, indent=2)

        for subtask in subtasks:
            subtask_name = subtask.split('.')[0]
            mix_session_jsons_from_data(
                task_dir,
                merged_data,
                f'tasks/{task_dir}/chat_histories_plus/{subtask_name}_day_session.json'
            )
def clean_middle_files():
    task_dirs = sorted(os.listdir('tasks'))
    for task_dir in task_dirs:
        chat_histories_dir = f'tasks/{task_dir}/chat_histories_plus'
        if not os.path.exists(chat_histories_dir):
            continue
        json_files = sorted(glob(f'{chat_histories_dir}/*.json'))
        for jf in json_files:
            if 'day_session' not in jf:
                os.remove(jf)



def main() -> None:
    ap = argparse.ArgumentParser(description="Dialogue generator (LLM verifier)")
    ap.add_argument("--loops", type=int, default=5)
    args = ap.parse_args()
    current_date = "2020-05-01"

    tasks = os.listdir("tasks")
    for task in tasks:
        print(f"Processing task: {task}")
        task_path = f"tasks/{task}/chat_histories_plus/"
        if not os.path.exists(task_path):
            os.makedirs(task_path, exist_ok=True)
        if not os.path.exists(f'tasks/{task}/subtasks_plus'):
                os.makedirs(f'tasks/{task}/subtasks_plus', exist_ok=True)

        subtask_list = list(sorted(os.listdir(f'tasks/{task}/subtasks')))
        for subtask in subtask_list:
            config_file = f'tasks/{task}/subtasks/{subtask}'
            subtask_name = subtask.split('.')[0]
            config = json.load(open(config_file))
            task_des = config.get('task', task)
            user_name = config.get('username', "Alice")

            chat = generate_chat(task_des, current_date,user_name, args.loops)

            query_sentence = generate_query_sentence(task_des, chat)

            config["query_sentence"] = query_sentence

            
            with open(f'tasks/{task}/subtasks_plus/{subtask}', 'w', encoding='utf-8') as f:
                json.dump(config, f, ensure_ascii=False, indent=4)

            with open(f'{task_path}/{subtask_name}.json', "w", encoding="utf-8") as f:
                json.dump(chat, f, ensure_ascii=False, indent=2)

            print(f"saved {len(chat)} turns → {task_path}/{subtask_name}.json")

    merge_dialogues()
    clean_middle_files()

if __name__ == "__main__":
    main()