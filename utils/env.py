import json
import math
import os
import subprocess
import tempfile
from pathlib import Path
import time
from ruamel.yaml import YAML
import traceback
from termcolor import cprint
import re
from utils.config import BlueprintConfig, save_blueprint_config

#yaml = YAML()
#yaml.preserve_quotes = True  # Preserve the original quoting style
#yaml.width = 4096

from sklearn.feature_extraction.text import TfidfVectorizer
from typing import Dict, List, Tuple

from intercode.envs.ic_env import (
    IntercodeEnv,
    AGENT_OBS, EVAL_OBS, CORRUPT_GOLD, ACTION_EXEC, REWARD
)
from intercode.utils import get_container, timeout

import logging

# In the future, all of these functions should be imported from a single file
import apps
from utils.llm import ChatGPT, SimpleLLM

# the longest-running process is pdf_convert_to_word which takes ~58 seconds to process a 13 page document.
TIMEOUT_DURATION = 90

GIT_RESET_SCRIPT = "git reset --hard; git clean -fd;"
GIT_STATUS_SCRIPT = "git status --short;"

class OfficeAgentEnv(IntercodeEnv):
    """Gym environment for bash shell"""
    name = "officeagent_bash"

    def __init__(self, image_name: str, container_name: str, exp_config: BlueprintConfig, **kwargs):
        super(OfficeAgentEnv, self).__init__(image_name, container_name, **kwargs)
        # OfficeAgent states
        self.task = kwargs.get("task", '<undefined>')
        self.chat_histories = kwargs.get("chat_histories", None)
        self.run_neo_tasks = kwargs.get("run_neo_tasks", False)
        self.task_dir = kwargs.get("task_dir", None)
        self.subtask_id= kwargs.get("subtask_id", None)
        self.current_app = None
        self.available_apps = apps.AVAILABLE_APPS
        self.history = []
        self.exp_config = exp_config
        self.logger = logging.getLogger(__name__)
        self.chat_history_counter = 0

    def prepare_docker_env(self, testbed_dir, app_dir):
        self._prepare_docker_testbed(testbed_dir)
        self._prepare_docker_apps(app_dir)

    def _prepare_docker_testbed(self, testbed_dir):
        os.makedirs(testbed_dir, exist_ok=True)
        os.makedirs(f"{testbed_dir}/data", exist_ok=True)
        os.makedirs(f"{testbed_dir}/emails", exist_ok=True)
        os.makedirs(f"{testbed_dir}/calendar", exist_ok=True)
        command = [
            'docker', 'cp', f'{testbed_dir}', f'{self.container_name}:/'
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        assert result.returncode == 0, f"Prepare Testbed: Failed to copy testbed to container: {result.stderr}" 
    
    def _prepare_docker_apps(self, app_dir):
        # copy token to app dir
        copy_config_cmd = f"scp configs/private_config.yaml {app_dir}/private_config.yaml"

        # we'll dump this config file and pass the name so that we don't need to dump multiple times
        print ('preparing temp config file')
        with tempfile.NamedTemporaryFile(delete=False, suffix=".yaml", mode='w') as temp_file:
            save_blueprint_config(self.exp_config, temp_file)
            self.temp_file_path = temp_file.name
        copy_exp_config_cmd = f"scp {self.temp_file_path} {app_dir}/exp_config.yaml"
        
        subprocess.run(copy_config_cmd, shell=True)
        subprocess.run(copy_exp_config_cmd, shell=True)
        command = [
            'docker', 'cp', f'{app_dir}', f'{self.container_name}:/'
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        assert result.returncode == 0, f"Prepare Apps: Failed to copy apps to container: {result.stderr}"
        
        # BUG: There is a race condition since other containers may be copying exp_config.yaml
        # WE should run the commands to populate apps/ from main and then always know it won't change at copy time.
        print ('removing exp config file...')
        del_temp_file_cmd = f"rm {self.temp_file_path}"
        del_exp_config_cmd = f"rm {app_dir}/exp_config.yaml"
        # subprocess.run(del_temp_file_cmd, shell=True)
        #subprocess.run(del_exp_config_cmd, shell=True)
        #print ('exp config file removed...')
        
    def cache_docker_status(self, local_cache_dir, remote_cache_dir="/testbed"):
        os.makedirs(local_cache_dir, exist_ok=True)
        command = [
            'docker', 'cp', f'{self.container_name}:{remote_cache_dir}', f'{local_cache_dir}/'
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        assert result.returncode == 0, f"Cache Status: Failed to copy cache from container: {result.stderr} [Command: {command}]"

    def dump_history(self, output_dir):
        with open(f"{output_dir}/env_history.json", "w") as f:
            json.dump(self.history, f, indent=2)
    
    def _write_answer_to_docker(self, answer: str, file_path: str):
        answer = str(answer)
        answer = answer.replace('"', '').replace("'", '')
        command = [
            'docker', 'exec', self.container_name, 'bash', '-c', "echo '{}' > {}".format(answer, file_path)
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        # print('WRITE ANSWER COMMAND:', result)
        assert result.returncode == 0, f"Write Answer: Failed to write answer to container: {result.stderr}"
        
    def _write_task_spec_to_docker(self, evaluation: list, file_path: str):
        """
        Writes evaluation to a file in the docker container.
        Evaluation is expected to be a dictionary.
        """
        # first try to dump locally
        local_file_path = "task_spec.json"
        with open(local_file_path, "w") as f:
            json.dump(evaluation, f, indent=2)
        command = [
            'docker', 'cp', f'{local_file_path}', f'{self.container_name}:/testbed/data/{local_file_path}'
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        self.observation = f"Task spec written to /testbed/data/{local_file_path} successfully"
        # remove the local file after copying
        subprocess.run(['rm', local_file_path], capture_output=True, text=True)
        assert result.returncode == 0, f"Write Evaluation: Failed to write evaluation to container: {result.stderr}"
        
    def _write_chat_history_to_docker(self, chat_history: list, file_path: str):
        """
        Writes chat history to a file in the docker container.
        Chat history is expected to be a list of dictionaries.
        """
        try:
            logging.debug(f"Writing chat history to {file_path} in container {self.container_name}")
            local_file_path = f"chat_history_{self.chat_history_counter}.json"
            with open(local_file_path, "w") as f:
                json.dump(chat_history, f, indent=2)
            command = [
                'docker', 'cp', f'{local_file_path}', f'{self.container_name}:/testbed/data/{local_file_path}'
            ]
            result = subprocess.run(command, capture_output=True, text=True)
            self.observation = f"Chat histories written to /testbed/data/{local_file_path} successfully"
            # remove the local file after copying
            subprocess.run(['rm', local_file_path], capture_output=True, text=True)
            self.chat_history_counter += 1
        except Exception as e:
            error_message = f"Failed to write chat history to container: {e}"
            self.logger.error(error_message)  
        assert result.returncode == 0, f"Write Chat History: Failed to write chat history to container: {result.stderr}"

    def get_available_actions(self) -> List:
        current_app = self.current_app
        available_actions = list(apps.AVAILABLE_ACTIONS[current_app].keys())
        return available_actions

    def reset_container(self) -> None:
        self.workdir = "/"
        exit_code, output = self.container.exec_run(self.clean_cmd(GIT_RESET_SCRIPT), )
        if exit_code != 0:
            raise RuntimeError(f"Failed to reset `{self.ctr_name_eval}` container successfully: {output}")

    def check_valid_action(self, action: dict) -> bool:
        """Checks if action is valid"""
        try:
            assert 'app' in action and 'action' in action
            return True
        except AssertionError:
            return False
    
    def _minor_action_fix(self, action):
        proc_action = {}
        for k, v in action.items():
            if isinstance(v, list) and len(v) == 1:
                proc_action[k] = v[0]
            else:
                proc_action[k] = v
        return proc_action

    def exec_action(self, action_string: str) -> None:
        self.observation = None
        thinking_string = None
        try:
            if self.exp_config.experiment.use_thinking_tokens:
                # The new prompt requires the LLM to return <think>...</think><action>[JSON payload]</action>
                # parse out the thinking and action tokens. There may be whitespace between /think and action.
                match = re.match(r"<think>(.*?)</think>\s*<action>(.*)</action>", action_string)
                if match:
                    # thinking_string, action_string = match.groups()
                    thinking_string, action_string = match.groups()
                else:
                    raise ValueError(f"Malformed action string:{action_string}. Expected <think>...</think><action>[JSON payload]</action>")
            try:
                action = json.loads(action_string)
            except json.JSONDecodeError as e:
                action_string = action_string.split('</action>')[0]
                action = json.loads(action_string)

            action = self._minor_action_fix(action)
            assert self.check_valid_action(action)

            # special case for switch app
            if action['action'] == 'switch_app':
                action['app'] = 'system'

            is_cd_flag = False
            if action["app"] == "shell":
                command = action["command"]
                if isinstance(command, list):
                    command = ' '.join(command)
                is_cd_flag = command.startswith("cd")
                if is_cd_flag:
                    # TODO: What if multiple commands on one line w/ `cd` as first one?
                    cd_arg = command[command.index("cd ")+3:].strip()
                    new_path = self.simplify_path(self.workdir, cd_arg)
                    command = f"cd {new_path}"
            elif action["app"] == "system":
                if action["action"] == "switch_app":
                    if action["target_app"] not in self.available_apps:
                        raise ValueError(f"App {action['target_app']} not available")
                    self.current_app = action["target_app"]
                    def format_action_list():
                        return "\n".join([f"- {action}" for action in apps.AVAILABLE_ACTIONS[self.current_app].keys()])
                    self.observation = f"Successfully switched to app: {self.current_app}. Available actions:\n{format_action_list()}"
                elif action["action"] == "finish_task":
                    answer = action.get("answer", 'None')
                    self._write_answer_to_docker(answer, "/testbed/data/answer.txt")
                    self.observation = "Task finished"
                elif action["action"] == "write_task":
                    task_spec = action.get("task_details", "")
                    self._write_task_spec_to_docker(task_spec, "/testbed/data/task_spec.json")
                elif action["action"] == "write_chat_history":
                    chat_history = action.get("chat_history", [])
                    self._write_chat_history_to_docker(chat_history, "/testbed/data/chat_history.json")
                elif action["action"] == 'got_stuck':
                    answer = 'None'
                    self.observation = "Task failed"
                command = None
            else:
                if action["action"] in apps.AVAILABLE_ACTIONS[action["app"]]:
                    action_module = apps.AVAILABLE_ACTIONS[action["app"]][action["action"]]
                    command = action_module.construct_action(self.workdir, args=action)
                else:
                    command = None
                    self.observation = f"Error: Action {action['action']} not available in app {action['app']}"                                

            if command is not None:
                with timeout(seconds=TIMEOUT_DURATION):
                    cleaned_cmd = self.clean_cmd(command)
                    self.logger.info(f"Executing command: [{cleaned_cmd}]")
                    exit_code, output = self.container.exec_run(
                        cleaned_cmd,
                        workdir=self.workdir
                    )
                    self.logger.debug(f"Command output: [{output}]")
                    self.observation = output.decode("utf-8").split('OBSERVATION:')[-1].strip()
                    self.info[ACTION_EXEC] = exit_code == 0

                if is_cd_flag and self.info[ACTION_EXEC]:
                    self.workdir = new_path
                
                if self.observation == "" and action["app"] == "shell":
                    self.observation = f"Successfully executed command: {command}. The output was [{output.decode('utf-8')}]."

            if self.exp_config.experiment.use_thinking_tokens:
                self.history.append(({"thought": thinking_string, "action": action}, self.observation))
            else:
                self.history.append(({"action": action}, self.observation))
        except Exception as e:
            cprint('!!!!!!!!', color='red')
            cprint(e, color='red')
            # print the stack trace            
            traceback.print_exc()
            #output a log to the outputs folder
            # with open(f'{self.exp_config.experiment.exp_dir}/error.log', 'a') as f:
            #     f.write(f"Task: {self.task}\n")
            #     f.write(f"Error: {e}\n")
            #     f.write(f"Action: {action_string}\n")
            #     f.write(f"Traceback: {traceback.format_exc()}\n")
            #     f.write("=" * 20 + "\n")
            cprint('!!!!!!!!', color='red')
            self.observation = f"Error: {e}"
            if isinstance(e, json.JSONDecodeError):
                self.observation += " Malformed action! You must follow the given action JSON format!"
            self.info[ACTION_EXEC] = False
            self.history.append(({'action': action_string}, self.observation))
        return
            
    def get_reward(self) -> Tuple[float, Dict]:
        """
        The reward currently is calculated as a weighted sum of the following:
        - 0.33: (File System Diff) Difference in file system states between agent, gold command
        - 0.33: (File Content) Verify each file was correctly changed by agent using hashing
        - 0.33: (Observation) Verify that correct output was generated
        """
        # Reset evaluation container state
        exit_code, output = self.container_eval.exec_run(self.clean_cmd(GIT_RESET_SCRIPT))
        if exit_code != 0:
            raise RuntimeError(f"Failed to reset `{self.ctr_name_eval}` container successfully: {output}")
        
        # Run gold command(s) in evaluation container
        self.observation_eval = None
        try:
            if isinstance(self.gold, str):
                self.observation_eval = self.container_eval.exec_run(
                    self.clean_cmd(self.gold)).output.decode("utf-8")
            elif isinstance(self.gold, List):
                self.observation_eval = self.container_eval.exec_run(
                self.clean_cmd(";".join(self.gold))).output.decode("utf-8")
            self.info[CORRUPT_GOLD] = False
        except Exception as e:
            self.info[CORRUPT_GOLD] = True

        # Calculate Rewards
        reward, info = 0.01, {}
        info[REWARD] = {}

        # PART 1: Compare file system states
        diff_agent = self.parse_status(self.container.exec_run(self.clean_cmd(GIT_STATUS_SCRIPT)).output.decode("utf-8"))
        diff_eval = self.parse_status(self.container_eval.exec_run(self.clean_cmd(GIT_STATUS_SCRIPT)).output.decode("utf-8"))
        info["diff_miss"] = list(set(diff_eval) - set(diff_agent))
        info["diff_extra"] = list(set(diff_agent) - set(diff_eval))
        p1_score = round(0.33 * (1 - math.erf(len(info["diff_miss"]) + len(info["diff_extra"]))), 2)
        info[REWARD]["file_diff"] = p1_score
        reward += p1_score

        # PART 2: Check if files changed by both agent, gold commands were modified correctly
        p2_score = 0.33
        # Only check corrects of common changes that were added or modified
        filter_changes = lambda x: (x[1] in ["A", "??", "C"])
        diff_same = [x for x in list(set(diff_agent) & set(diff_eval)) if filter_changes(x)]
        
        if len(diff_same) > 0:
            same_changes = 0
            # Compute hashes for files and folders differently using md5 checksums
            get_hash_cmd = lambda x: f"md5sum {x}" if "." in x else f"md5deep -r {x}"

            for path in diff_same:
                hash_cmd = get_hash_cmd(path[0])
                agent_hash = self.container.exec_run(hash_cmd).output.decode("utf-8")
                gold_hash = self.container_eval.exec_run(hash_cmd).output.decode("utf-8")
                same_changes += 1 if agent_hash == gold_hash else 0
            
            info["diff_same"] = {"files": diff_same, "correct": same_changes, "total": len(diff_same)}
            p2_score = round(0.33 * (same_changes / len(diff_same)), 2)
        info[REWARD]["file_changes"] = p2_score
        reward += p2_score
        
        # PART 3: Compare agent, query answers
        info[AGENT_OBS] = self.observation
        info[EVAL_OBS] = self.observation_eval
        try:
            vect = TfidfVectorizer()
            tfidf = vect.fit_transform([info[AGENT_OBS], info[EVAL_OBS]])
            answer_similarity = tfidf * tfidf.T
            info["answer_similarity"] = answer_similarity.toarray()[0][1]
        except:
            info["answer_similarity"] = 1 if info[AGENT_OBS] == info[EVAL_OBS] else 0
        p3_score = round(0.33 * info["answer_similarity"], 2)
        info[REWARD]["answer_similarity"] = p3_score
        reward += p3_score

        self.reward = reward 
        self.info.update(info)

        self.logger.info(f"Info: {self.info}")
        self.logger.info(f"Reward: {self.reward}")
        return reward, info

    def close(self):
        self.logger.info("Beginning environment shutdown...")
        self.container.stop()
        self.logger.info("Agent, evaluation containers stopped")
    
    ############################
    ### MARK: Helper methods ###
    ############################

    def clean_cmd(self, action: str) -> str:
        """Cleans action string"""
        entrypoint = "/bin/bash" # IMAGE_TO_SETTINGS[self.image_name]
        # TODO: Fix the bracket problems
        # return f"{entrypoint} -c """{action.strip()}""""
        command = '{} -c """ {} """'.format(entrypoint, action.strip())
        logging.debug('COMMAND:', command)
        return command

    def parse_status(self, status: str) -> List:
        """Parses git status output into list of changes"""
        status_lst = status.split()
        changes = []
        for i in range(0, len(status_lst), 2):
            changes.append((status_lst[i+1], status_lst[i]))
        return changes

    def simplify_path(self, current: str, changed: str) -> str:
        """Resolves path from current working directory path and the argument of the `cd` command"""
        if not changed:
            return current
        if changed[0] == "/":
            current = ""

        path = []
        
        for segment in (current + "/" + changed).split("/"):
            if segment == "..":
                if path:
                    path.pop()
            elif segment and segment != ".":
                path.append(segment)

        return "/" + "/".join(path)
