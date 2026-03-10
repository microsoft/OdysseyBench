# Adapted from OfficeBench (https://github.com/zlwang-cs/OfficeBench)
# Licensed under the Apache License, Version 2.0.
# Modified by Microsoft.

import json
import apps

from utils.llm import ChatGPT
from utils.prompts import PROMPT_DICT as DEFAULT_PROMPT_DICT
import logging
from utils.config import BlueprintConfig
from utils.memory import RawChatMemory


class BasePolicy:
    def __init__(self):
        pass

    def forward(self, *args, **kwargs):
        raise NotImplementedError
    
class HumanPolicy(BasePolicy):
    def __init__(self):
        super().__init__()
    
    def forward(self, query, observation, available_actions):
        action = input('> ')
        return action

class LLMPolicy(BasePolicy):
    def __init__(self, model_name, env, config, llm_cache=None, debug_mode=False, exp_config: BlueprintConfig=None):
        super().__init__()

        # load prompts
        self.PROMPT_DICT = DEFAULT_PROMPT_DICT
        assert isinstance(exp_config, BlueprintConfig), f"exp_config should be a BlueprintConfig object, but got {type(exp_config)}"
        if exp_config.prompt_file is not None:
            logging.info(f"LLM Policy: Loading prompt file: {exp_config.prompt_file}")
            prompt_file = exp_config.prompt_file
            with open(prompt_file, 'r') as f:
                self.PROMPT_DICT = json.load(f)
        else:
            logging.info(f"LLM Policy: Using default prompt file")
            logging.info(exp_config)

        self.system_message = self.construct_system_message(config, env.available_apps)
        self.llm = ChatGPT(model_name, service=service, system_message=self.system_message)

            
        self.llm_history = []

        self.action_window = []
        self.action_window_size = 5

        self.llm_cache = llm_cache

        self.logger = logging.getLogger(__name__)

        self.debug_mode = debug_mode
        self.exp_config = exp_config
        self.exp_config_dict = self.exp_config.to_dict()
        self.task_description = env.task
        self.memory_enabled = False # by default no memory
        self.chat_histories = env.chat_histories # None or memory json object
        self.task_dir = env.task_dir
        self.subtask_id = env.subtask_id
        
        # adding memory to agent
        if self.exp_config_dict.get("experiment", {}).get("memory", False):
            self.memory_enabled = True
            memory_mode = self.exp_config_dict.get("model", {}).get("memory", {}).get("mode", 'raw_chat')
            if memory_mode == 'raw_chat' or memory_mode == 'use_rag' or memory_mode == 'clean' or memory_mode == 'no':
                logging.info("LLM Policy: Using raw chat memory mode")
                self.memory = RawChatMemory()
                rag_mode = self.exp_config_dict.get("model", {}).get("memory", {}).get("rag_mode", '')
                top_k = self.exp_config_dict.get("model", {}).get("memory", {}).get("top_k", 5)
                self.memory.load_memory(env.task,self.chat_histories,self.task_dir,memory_mode,rag_mode, top_k,env.run_neo_tasks,self.subtask_id)
            if self.exp_config_dict.get("model", {}).get("memory", {}).get("override_task_description", False):
                logging.info("LLM Policy: Using override task description from memory")
                self.task_description = self.memory.get_override_task_description() + env.task
            else:
                logging.info("LLM Policy: Using task description from environment, by default")
        logging.debug(f"LLM Policy: System message: {self.system_message}")
        
    def dump_history(self, output_dir):
        with open(f'{output_dir}/llm_history.json', 'w') as f:
            json.dump(self.llm_history, f, indent=2)

    def construct_system_message(self, config, available_apps):
        app_introduction = ''
        for app in available_apps:
            app_introduction += f' - {apps.AVAILABLE_APPS[app].INTRO}\n'
        username = config.get('username', 'Bob')
        date = config.get('date', '2020-05-01')
        weekday = config.get('weekday', 'Friday')
        time = config.get('time', '10:00 AM')     
        system_message = self.PROMPT_DICT['system_message'].format_map(
            {
                'username': username,
                'date': date,
                'weekday': weekday,
                'time': time,
                'app_introduction': app_introduction,
            }
        ).strip()
        return system_message

    def proc_action(self, action):
        if '{' not in action or '}' not in action:
            self.logger.warning(f"LLM Policy: Invalid action format: {action}")
            return action
        left = action.find('{')
        right = action.rfind('}') + 1
        action = action[left:right]
        return action

    def forward(self, env):
        prompt = self.build_prompt(env)
        if self.llm_cache:
            if prompt in self.llm_cache:
                print('!!!')
                print('LLM Cache Hit!')
                print('!!!')
                response = self.llm_cache[prompt]
            else:
                response = self.llm.generate(prompt)
        else:
            response = self.llm.generate(prompt)

        self.llm_history.append((self.system_message, prompt, response))

        if self.debug_mode:
            print('\n\n' + '>'*20)
            print(f'System: {self.system_message}')
            print(f'Prompt: {prompt}')
            print(f'Response: {response}')
            print('<'*20 + '\n\n')

        action = self.proc_action(response)
        if action == '':
            action = response

        self.action_window.append(action)
        self.action_window = self.action_window[-self.action_window_size:]
        if len(self.action_window) >= self.action_window_size and all([action == self.action_window[0] for action in self.action_window]):
            self.logger.warning(f"LLM Policy: Action stuck in the action window: {action}")
            action = json.dumps({'app': 'system', 'action': 'got_stuck'})   

        return action
    
    def build_prompt(self, env):
        if env.current_app is None:
            if len(env.history) == 0:
                prompt = self.PROMPT_DICT['prompt_undecided_app'].format_map({
                    'task': self.task_description,
                    'available_apps': list(env.available_apps.keys()),
                    'memory': self.memory.get_memory_content() if self.memory_enabled else 'No memory available',
                })
            else:
                # construct history
                history = ''
                for i, (action, observation) in enumerate(env.history):
                    if observation:
                        observation = observation.replace('\n', '\\n')
                        history += f' - Step {i}: {action} -> [{observation}]\n'
                    else:
                        history += f' - Step {i}: {action}\n'
                prompt = self.PROMPT_DICT['prompt_undecided_app_w_history'].format_map({
                    'task': self.task_description,
                    'history': history,
                    'available_apps': list(env.available_apps.keys()),
                    'memory': self.memory.get_memory_content() if self.memory_enabled else 'No memory available',
                })
        else:
            # construct history
            history = ''
            for i, (action, observation) in enumerate(env.history):
                if observation:
                    observation = observation.replace('\n', '\\n')
                    history += f' - Step {i}: {action} -> [{observation}]\n'
                else:
                    history += f' - Step {i}: {action}\n'
            # construct detailed instruction
            detailed_instruction = ''
            for action in env.get_available_actions():
                action_module = apps.AVAILABLE_ACTIONS[env.current_app][action]
                detailed_instruction += f" - {action_module.DEMO}\n"
            avaiblable_apps = [app for app in env.available_apps.keys() if app != env.current_app]
            prompt = self.PROMPT_DICT['prompt_decided_app'].format_map({
                'task': self.task_description,
                'history': history,
                'current_app': env.current_app,
                'detailed_instruction': detailed_instruction,
                'available_apps': avaiblable_apps,
                'memory': self.memory.get_memory_content() if self.memory_enabled else 'No memory available',
            })
        logging.debug(f"LLM Policy: Prompt: {prompt}")
        return prompt


