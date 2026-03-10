# Adapted from OfficeBench (https://github.com/zlwang-cs/OfficeBench)
# Licensed under the Apache License, Version 2.0.
# Modified by Microsoft.

import json
import os
import fire
import shutil
from datetime import datetime
import pytz
from termcolor import cprint

from utils.helper import build_docker
from utils.env import OfficeAgentEnv
from utils.policies import LLMPolicy
from ruamel.yaml import YAML, CommentedMap
yaml = YAML()
from utils.config import load_blueprint_config, BlueprintConfig


from intercode.envs.ic_env import ACTION_EXEC

def main(docker_name='officebench',
         container_name='officebench-debug',
         dockerfile_path='./docker/Dockerfile',
         model_name='dev-gpt-4o-2024-05-13',
         task_dir='tasks/1-1',
         config_file='tasks/1-1/subtasks/0.json',
         task=None,
         trial=None,
         tag=None,
         max_iter=20,
         mode='default',
         exp_config: BlueprintConfig | str = None,
         debug_mode=True,
         run_neo_tasks=False,
         original_config_file=None):
    build_docker(docker_name, dockerfile_path)
    
    # load experiment configs
    if exp_config is None:
        exp_config = BlueprintConfig()
    elif isinstance(exp_config, str):
        exp_config = load_blueprint_config(exp_config)
    elif isinstance(exp_config, CommentedMap):
        exp_config = BlueprintConfig.from_dict(exp_config)
    else:
        raise ValueError(f"Invalid exp_config type: {type(exp_config)}")

    config = json.load(open(config_file))

    if exp_config.to_dict().get("experiment", {}).get("memory", False):
        task = config.get('query_sentence', task)
    else:
        task = config.get('task', task)
        if task is None:
            task = config.get('task_description', None)
    subtask_id = config_file.split('/')[-1].split('.')[0]
    if 'task_specs' in config_file:
        subtask_id = config_file.split('/')[-2]
    

    attrs = ['bold']
    def black_on_white(text):
        cprint(text, 'black', 'on_white', attrs=attrs)
    black_on_white('-------------------META DATA INFORMATION-------------------')
    cprint(f'TASK DIRECTORY {task_dir}', attrs=attrs)
    cprint(f'TASK: {task}', attrs=attrs)
    cprint(f'Subtask ID: {subtask_id}', attrs=attrs)
    cprint(f'Config File: {config_file}', attrs=attrs)
    black_on_white('-------------------META DATA INFORMATION-------------------')
    
    if tag is None:
        timezone = pytz.timezone('America/Los_Angeles')
        tag = datetime.now(timezone).strftime('%Y%m%d%H%M%S')
    output_dir = f'{task_dir}/outputs/{subtask_id}/{model_name.replace("/", "_")}_{tag}'
    if trial is not None:
        output_dir += f'_{trial}'
    
    assert mode in ['force_new', 'use_llm_cache', 'default']
    if mode == 'force_new':
        force_new = True
        use_llm_cache = False
    elif mode == 'use_llm_cache':
        force_new = False
        use_llm_cache = True
    else:
        force_new = False
        use_llm_cache = False

    if os.path.exists(output_dir) and use_llm_cache and not force_new:
        assert os.path.exists(f'{output_dir}/llm_history.json'), f"LLM history not found: {output_dir}/llm_history.json"
        llm_cache = {}
        llm_history = json.load(open(f'{output_dir}/llm_history.json'))
        for item in llm_history:
            llm_cache[item[1]] = item[2]
    else:
        llm_cache = None

    if os.path.exists(output_dir) and not force_new and not use_llm_cache:
        print(f"Output directory already exists: {output_dir}")
        return
    
    if os.path.exists(output_dir) and force_new:
        print(f"Force new mode: removing existing output directory: {output_dir}")
        shutil.rmtree(output_dir)
        
    print ('containter name', container_name)
    
    # --------------------------------------------------------------
    # add memory to the env
    # --------------------------------------------------------------
    if exp_config.to_dict().get("experiment", {}).get("memory", False):
        memory_mode = exp_config.to_dict().get("model", {}).get("memory", {}).get("mode", 'raw_chat')

        if memory_mode == 'use_rag' or memory_mode == 'raw_chat':
            if run_neo_tasks:
                flag = 'chat_histories_neo'
            else:
                flag = 'chat_histories_plus'
            chat_histories = json.load(open(f'{task_dir}/{flag}/{subtask_id}_day_session.json'))
        elif memory_mode == 'clean':
            subtask_id = config_file.split('/')[-2]
            generated_data_path = f'{task_dir}/subtasks_neo/{subtask_id}'
            print(f"Checking for ground truth memory in {generated_data_path}")
            if os.path.exists(generated_data_path):
                chat_histories = []
                task_spec_filename = f'{task_dir}/subtasks_neo/{subtask_id}/task_specs.json'
                task_spec = json.load(open(task_spec_filename))
                chat_histories = task_spec.get('ground_truth_memory', [])
                print(f"Loaded ground truth memory from task spec.")
    else:
        chat_histories = None
    

    env = OfficeAgentEnv(image_name=docker_name, 
                         container_name=container_name,
                         exp_config=exp_config,
                         task=task,
                         chat_histories=chat_histories,
                         run_neo_tasks=run_neo_tasks,
                         task_dir=task_dir,
                         subtask_id=subtask_id,
                         verbose=True)
    env.reset()
    env.prepare_docker_env(
        testbed_dir=f'{task_dir}/testbed/',
        app_dir=f'apps/',
    )
    env.cache_docker_status(local_cache_dir=f'{task_dir}/cache/{subtask_id}/')


    policy = LLMPolicy(
        model_name=model_name,
        env=env,
        config=config,
        llm_cache=llm_cache,
        debug_mode=debug_mode,
        exp_config=exp_config,
    )
    try:
        obs = env.observation
        done = False
        n_iter = 0
        while not done:
            n_iter += 1
            action = policy.forward(env)
            obs, reward, done, info = env.step(action)
            if n_iter >= max_iter:
                print(f"Max iterations reached: {max_iter}")
                break
    except KeyboardInterrupt:
        print("Exiting InterCode environment...")
    
    os.makedirs(output_dir, exist_ok=True)
    env.cache_docker_status(local_cache_dir=output_dir)
    env.dump_history(output_dir)
    policy.dump_history(output_dir)
    with open(f'{output_dir}/settings.json', 'w') as f:
        json.dump(config | {'model_name': model_name}, f, indent=2)
    
    env.close()

if __name__ == '__main__':
    fire.Fire(main)
