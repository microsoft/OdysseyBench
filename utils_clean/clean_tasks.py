from collections import OrderedDict
import shutil
import os
import json
import glob

# Key order for saving
key_order = [
    'task', 'evaluation', 'query_sentence', 'ground_truth_memory',
    'username', 'date', 'weekday', 'time'
]
fields_to_copy = ['username', 'date', 'weekday', 'time']

def reorder_keys(d, key_order):
    od = OrderedDict()
    for k in key_order:
        if k in d:
            od[k] = d[k]
    # Add any remaining keys at the end
    for k in d:
        if k not in od:
            od[k] = d[k]
    return od

task_dirs = './tasks'
for task in os.listdir(task_dirs):
    orig_dir = os.path.join(task_dirs, task, 'subtasks_plus')
    orig_jsons = [f for f in os.listdir(orig_dir) if f.endswith('.json')]
    if not orig_jsons:
        continue
    orig_json_path = os.path.join(orig_dir, orig_jsons[0])
    with open(orig_json_path, 'r') as f:
        orig_data = json.load(f)
    field_values = {k: orig_data[k] for k in fields_to_copy if k in orig_data}

    subtasks_neo_dir = os.path.join(task_dirs, task, 'subtasks_neo')
    if not os.path.isdir(subtasks_neo_dir):
        continue
    if not os.path.exists(os.path.join(task_dirs, task, 'subtasks_neo_not_clean')):
        os.makedirs(os.path.join(task_dirs, task, 'subtasks_neo_not_clean'))
    for subtask in os.listdir(subtasks_neo_dir):
        shutil.move(f'{subtasks_neo_dir}/{subtask}', os.path.join(task_dirs, task, 'subtasks_neo_not_clean', subtask))
    
    subtasks_neo_dir = os.path.join(task_dirs, task, 'subtasks_neo_not_clean')
    for subtask in os.listdir(subtasks_neo_dir):
        subtask_dir = os.path.join(subtasks_neo_dir, subtask)
        task_specs_path = os.path.join(subtask_dir, 'task_specs.json')
        output_dir = os.path.join(task_dirs, task, 'subtasks_neo', f'{subtask}.json')
        if not os.path.exists(task_specs_path):
            continue
        with open(task_specs_path, 'r') as f:
            data = json.load(f)
        # Add missing fields
        for k, v in field_values.items():
            if k not in data:
                data[k] = v
        # Rename task_description to task
        if 'task_description' in data:
            data['task'] = data.pop('task_description')
        # Rename evaluation_criteria to evaluation
        if 'evaluation_criteria' in data:
            data['evaluation'] = data.pop('evaluation_criteria')
        # Reorder keys
        data = reorder_keys(data, key_order)
        # Save back with indent and ensure_ascii=False for utf-8
        with open(output_dir, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=4, ensure_ascii=False)

print('Cleanup complete: fields added, keys renamed, and key order enforced in generated task specs.')
