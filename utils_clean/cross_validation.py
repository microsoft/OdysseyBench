
import os
import pandas as pd
import json
import shutil
# first run the evaluation script:
# ./evaluate_all.sh before running this notebook

# Explicitly define model names and experiment tags (from evaluate_all.sh)
# Models


MODEL_O3 = "o3"

# Experiment tags (all should be 'magentic')
TAG_INFERENCE_NEO_DESCRIPTION = "test-neo-task_description"

# Ground truth memory tag
TAG_INFERENCE_NEO_GROUND= "test-neo-ground-truth-memory"

# List of (tag, model) pairs for comparison
experiment_pairs = [
    # (TAG_INFERENCE_NEO_DESCRIPTION, MODEL_O3), # typo, use the other tag above
    (TAG_INFERENCE_NEO_DESCRIPTION, MODEL_O3),
    
    (TAG_INFERENCE_NEO_GROUND, MODEL_O3),
]

# Load results for each experiment pair
results_dir = "./results"
exp_results = {}
dfs = []
MODEL = 'model'
TAG = 'tag'

for tag, model in experiment_pairs:
    model_fname = model.replace("/", "-")
    result_file = f"{model_fname}_{tag}_result.jsonl"
    result_path = os.path.join(results_dir, result_file)
    if not os.path.exists(result_path):
        print(f"Result file not found: {result_path}")
        continue
    with open(result_path, "r") as f:
        records = [json.loads(line) for line in f if line.strip()]
    df = pd.DataFrame(records)
    df[MODEL] = model
    df[TAG] = tag
    exp_results[(tag, model)] = df
    dfs.append(df)
# Combine all dataframes into a single dataframe
dfs = pd.concat(dfs, ignore_index=True)



LEVEL = 'level'
SUCCESS_RATE = 'success_rate'
TASK_SUBTASK_PAIR = 'task_substask_pair'
dfs[LEVEL] = dfs.apply(lambda x: x['task_id'].split('-')[0], axis=1)
dfs = dfs[dfs['result_available']]
dfs[SUCCESS_RATE] = dfs.apply(lambda x: int(x['is_pass']), axis=1)
dfs[TASK_SUBTASK_PAIR] = dfs.apply(lambda x: f"{x['task_id']}-{x['subtask_id']}", axis=1)


# find the ones where the ground truth gpt4o pass

ground_truth_correct_memo = dfs[dfs.apply(lambda x: x[TAG] == TAG_INFERENCE_NEO_GROUND and \
                                     x[MODEL] == MODEL_O3 and \
                                     x[SUCCESS_RATE]==1, axis=1)]
ground_truth_correct_task_description = dfs[dfs.apply(lambda x: x[TAG] == TAG_INFERENCE_NEO_DESCRIPTION and \
                                     x[MODEL] == MODEL_O3 and \
                                     x[SUCCESS_RATE]==1, axis=1)]
ground_truth_correct_memo = set(ground_truth_correct_memo[TASK_SUBTASK_PAIR].unique())
ground_truth_correct_task_description = set(ground_truth_correct_task_description[TASK_SUBTASK_PAIR].unique())


# THE GROUND TRUTH CORRECT CASES
ground_truth_correct_cases = ground_truth_correct_memo.intersection(ground_truth_correct_task_description)
# store the selected data 
selected_data = list(sorted(list(ground_truth_correct_cases)))
# then convert back to task, subtask pairs
selected_data_pairs = []
for item in selected_data:
    part1, part2, part3 = item.split('-')
    selected_data_pairs.append((f'{part1}-{part2}', part3))
json.dump(selected_data_pairs, open('neo_selected_data_pairs.json', 'w'), indent=2)
print ('selected data numbers', len(selected_data_pairs))

task_dirs = './tasks'
for task in os.listdir(task_dirs):
    subtasks_gen_dir = os.path.join(task_dirs, task, 'subtasks_neo')
    if not os.path.isdir(subtasks_gen_dir):
        continue
    for subtask in os.listdir(subtasks_gen_dir):
        if (task, subtask) not in selected_data_pairs:
            # remove the subtask from the original directory
            subtask_dir = os.path.join(subtasks_gen_dir, subtask)
            shutil.rmtree(subtask_dir, ignore_errors=True)


