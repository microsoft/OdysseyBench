# Updated chat cleanup: save chat logs as before, do not change encoding or replace em dash
import shutil
import os
import json
import glob


missing_chat_history = []
task_dirs = './tasks'
for task in os.listdir(task_dirs):
    output_dir = os.path.join(task_dirs, task, 'chat_histories_neo')
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    subtasks_gen_dir = os.path.join(task_dirs, task, 'subtasks_neo_not_clean')
    if not os.path.isdir(subtasks_gen_dir):
        continue
    for subtask in os.listdir(subtasks_gen_dir):
        subtask_dir = os.path.join(subtasks_gen_dir, subtask)
        chat_files = glob.glob(os.path.join(subtask_dir, 'chat_history_day_*.json'))
        if not chat_files or len(chat_files) < 5:
            missing_chat_history.append((task, subtask))
            # remove the subtask directory if it has no chat files or not enough chat files
            print ('removing subtask', f'{task}: {subtask_dir}', 'due to insufficient chat files:', len(chat_files))
            shutil.rmtree(subtask_dir, ignore_errors=True)
            continue
        
        session_data = [{"conversation": {}}]

        for chat_file in chat_files:
            cleaned_msgs = []
            with open(chat_file, 'r') as f:
                chat_data = json.load(f)

            for msg in chat_data:
                role_play = msg.get('role_play') or msg.get('role') or msg.get('from') or msg.get('user') or msg.get('source') or msg.get('speaker') or msg.get('sender')
                text = msg.get('text') or msg.get('content')
                ts = msg.get('ts') or msg.get('timestamp') or msg.get('datetime')
                cleaned_msg = {
                    'speaker': role_play if role_play is not None else '',
                    'text': text if text is not None else '',
                    'ts': ts if ts is not None else ''
                }

                session_date_time = ts.split(' ')[0]  # Extract date part only
                day = int(chat_file.split('/')[-1].split('_')[-1].replace('.json', '')) + 1
                cleaned_msgs.append(cleaned_msg)
                
            session_key = f"session_{day}"
            session_data[0]['conversation'][f"{session_key}_date_time"] = session_date_time
            session_data[0]['conversation'][session_key] = cleaned_msgs

        with open(f'{output_dir}/{subtask}_day_session.json', 'w') as f:
            json.dump(session_data, f, indent=4)

print('Chat logs cleaned: unified keys, saved with default encoding and no character replacement.')
