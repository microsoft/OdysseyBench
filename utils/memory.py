import json
import os
from pathlib import Path
from utils.llm import SimpleLLM
import numpy as np
import pickle
from tqdm import tqdm
import torch
import time
from collections import defaultdict
import openai
repo_root_dir = Path(__file__).resolve().parent.parent
summarizer = SimpleLLM(model_name='gpt-4o')

openai.api_key = os.getenv("OPENAI_API_KEY")

 
class RawChatMemory:
    """
    A class to represent a raw chat memory.
    This class is used to load the raw chat messages.
    """
 
    def __init__(self):
        self.memory_content = ""
        self.override_task_description = "Complete the following tasks based on the memory that stores chat records:\n"


    def get_openai_embedding(self, texts):
        texts = [text.replace("\n", " ") for text in texts]
        response = openai.embeddings.create(input=texts, model="text-embedding-3-large")
        res = []
        for item in response.data:
            res.append(item.embedding)
        return np.array(res)




    def prepare_for_rag(self,task_dir,rag_mode, data,run_neo_tasks,subtask_id):

        if run_neo_tasks:
            flag = 'chat_histories_neo'
        else:
            flag = 'chat_histories'
        if rag_mode == 'dialogsession':
            # check if embeddings exist
            if not os.path.exists(f'{task_dir}/{flag}/{subtask_id}_session.pkl'):
                sessions = []
                session_nums = [int(k.split('_')[-1]) for k in data['conversation'].keys() if 'session' in k and 'date_time' not in k]
                for i in range(min(session_nums), max(session_nums) + 1):
                    dialogs = []
                    for dialog in data['conversation']['session_%s' % i]:
                        dialogs.append(dialog['speaker'] + ' said, \"' + dialog['text'] + '\"')
                    dialogs = '\n'.join(dialogs)
                    sessions.append(dialogs)

                embeddings = self.get_openai_embedding(sessions)
                print(f"Number of sessions: {len(sessions)}")
                print(f"Number of embeddings: {embeddings.shape[0]}")
                assert embeddings.shape[0] == len(sessions), "Lengths of embeddings and dialogs do not match"
                database = {'embeddings': embeddings,
                                'context': sessions}
                with open(f'{task_dir}/{flag}/{subtask_id}_session.pkl', 'wb') as f:
                    pickle.dump(database, f)
            else:
                database = pickle.load(open(f'{task_dir}/{flag}/{subtask_id}_session.pkl', 'rb'))

        elif rag_mode == 'dialogutterance':
            # check if embeddings exist
            if not os.path.exists(f'{task_dir}/{flag}/{subtask_id}_utterance.pkl'):
                dialogs = []
                session_nums = [int(k.split('_')[-1]) for k in data['conversation'].keys() if 'session' in k and 'date_time' not in k]
                for i in range(min(session_nums), max(session_nums) + 1):
                    for dialog in data['conversation']['session_%s' % i]:
                        dialogs.append(dialog['speaker'] + ' said, \"' + dialog['text'] + '\"')
                embeddings = self.get_openai_embedding(dialogs)
                assert embeddings.shape[0] == len(dialogs), "Lengths of embeddings and dialogs do not match"
                database = {'embeddings': embeddings,
                                'context': dialogs}
                with open(f'{task_dir}/{flag}/{subtask_id}_utterance.pkl', 'wb') as f:
                    pickle.dump(database, f)
            else:
                database = pickle.load(open(f'{task_dir}/{flag}/{subtask_id}_utterance.pkl', 'rb'))

        elif rag_mode == 'summarysession':
            # check if embeddings exist
            if not os.path.exists(f'{task_dir}/{flag}/{subtask_id}_summary_session.pkl'):
                sessions = []
                session_nums = [int(k.split('_')[-1]) for k in data['conversation'].keys() if 'session' in k and 'date_time' not in k]
                for i in range(min(session_nums), max(session_nums) + 1):
                    dialogs = []
                    for dialog in data['conversation']['session_%s' % i]:
                        dialogs.append(dialog['speaker'] + ' said, \"' + dialog['text'] + '\"')
                    dialogs = '\n'.join(dialogs)
                    prompt = f"Based on the conversation, please extract all the events. In particular, the extraction MUST retain ALL the specific details of office chores, file names (.docx, .xlsx, .pdf, etc), time (day, am/pm, hour, minute), and office software.\n\nConversation:\n{dialogs}\n\nExtracted events:\n"
                    summary = summarizer.generate_response(prompt)
                    sessions.append(summary)

                embeddings = self.get_openai_embedding(sessions)
                print(f"Number of sessions: {len(sessions)}")
                print(f"Number of embeddings: {embeddings.shape[0]}")
                assert embeddings.shape[0] == len(sessions), "Lengths of embeddings and dialogs do not match"
                database = {'embeddings': embeddings,
                                'context': sessions}
                with open(f'{task_dir}/{flag}/{subtask_id}_summary_session.pkl', 'wb') as f:
                    pickle.dump(database, f)
            else:
                database = pickle.load(open(f'{task_dir}/{flag}/{subtask_id}_summary_session.pkl', 'rb'))
    
        elif rag_mode == 'summarychunk':
            # check if embeddings exist
            if not os.path.exists(f'{task_dir}/{flag}/{subtask_id}_summary_chunk.pkl'):
                sessions = []
                session_nums = [int(k.split('_')[-1]) for k in data['conversation'].keys() if 'session' in k and 'date_time' not in k]
                for i in range(min(session_nums), max(session_nums) + 1):
                    dialogs = []
                    for dialog in data['conversation']['session_%s' % i]:
                        dialogs.append(dialog['speaker'] + ' said, \"' + dialog['text'] + '\"')
                    dialogs = '\n'.join(dialogs)
                    sessions.append(dialogs)
                sessions = '\n'.join(sessions)

                prompt = f"""Based on the conversation, please extract ALL the events. In particular, the extraction MUST retain ALL the specific details of office chores, file names (.docx, .xlsx, .pdf, etc), time (day, am/pm, hour, minute), and office software.
                
                Conversation:
                {sessions}
                
                Extracted events:
                - [Extracted event 1]
                - [Extracted event 2]
                ...
                """

                summary = summarizer.generate_response(prompt)
                summary = summary.split('\n\n')
                chunks = []
                for line in summary:
                    if line.startswith('### Segment '):
                        line = line.strip('### Segment ')[2:].strip()
                    if len(line.split(' ')) > 10:
                        chunks.append(line)
                

                embeddings = self.get_openai_embedding(chunks)
                print(f"Number of chunks: {len(chunks)}")
                print(f"Number of embeddings: {embeddings.shape[0]}")

                assert embeddings.shape[0] == len(chunks), "Lengths of embeddings and dialogs do not match"
                
                database = {'embeddings': embeddings,
                                'context': chunks}
                with open(f'{task_dir}/{flag}/{subtask_id}_summary_chunk.pkl', 'wb') as f:
                    pickle.dump(database, f)
            else:
                database = pickle.load(open(f'{task_dir}/{flag}/{subtask_id}_summary_chunk.pkl', 'rb'))



        return database

    def get_rag_context(self,context_database, query_vector,top_k):

        output = np.dot(query_vector, context_database['embeddings'].T)
        sorted_outputs = np.argsort(output)[::-1]
        sorted_context = [context_database['context'][idx] for idx in sorted_outputs[:top_k]]
    
        query_context = '\n'.join([context for context in sorted_context])


        return query_context

    def load_memory(self,query, memory_object,task_dir,memory_mode,rag_mode,top_k,run_neo_tasks,subtask_id):

        if memory_mode == 'use_rag':
            context_database = self.prepare_for_rag(task_dir,rag_mode,memory_object[0],run_neo_tasks,subtask_id)
            question_embeddings = self.get_openai_embedding(query)
            query_conv = self.get_rag_context(context_database, question_embeddings[0],top_k) # rag mode is set to batch size 1
            self.memory_content = query_conv
        elif memory_mode == 'raw_chat':
            data = memory_object[0]
            sessions = []
            session_nums = [int(k.split('_')[-1]) for k in data['conversation'].keys() if 'session' in k and 'date_time' not in k]
            for i in range(min(session_nums), max(session_nums) + 1):
                dialogs = []
                for dialog in data['conversation']['session_%s' % i]:
                    dialogs.append(dialog['speaker'] + ' said, \"' + dialog['text'] + '\"')
                dialogs = '\n'.join(dialogs)
                sessions.append(dialogs)
            combined_chat = '\n\n'.join(sessions)
            self.memory_content = combined_chat 

            
        elif memory_mode == 'clean':
            combined_chat = json.dumps(memory_object, indent=2)
            self.memory_content = combined_chat 

        elif memory_mode == 'no':
            # no memory, do nothing
            self.memory_content = ""

    def get_memory_content(self):
        return self.memory_content
   
    def get_override_task_description(self):
        return self.override_task_description