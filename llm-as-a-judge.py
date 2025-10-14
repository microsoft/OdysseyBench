import os
import json
from typing import Dict, List, Tuple
import time
import openai

openai.api_key = os.getenv("OPENAI_API_KEY")

class ChatLogEvaluator:
    def __init__(self):
        self.client = openai
        
    def evaluate_information_leakage(self, task_description: str, query: str) -> Dict:
        prompt = f"""
        You are an evaluation agent. Your task is to check if a query only contains general information.
        
        Original Task Description: {task_description}
        Query: {query}
        
        Analyze whether the query contains specific information (dates, times, locations, etc.) that should only be referenced generically.
        
        Return a JSON object with:
        - "has_leakage": true/false
        - "leaked_information": list of specific information that was leaked (empty if no leakage)
        - "explanation": brief explanation of your decision
        """
        max_retries = 20
        response = None
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model="gpt-4.1",
                    messages=[
                            {"role": "user", "content": prompt}],
                    response_format={"type": "json_object"},
                    temperature=0.3,
                )
                break
            except Exception as e:
                if 'response was filtered' in str(e):
                    print ('Exception during evaluation:', e)
                    break
                time.sleep(5)
        if not response:
            print("No response received from the model.")
            return {
                "has_leakage": False,
                "leaked_information": ['NA'],
                "explanation": f'No Response, exception from LLM judge'
            }
        
        return json.loads(response.choices[0].message.content)


    def evaluate_completeness(self, task_description: str, query: str, chat_logs: str) -> Dict:
        prompt = f"""
        You are an evaluation agent. Check if the COMBINATION of query and chat logs fully captures information of the task description. NO explicit confirmation of task is needed.
        
        Original Task Description: {task_description}
        Query: {query}
        Chat Logs: {chat_logs}

        Evaluate if information in the original task can be found in the COMBINATION of the query and chat logs not just the query.

        Return a JSON object with:
        - "is_complete": true/false
        - "missing_information": list of information missing from query+chat logs
        - "explanation": brief explanation of your decision
        """

        max_retries = 20
        response = None
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model="gpt-4.1",
                    messages=[
                            {"role": "user", "content": prompt}],
                    response_format={"type": "json_object"},
                    temperature=0.3,
                )
                break
            except Exception as e:
                if 'response was filtered' in str(e):
                    print ('Exception during evaluation:', e)
                    break
                time.sleep(5)
        if not response:
            print("No response received from the model.")
            return {
                "is_complete": False,
                "missing_information": ['NA'],
                "explanation": f'No Response, exception from LLM judge'
            }
        return json.loads(response.choices[0].message.content)
    
    
    def evaluate_all(self, task_description: str, query: str, chat_logs: str) -> Dict:
        """Perform all evaluations and return comprehensive results."""
        return {
            "information_leakage": self.evaluate_information_leakage(task_description, query),
            "completeness": self.evaluate_completeness(task_description, query, chat_logs),
        }


class ConsensusEvaluator:
    def __init__(self, num_evaluations: int = 3):
        self.evaluator = ChatLogEvaluator()
        self.num_evaluations = num_evaluations
    
    def evaluate_with_consensus(self, task_description: str, query: str, chat_logs: str) -> Dict:
        """Perform multiple evaluations and aggregate results."""
        all_results = []
        
        for i in range(self.num_evaluations):
            result = self.evaluator.evaluate_all(task_description, query, chat_logs)
            all_results.append(result)
        
        # Aggregate results by majority vote
        consensus = {
            "information_leakage": {
                "has_leakage": sum(r['information_leakage']['has_leakage'] for r in all_results) > self.num_evaluations / 2,
                "confidence": sum(r['information_leakage']['has_leakage'] for r in all_results) / self.num_evaluations
            },
            "completeness": {
                "is_complete": sum(r['completeness']['is_complete'] for r in all_results) > self.num_evaluations / 2,
                "confidence": sum(r['completeness']['is_complete'] for r in all_results) / self.num_evaluations
            },
        }
        
        return consensus


if __name__ == "__main__":
    # Configurations:
    eval_config = {
        'multi_agent': True, # By default, using multi agent evaluation
        'num_evaluators': 3,  # Number of evaluations per task 1, 3, 5, if single agent, will be overridden to 1
    }
    num_evaluators = eval_config['num_evaluators']
    
    if not eval_config['multi_agent']:
        num_evaluators = 1  # For single agent evaluation, set to 1
        

    if eval_config['multi_agent']:
        print("Using multi-agent evaluation with consensus.")
        evaluator = ConsensusEvaluator(num_evaluations=num_evaluators)
    else:
        print("Using single agent evaluation.")
        # Use ChatLogEvaluator for single agent evaluation
        evaluator = ChatLogEvaluator()

    # Initialize counters for the whole testset
    total_tasks = 0
    leakage_count = 0
    complete_count = 0
    qualified_count = 0

    # Collect detailed results for each task
    detailed_results = []

    for task in os.listdir('tasks'):
        if not os.path.isdir(f'tasks/{task}/subtasks_neo'):
            continue
        for subtask in os.listdir(f'tasks/{task}/subtasks_neo'):
            with open(f'tasks/{task}/subtasks_neo/{subtask}', 'r') as f:
                task_data = json.load(f)
                task_description = task_data.get('task', '')
                query = task_data.get('query_sentence', '')
            subtask_id = subtask.split('.')[0]  # Remove file extension
            
            with open(f'tasks/{task}/chat_histories_neo/{subtask_id}_day_session.json', 'r') as f:
                chat_logs = json.load(f)
            
            chats = []
            for data in chat_logs:
                session_nums = [int(k.split('_')[-1]) for k in data['conversation'].keys() if 'session' in k and 'date_time' not in k]
                for i in range(min(session_nums), max(session_nums) + 1):
                    dialogs = []
                    for dialog in data['conversation']['session_%s' % i]:
                        chats.append(dialog['text'] )
            chats = "\n".join(chats)
            
            # Evaluate current task
            if eval_config['multi_agent']:
                results = evaluator.evaluate_with_consensus(task_description, query, chats)
            else:
                results = evaluator.evaluate_all(task_description, query, chats) 
            
            # Store detailed result
            detailed_results.append({
                "task_id": task,
                "subtask_id": subtask,
                "task_description": task_description,
                "query": query,
                "evaluation_results": results
            })
            total_tasks += 1
            if results['information_leakage']['has_leakage']:
                leakage_count += 1
            if results['completeness']['is_complete']:
                complete_count += 1
            if not results['information_leakage']['has_leakage'] and results['completeness']['is_complete']:
                qualified_count += 1
            print(f"Evaluated task {task}, subtask {subtask}: Leakage: {results['information_leakage']['has_leakage']}, Completeness: {results['completeness']['is_complete']}")

    # Calculate and print scores
    leakage_score = 1 - leakage_count / total_tasks if total_tasks > 0 else 0
    completeness_score = complete_count / total_tasks if total_tasks > 0 else 0
    qualified_score = qualified_count / total_tasks if total_tasks > 0 else 0

    # Create comprehensive results dictionary
    comprehensive_results = {
        "overall_performance": {
            "total_tasks": total_tasks,
            "query_not_leakage_score": leakage_score,
            "completeness_score": completeness_score,
            "qualified_score": qualified_score,
        },
        "detailed_results": detailed_results
    }

# Save results to JSON file
with open(f'evaluation_results_{task_set}_{num_evaluators}agents.json', 'w') as f:
    json.dump(comprehensive_results, f, indent=2)

print(f"\nResults saved to evaluation_results_{task_set}_{num_evaluators}agents.json")

