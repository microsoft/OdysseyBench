"""
Task Evaluator module for Blueprint task evaluation.

This module provides functionality to evaluate tasks and collect results.
"""

import json
import os
import logging
import re
import sys
from collections import Counter
from typing import Dict, List, Tuple, Any, Optional


# append the parent directory of this file to the system path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.evaluate import (
    evaluate_contain, 
    evaluate_not_contain,
    evaluate_file_exist, 
    evaluate_file_not_exist, 
    evaluate_diff_contain_text, 
    evaluate_excel_cell_value, 
    evaluate_excel_cell_comparator,
    evaluate_exact_match,
    evaluate_calendar_no_overlap
)


# Import our local modules directly
from . import report_generator


class TaskEvaluator:
    """Evaluates tasks and collects results."""
    
    def __init__(self, model_name: str, tag_name: str, output_subdir: str, debug: bool):
        """
        Initialize the task evaluator.
        
        Args:
            model_name: Name of the model to evaluate
            tag_name: Tag for the evaluation
            output_subdir: Subdirectory for outputs
            debug: Enable debug logging
        """
        self.model_name = model_name
        self.tag_name = tag_name
        self.output_subdir = output_subdir
        self.debug = debug
        self.results_dict = {"1": [], "2": [], "3": []}
        self.html_results = {"1": [], "2": [], "3": []}
        self.tool_stats = Counter()
        self.error_stats = Counter()
        self.unfound_result_cases = []
    
    def evaluate_task(self, task_id: str, subtask_id: str) -> Tuple[bool, bool]:
        """
        Evaluate a single task and return results.
        
        Args:
            task_id: Task identifier
            subtask_id: Subtask identifier
            
        Returns:
            Tuple of (is_pass, result_available)
        """
        num_app_tag = task_id[0]
        
        # Check if results exist
        result_testbed_dir = f"./tasks/{task_id}/{self.output_subdir}/{subtask_id}/{self.model_name.replace('/', '_')}_{self.tag_name}/testbed"
        result_available = True
        
        # Evaluate the task if results are available
        if os.path.exists(result_testbed_dir):
            logging.debug(f"Found {result_testbed_dir}")
            try:
                is_pass = self.evaluate_output(task_id, subtask_id, result_testbed_dir)
            except Exception as e:
                is_pass = False
                logging.error(f"!!! Error: {task_id}.{subtask_id}: {e}", exc_info=self.debug)
        else:
            logging.debug(f"Not Found {result_testbed_dir}")
            result_available = False
            self.unfound_result_cases.append((task_id, subtask_id))
            is_pass = False
            
        # Store the results
        logging.debug(f"task_id: {task_id}, subtask_id: {subtask_id}, is_pass: {is_pass}, result_available: {result_available}")
        self.results_dict[num_app_tag].append(((1 if is_pass else 0),(1 if result_available else 0)))
        self.html_results[num_app_tag].append(report_generator.ReportGenerator.make_html_div(
            task_id, 
            subtask_id, 
            is_pass, 
            result_available,
            model_name=self.model_name,
            tag_name=self.tag_name
        ))
        
        # Analyze tool usage
        self._analyze_tool_usage(task_id, subtask_id, is_pass)
        
        return is_pass, result_available
    
    def evaluate_output(self, task_id: str, subtask_id: str, output_dir: str) -> bool:
        """
        Evaluate the output of a task according to its evaluation config.
        
        Args:
            task_id: Task identifier
            subtask_id: Subtask identifier
            output_dir: Directory containing the output to evaluate
            
        Returns:
            Whether the evaluation passed
        """
        logging.debug(f"Evaluating {task_id} {subtask_id} {output_dir}...")
        config_path = f"{output_dir}/../settings.json"
        error_log_filename = f"results/{self.model_name.replace('/', '_')}_{self.tag_name}_error_log.jsonl"
        # print ('evaluating against', config_path)
        
        try:
            with open(config_path, 'r') as f:
                config = json.load(f)
            
            if 'evaluation_criteria' in config:
                config['evaluation'] = config['evaluation_criteria']
            eval_config = config['evaluation']
            for eval_item in eval_config:
                function = eval_item['function']
                args = eval_item['args']
                if not eval(f"{function}(output_dir, args)"):
                    logging.debug(f"Failed: {function} {args}")
                    with open(error_log_filename, 'a') as error_log:
                        # log the json into the jsonl file
                        error_log.write(json.dumps({
                            'task_id': task_id,
                            'subtask_id': subtask_id,
                            'function': function,
                            'args': args
                        }) + '\n')
                    return False
            return True
        except Exception as e:
            logging.error(f"Error evaluating {task_id}.{subtask_id}: {e}", exc_info=self.debug)
            return False
    
    def _analyze_tool_usage(self, task_id: str, subtask_id: str, is_pass: bool) -> None:
        """
        Analyze tool usage from the task's history file.
        
        Args:
            task_id: Task identifier
            subtask_id: Subtask identifier
            is_pass: Whether the task passed evaluation
        """
        output_dir = f"tasks/{task_id}/outputs/{subtask_id}/{self.model_name.replace('/', '_')}_{self.tag_name}"
        result_file = f"{output_dir}/llm_history.json"
        
        if not os.path.exists(result_file):
            return
        
        # Load the LLM interaction history
        try:
            with open(result_file, "r") as f:
                latest_report = json.load(f)
                assert isinstance(latest_report, list), "Expected a list of results"
            
            latest_report = '\n'.join(latest_report[-1])  # Get the latest report
            
            # Extract app switches and tool usage patterns
            app_switches = re.findall(r"\[Successfully switched to app: (.*?). Available.*?\]", latest_report)
            
            # Record app usage statistics
            #with open("app_switches.txt", "a") as f, open("app_bag_of_words.txt", "a") as f_bow:
            #    f_bow.write(",".join(app_switches)+f"\t{int(is_pass)}\n")
            for app in app_switches:
                app = app.split(' ')[0]
            #     f.write(f"{app}\t{int(is_pass)}\n")
                if app not in self.tool_stats:
                    self.tool_stats[app] = 0
                self.tool_stats[app] += 1
        
            # Extract error patterns
            app_errors = re.findall(r"\[\s?Error: (.*?)\]", latest_report) + re.findall(r"\[\s?Malformed action (.*?)\]", latest_report)
            for error in app_errors:
                if error not in self.error_stats:
                    self.error_stats[error] = 0
                self.error_stats[error] += 1
                
        except Exception as e:
            logging.error(f"Error analyzing tool usage for {task_id}.{subtask_id}: {e}")
    
    def generate_stats(self) -> Dict[str, Any]:
        """
        Generate statistics from the evaluation results.
        
        Returns:
            Dictionary containing evaluation statistics
        """
        stats = {
            'model_name': self.model_name,
            'tag_name': self.tag_name,
            'app_tags': {},
            'tool_stats': self.tool_stats,
            'error_stats': self.error_stats,
            'unfound_result_cases': self.unfound_result_cases
        }
        
        # Calculate success metrics for each app tag
        for num_app_tag in self.results_dict:
            results = self.results_dict[num_app_tag]
            success = sum([r[0] for r in results])
            total_available = sum([r[1] for r in results])
            stats['app_tags'][num_app_tag] = {
                'success': success,
                'total_available': total_available,
                'total': len(results)
            }
        
        # Calculate overall success metrics
        overall_results = self.results_dict['1'] + self.results_dict['2'] + self.results_dict['3']
        success = sum([r[0] for r in overall_results])
        total_available = sum([r[1] for r in overall_results])
        stats['overall'] = {
            'success': success,
            'total_available': total_available,
            'total': len(overall_results)
        }
        
        return stats