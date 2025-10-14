"""
Flask web application for Blueprint task evaluation results.

This module provides a web interface to view evaluation results and run new evaluations.
"""

from flask import Flask, render_template_string, render_template, request
import time
import os
import json
import markdown as md
import re
import glob
import sys
import evaluation
import report_generator
from experiment_discovery import ExperimentDiscovery

app = Flask(__name__)

# Default values for model and tag
DEFAULT_MODEL_NAME = "gpt-4o"
DEFAULT_TAG_NAME = "test"


@app.route("/")
def index():
    # disc = ExperimentDiscovery("outputs")
    # experiments = disc.discover()

    """Render the main index page with a list of all experiments."""
    experiment_list = []
    result_files = glob.glob("results/*_overall.json")
    for result_file in result_files:
        try:
            with open(result_file, "r") as f:
                result = json.load(f)
                experiment_list.append(result)
        except Exception as e:
            app.logger.error(f"Error loading result file {result_file}: {e}")
    
    # Sort experiments by model name and tag
    experiment_list.sort(key=lambda x: (x.get('model_name', ''), x.get('tag_name', '')))
    
    return render_template("index.html", 
                         experiment_list=experiment_list, 
                         default_model_name=DEFAULT_MODEL_NAME,
                         default_tag_name=DEFAULT_TAG_NAME)


@app.route("/exp")
def exp():
    """Run an evaluation with the specified model and tag."""
    # Get model_name and tag_name from query parameters, or use defaults
    model_name = request.args.get('model', DEFAULT_MODEL_NAME)
    tag = request.args.get('tag', DEFAULT_TAG_NAME)
    
    # Clean the model and tag names for file paths
    model_name_clean = model_name.replace("/", "_")
    tag_clean = tag.replace(":", "_").replace("/", "_")
    
    try:
        # Run the evaluation
        latest_report = evaluation.main(
            model_name=model_name_clean, 
            tag_name=tag_clean, 
            html=True, 
            web=True
        )
        return render_template_string(latest_report)
    except Exception as e:
        error_message = f"Error running evaluation: {str(e)}"
        app.logger.error(error_message)
        return render_template_string(f"""
        <html>
        <head><title>Evaluation Error</title></head>
        <body>
            <h1>Error Running Evaluation</h1>
            <pre>{error_message}</pre>
            <p><a href="/">Back to index</a></p>
        </body>
        </html>
        """)


@app.route("/task/<task_id>.<subtask_id>")
def task_detail(task_id, subtask_id):
    """Show details for a specific task and subtask."""
    # Get model_name and tag_name from query parameters, or use defaults
    model_name = request.args.get('model', DEFAULT_MODEL_NAME)
    tag = request.args.get('tag', DEFAULT_TAG_NAME)
    
    # Clean the model and tag names for file paths
    model_name_clean = model_name.replace("/", "_")
    tag_clean = tag.replace(":", "_").replace("/", "_")
    
    try:
        # Load task results
        all_results_path = f"results/{model_name_clean}_{tag_clean}_result.jsonl"
        if not os.path.exists(all_results_path):
            return render_template_string(f"""
            <html>
            <head><title>Task Results Not Found</title></head>
            <body>
                <h1>Task Results Not Found</h1>
                <p>No results found for model {model_name} with tag {tag}.</p>
                <p><a href="/">Back to index</a></p>
            </body>
            </html>
            """)
            
        with open(all_results_path, "r") as f:
            all_results = f.readlines()
        all_results = [json.loads(line) for line in all_results]
        task_result = [result for result in all_results if result['task_id'] == task_id and result['subtask_id'] == subtask_id]
        
        # Load LLM history
        output_dir = f"tasks/{task_id}/outputs/{subtask_id}/{model_name_clean}_{tag_clean}"
        result_file = f"{output_dir}/llm_history.json"
        
        if not os.path.exists(result_file):
            return render_template_string(f"""
            <html>
            <head><title>Task History Not Found</title></head>
            <body>
                <h1>Task History Not Found</h1>
                <p>No LLM history found for task {task_id}.{subtask_id} with model {model_name} and tag {tag}.</p>
                <p><a href="/">Back to index</a></p>
            </body>
            </html>
            """)
            
        with open(result_file, "r") as f:
            latest_report = json.load(f)
            assert isinstance(latest_report, list), "Expected a list of results"
        latest_report = latest_report[-1]  # Get the latest report
        
        # Generate markdown report
        markdown = f"# Task {task_id}-{subtask_id} Report: {model_name} {tag}\n"
        markdown += f"\nLast run: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(os.path.getmtime(result_file)))}\n"
        markdown += f"{json.dumps(task_result, indent=2)}\n"

        for item in latest_report:        
            item = re.sub(r'([`*_{}[\]()])', r'\\\1', item)
            if item.startswith("##"):
                markdown += f"\n\n## {item[2:]}\n"
            else:
                markdown += "\n" + item.replace("system:\n -", "system:\n\n -")
        
        return render_template_string(md.markdown(markdown))
        
    except Exception as e:
        error_message = f"Error loading task details: {str(e)}"
        app.logger.error(error_message)
        return render_template_string(f"""
        <html>
        <head><title>Task Detail Error</title></head>
        <body>
            <h1>Error Loading Task Details</h1>
            <pre>{error_message}</pre>
            <p><a href="/">Back to index</a></p>
        </body>
        </html>
        """)


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)