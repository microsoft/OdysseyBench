"""
Report Generator module for Blueprint task evaluation results.

This module provides classes and functions to generate reports in various formats
from evaluation results data.
"""

import os
import logging
import json
from typing import Dict, List, Any, Optional


class ReportGenerator:
    """Generates evaluation reports in different formats."""
    
    # Section titles for app categories
    SECTION_TITLES = ["Single App", "Two Apps", "Three Apps"]
    
    @staticmethod
    def format_overall_report(stats: Dict[str, Any]) -> str:
        """
        Format the overall evaluation report as a string.
        
        Args:
            stats: Dictionary containing evaluation statistics
            
        Returns:
            Formatted report string
        """
        overall_report = []
        overall_report.append(f"{stats['model_name']} {stats['tag_name']}")
        
        # Format app tag stats
        for num_app_tag in stats['app_tags']:
            success = stats['app_tags'][num_app_tag]['success']
            total_available = stats['app_tags'][num_app_tag]['total_available']
            total = stats['app_tags'][num_app_tag]['total']
            overall_report.append(f"Num_App_Tag {num_app_tag}: {success}/{total_available}={success/max(total_available,1)*100:.3f}% (of {total})")
        
        # Format overall stats
        overall_report.append(f"Overall: {stats['overall']['success']}/{stats['overall']['total_available']}={stats['overall']['success']/max(stats['overall']['total_available'],1)*100:.3f}% (of {stats['overall']['total']})")
        
        # Format tool stats
        overall_report.append("====================================")
        overall_report.append("Tool Stats:")
        for tool, count in stats['tool_stats'].items():
            overall_report.append(f"{tool}: {count}")
        
        # Format error stats
        overall_report.append("====================================")
        overall_report.append("Error Stats:")
        for error, count in stats['error_stats'].items():
            overall_report.append(f"{error}: {count}")
        overall_report.append("====================================")
        
        return "\n".join(overall_report)
    
    @staticmethod
    def make_html_div(task_id: str, subtask_id: str, is_success: bool, result_available: bool, model_name: str = None, tag_name: str = None) -> str:
        """
        Create an HTML div for a task result.
        
        Args:
            task_id: Task identifier
            subtask_id: Subtask identifier
            is_success: Whether the task was successful
            result_available: Whether results are available
            model_name: Model name to include in the query string (optional)
            tag_name: Tag name to include in the query string (optional)
            
        Returns:
            HTML div string
        """
        try:
            task_text = json.load(open(f"./tasks/{task_id}/subtasks_new/{subtask_id}.json"))['task']
            hover_text = f"{task_id}.{subtask_id}: {task_text}"
            color = "green" if is_success else "red" if result_available else "gray"
            
            # Build the query string with model and tag if provided
            query_params = []
            if model_name:
                query_params.append(f"model={model_name}")
            if tag_name:
                query_params.append(f"tag={tag_name}")
            
            query_string = f"?{'&'.join(query_params)}" if query_params else ""
            
            return f'<a href="/task/{task_id}.{subtask_id}{query_string}"><div style="background-color: {color}; color: white; padding: 10px; margin: 5px; border-radius: 5px;" title="{hover_text}">{task_id}.{subtask_id}</div></a>'
        except Exception as e:
            logging.error(f"Error creating HTML div for {task_id}.{subtask_id}: {e}")
            return f'<div style="background-color: gray; color: white; padding: 10px; margin: 5px; border-radius: 5px;">{task_id}.{subtask_id} (Error)</div>'
    
    @staticmethod
    def make_html_report(stats: Dict[str, Any], html_results: Dict[str, List[str]], result_path: Optional[str]) -> str:
        """
        Generate an HTML report from evaluation results.
        
        Args:
            stats: Dictionary containing evaluation statistics
            html_results: Dictionary mapping app tags to HTML divs
            result_path: Path to save the HTML report (optional)
            
        Returns:
            HTML report string
        """
        # Generate report lines using the helper method
        overall_report = ReportGenerator.format_overall_report(stats)
        
        html_content = """
        <html>
        <head>
            <title>Evaluation Report</title>
            <style>
                body { font-family: Arial, sans-serif; }
                .container { display: flex; flex-wrap: wrap; }
                .task { margin: 10px; }
            </style>
            <script>
                // Reload the page every 60 seconds
                setTimeout(function() {
                    window.location.reload();
                }, 60000);
            </script>
        </head>
        <body>
            <h1>Evaluation Report</h1>
        """
        html_content += "<pre>" + overall_report + "</pre>\n"

        for num_app_tag in html_results:
            html_content += f"<h2>{ReportGenerator.SECTION_TITLES[int(num_app_tag)-1]}</h2>\n"
            html_content += "<div class='container'>\n"  # Wrap the content in a div for proper spacing
            for div in html_results[num_app_tag]:
                html_content += div + "<br>\n"  # Add <br> for line breaks within the div
            html_content += "</div>\n"  # Close the div
                
        html_content += """
        </body>
        </html>
        """
        
        if result_path is not None:
            try:
                with open(result_path.replace('.jsonl', '.html'), 'w') as f:
                    f.write(html_content)
                logging.debug(f"HTML report saved to {result_path.replace('.jsonl', '.html')}")
            except Exception as e:
                logging.error(f"Error writing HTML report to {result_path}: {e}")
        
        return html_content
    
    @staticmethod
    def save_json_report(stats: Dict[str, Any], result_path: str) -> None:
        """
        Save evaluation stats as a JSON file.
        
        Args:
            stats: Dictionary containing evaluation statistics
            result_path: Path to save the JSON report
        """
        try:
            json_path = result_path.replace('.jsonl', '_overall.json')
            with open(json_path, 'w') as f:
                json.dump(stats, f, indent=4)
            logging.debug(f"Overall report saved to {json_path}")
        except Exception as e:
            logging.error(f"Error writing JSON report to {result_path}: {e}")