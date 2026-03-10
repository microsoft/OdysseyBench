# Adapted from OfficeBench (https://github.com/zlwang-cs/OfficeBench)
# Licensed under the Apache License, Version 2.0.
# Modified by Microsoft.

import os
import sys
import fire
import pytesseract
from PIL import Image
import openai
openai.api_key = os.getenv("OPENAI_API_KEY")

current_file_path = os.path.dirname(os.path.abspath(__file__))
app_path = os.path.join(current_file_path, '..')
sys.path.insert(0, app_path)
sys.path.pop(0)  # Remove it immediately after importing


# DEMO = (
#     'You can recognize an image by calling `ocr_recognize_file` with 1 argument.\n'
#     '1. file_path: the path to the image file.\n'
#     "You can call it by generating command: {'app': 'ocr', 'action': 'ocr_recognize_file', 'file_path': ...}"
# )



import atexit
import json
import time
import requests
import os
from os.path import exists
from msal import PublicClientApplication, SerializableTokenCache
import requests
import json
from mimetypes import guess_type
import base64
from ruamel.yaml import YAML
yaml = YAML()
yaml.preserve_quotes = True  # Preserve the original quoting style
yaml.width = 4096

import base64
from mimetypes import guess_type



DEMO = (
    'recognize the text from an image file: '
    '{"app": "ocr", "action": "recognize_file", "file_path": [THE_PATH_TO_THE_IMAGE_FILE]}'
)

def construct_action(work_dir, args: dict, py_file_path='/apps/ocr_app/ocr_recognize_file.py'):
    # TODO: not sure if we need to specify the file path with the current workdir
    return f'python3 {py_file_path} --file_path {args["file_path"]}'

def get_response_openai(image_path):
    with open(image_path, "rb") as f:
        image_bytes = f.read()
    max_retries = 5
    for attempt in range(max_retries):
        try:
            response = openai.chat.completions.create(
                model="gpt-4o",  # or "gpt-4.1-mini"
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "请识别图片中的所有文本，并以表格形式输出，列用逗号分隔，行用换行分隔。"},
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_bytes.hex()}", "detail": "high"}}
                        ]
                    }
                ],
                max_tokens=1024,
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"Attempt {attempt + 1} failed: {e}")
            if attempt < max_retries - 1:
                import time
                time.sleep(5)
    return None



def ocr_recognize_file(file_path, exp_path=None):
    try:
        text = get_response_openai(file_path)
    except Exception as e:
        print ('error', e)
        text = None
    return text

def main(file_path, exp_path=None, debug=False):
    if not os.path.exists(file_path):
        return f'OBSERVATION: The file {file_path} does not exist. Failed to recognize text.'
    
    text = ocr_recognize_file(file_path, exp_path)
    if debug:
        print(text)
    if text:
        observation = f'OBSERVATION: The text from {file_path} is:\n{text}'
    else:
        observation = f'OBSERVATION: Failed to recognize text from {file_path}'
    return observation


if __name__ == '__main__':
    fire.Fire(main)
