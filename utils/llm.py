# Adapted from OfficeBench (https://github.com/zlwang-cs/OfficeBench)
# Licensed under the Apache License, Version 2.0.
# Modified by Microsoft.

from openai import OpenAI
import time
import numpy as np
import google.generativeai as genai
from mimetypes import guess_type
from utils.wrapper import OpenAIWrapper
import base64
import logging
import tiktoken
logging.basicConfig(level=logging.INFO)

class SimpleLLM:
    def __init__(self, service='llmapi', model_name='gpt-4o'):
        self.sampling_params = {
            "max_tokens": 4096,
            "temperature": 0.0,
            "top_p": 1.0,
        }

        self.llm_model = OpenAIWrapper(model_name, self.sampling_params)
    def generate_response(self, prompt='hello'):
        messages = [
            {"role": "user", "content": prompt}
        ]
        response = self.llm_model.get_response(messages)
        logging.info(f"Response: {response}")

        return response[1]
       

class ChatGPT:
    def __init__(self, model_name, service='llmapi', system_message=None):
        self.model_name = model_name
        self.system_message = system_message
        

        
        temperature = 0.0
        top_p = 1.0
        sampling_params = {
            "max_tokens": 4096,
            "temperature": temperature,
            "top_p": top_p,
        }
        self.llm_model = OpenAIWrapper(model_name, sampling_params)
                

    def get_model_options(
        self,
        temperature=0,
        per_example_max_decode_steps=1024,
        per_example_top_p=1,
        n_sample=1,
    ):
        return dict(
            temperature=temperature,
            n=n_sample,
            top_p=per_example_top_p,
            max_tokens=per_example_max_decode_steps,
        )

    def generate_plus_with_score(self, prompt, options=None, end_str=None):
        if options is None:
            options = self.get_model_options()
        enc = tiktoken.encoding_for_model('gpt-4o')
        tokens = enc.encode(prompt)
        prompt = enc.decode(tokens[-8000 :])
        messages = [
            {
                "role": "system",
                "content": (
                    "I will give you some examples, you need to follow the examples and complete the text, and no other content."
                    if self.system_message is None
                    else self.system_message
                ),
            },
            {"role": "user", "content": prompt},
        ]
        gpt_responses = None
        retry_num = 0
        retry_limit = 2
        error = None
        while gpt_responses is None:
            try:
                gpt_responses = self.llm_model.get_response(messages)[0]
                error = None
            except Exception as e:
                print(str(e), flush=True)
                error = str(e)
                if "This model's maximum context length is" in str(e):
                    print(e, flush=True)
                    gpt_responses = {
                        "choices": [{"message": {"content": "PLACEHOLDER"}}]
                    }
                elif retry_num > retry_limit:
                    error = "too many retry times"
                    gpt_responses = {
                        "choices": [{"message": {"content": "PLACEHOLDER"}}]
                    }
                else:
                    time.sleep(60)
                retry_num += 1
        if error:
            raise Exception(error)
        results = []
        for i, res in enumerate(gpt_responses["choices"]):
            text = res["message"]["content"]
            fake_conf = (len(gpt_responses["choices"]) - i) / len(
                gpt_responses["choices"]
            )
            results.append((text, np.log(fake_conf)))

        return results

    def generate(self, prompt, options=None, end_str=None):
        if options is None:
            options = self.get_model_options()
        options["n"] = 1
        result = self.generate_plus_with_score(prompt, options, end_str)[0][0]
        return result





