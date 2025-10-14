import os
import json
import time
import logging
from typing import List, Dict, Tuple, Optional, Any
import openai
from openai import RateLimitError

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

openai.api_key = os.getenv("OPENAI_API_KEY")

class OpenAIWrapper:
    def __init__(self, model_name: str, sampling_params: Optional[Dict] = None, is_embedding: bool = False):
        self.model_name = model_name
        self.sampling_params = sampling_params or {}
        self.is_embedding = is_embedding

    def get_response(self, messages: List[Dict[str, str]]) -> Tuple[Any, Optional[str], float]:
        if self.is_embedding:
            # Embedding API
            input_text = messages if isinstance(messages, str) else messages[-1]['content']
            for attempt in range(5):
                try:
                    timestart = time.time()
                    response = openai.embeddings.create(model=self.model_name, input=input_text)
                    elapsed = time.time() - timestart
                    return response, None, elapsed
                except RateLimitError as e:
                    logger.warning(f"Rate limit exceeded: {e}. Retrying in 10 seconds...")
                    time.sleep(10)
            raise RuntimeError("OpenAI embedding API failed after retries.")
        else:
            # ChatCompletion API
            params = {
                "model": self.model_name,
                "messages": messages,
                "temperature": self.sampling_params.get("temperature", 0.7),
                "max_tokens": self.sampling_params.get("max_tokens", 1024),
                "top_p": self.sampling_params.get("top_p", 1.0),
            }
            for attempt in range(5):
                try:
                    timestart = time.time()
                    response = openai.chat.completions.create(**params)
                    elapsed = time.time() - timestart
                    content = response.choices[0].message.content
                    return response, content, elapsed
                except RateLimitError as e:
                    logger.warning(f"Rate limit exceeded: {e}. Retrying in 10 seconds...")
                    time.sleep(10)
            raise RuntimeError("OpenAI chat API failed after retries.")

# Example usage:
# wrapper = OpenAIWrapper("gpt-4o", {"temperature":0.5, "max_tokens":2048})
# resp, content, elapsed = wrapper.get_response([{"role":"user", "content":"Hello!"}])