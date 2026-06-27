"""
LLM wrapper using OpenAI's chat completions API.
Swap the client for any OpenAI-compatible endpoint (Ollama, Anthropic, etc.)
"""

from openai import OpenAI
from config.settings import LLM_MODEL, LLM_TEMPERATURE, MAX_TOKENS, OPENAI_API_KEY
from src.generation.prompts import SYSTEM_PROMPT, build_prompt


class LLMGenerator:
    def __init__(self):
        if not OPENAI_API_KEY:
            raise EnvironmentError(
                "OPENAI_API_KEY is not set. Export it as an environment variable."
            )
        self.client = OpenAI(api_key=OPENAI_API_KEY)

    def generate(self, question: str, retrieved_chunks: list) -> str:
        """
        Given a question and the retrieved context chunks,
        generates a grounded answer from the LLM.
        """
        user_prompt = build_prompt(question, retrieved_chunks)

        response = self.client.chat.completions.create(
            model=LLM_MODEL,
            temperature=LLM_TEMPERATURE,
            max_tokens=MAX_TOKENS,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response.choices[0].message.content.strip()
