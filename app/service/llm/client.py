import os
from google import genai
from loguru import logger
from typing import Optional
from app.config import settings
from starlette.concurrency import run_in_threadpool

class TokenTracker:
    def __init__(self):
        self.input_tokens = 0
        self.output_tokens = 0

    def add(self, prompt: int, candidate: int):
        self.input_tokens += prompt
        self.output_tokens += candidate

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


_client: Optional[genai.Client] = None

def get_client() -> genai.Client:
    global _client
    if _client is None:
        if not settings.GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY is not set correctly in config.")
        _client = genai.Client(api_key=settings.GEMINI_API_KEY)
    return _client

async def generate_content_with_tracking(prompt: str, tracker: TokenTracker, use_async: bool = False) -> str:
    from app.config import settings
    from starlette.concurrency import run_in_threadpool
    client = get_client()
    try:
        if use_async:
            response = await client.aio.models.generate_content(
                model=settings.GEMINI_MODEL,
                contents=prompt,
            )
        else:
            response = await run_in_threadpool(
                client.models.generate_content,
                model=settings.GEMINI_MODEL,
                contents=prompt,
            )
        if hasattr(response, "usage_metadata") and response.usage_metadata is not None:
            tracker.add(
                response.usage_metadata.prompt_token_count or 0,
                response.usage_metadata.candidates_token_count or 0
            )
        return response.text
    except Exception as e:
        logger.error(f"GenAI generation failed: {e}")
        raise e
