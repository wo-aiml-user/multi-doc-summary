import asyncio
from loguru import logger
from app.service.llm.client import generate_content_with_tracking, TokenTracker
from app.service.llm.prompts import map_prompt, reduce_prompt

async def map_chunk_async(chunk: str, chunk_index: int, sem: asyncio.Semaphore, tracker: TokenTracker) -> str:
    """Summarizes a single chunk of text."""
    async with sem:
        prompt = map_prompt.format(chunk_index=chunk_index, chunk=chunk)
        try:
            logger.debug(f"Starting summary map for chunk {chunk_index} ({len(chunk)} chars)")
            return await generate_content_with_tracking(prompt, tracker, use_async=True)
        except Exception as e:
            logger.error(f"Failed mapping chunk {chunk_index}: {str(e)}")
            return f"[ERROR mapping chunk {chunk_index}: {str(e)}]"

async def reduce_summaries_async(chunk_summaries: list[str], sem: asyncio.Semaphore, tracker: TokenTracker) -> str:
    """Merges all chunk summaries into a single document summary."""
    if len(chunk_summaries) == 1:
        return chunk_summaries[0]
        
    async with sem:
        combined_text = "\n\n".join([f"--- CHUNK SUMMARY {i+1} ---\n{s}" for i, s in enumerate(chunk_summaries)])
        prompt = reduce_prompt.format(combined_text=combined_text)
        
        try:
            logger.info(f"Starting document reduction phase combining {len(chunk_summaries)} chunk summaries.")
            return await generate_content_with_tracking(prompt, tracker, use_async=False)
        except Exception as e:
            logger.error(f"Failed to reduce document summaries: {str(e)}")
            raise e