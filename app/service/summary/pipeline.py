import asyncio
from typing import List, Dict
from loguru import logger
from fastapi import UploadFile

from app.model.doc_model import SummarizationResponse, TokenUsage
from app.service.llm.client import TokenTracker
from app.service.summary.extractor import extract_pages_from_pdf_bytes_async
from app.service.summary.map_reduce import (
    map_chunk_async,
    reduce_summaries_async
)

async def _process_single_document(file: UploadFile, tracker: TokenTracker) -> str:
    """Processes a single document: extract chunks (100 pages each) -> map (sequential) -> reduce"""
    logger.info(f"Processing document: {file.filename}")
    
    # Read bytes
    pdf_bytes = await file.read()
    
    # 1. Extract text from PDF bytes as chunks. Passed `pages_per_chunk=100` natively in extractor.py
    chunks = await extract_pages_from_pdf_bytes_async(pdf_bytes, file.filename)
    logger.info(f"Document {file.filename} parsed into {len(chunks)} chunks.")
    
    if not chunks:
        return "No text extracted from document."
        
    # 2. Map Phase (Parallel summarization of chunks via asyncio)
    # Using multiple async HTTP LLM calls concurrently as requested.
    # Setting concurrency to 5 (adjust if Free Tier limit hits again)
    dummy_sem = asyncio.Semaphore(5)
    
    map_tasks = [map_chunk_async(chunk, i + 1, dummy_sem, tracker) for i, chunk in enumerate(chunks)]
    chunk_summaries = await asyncio.gather(*map_tasks)
    
    valid_chunk_summaries = [s for s in chunk_summaries if not s.startswith("[ERROR")]
    
    if not valid_chunk_summaries:
        return "[ERROR: Failed to generate valid chunk summaries]"
        
    # 3. Reduce Phase (Merge chunk summaries into single doc summary)
    doc_summary = await reduce_summaries_async(valid_chunk_summaries, dummy_sem, tracker)
    logger.info(f"Finished processing document: {file.filename}")
    
    return doc_summary

async def run_multi_doc_summarization(files: List[UploadFile]) -> SummarizationResponse:
    """Orchestrates the multi-document map-reduce pipeline running safely sequentially."""
    tracker = TokenTracker()
    
    logger.info(f"Starting pipeline for {len(files)} documents sequentially to preserve quotas.")
    
    # Run per-document separate API call iteratively
    document_summaries: Dict[str, str] = {}
    for f in files:
        try:
            res = await _process_single_document(f, tracker)
            document_summaries[f.filename] = res
        except Exception as e:
            logger.error(f"Error processing {f.filename}: {str(e)}")
            document_summaries[f.filename] = f"[ERROR: {str(e)}]"
            
    return SummarizationResponse(
        document_summaries=document_summaries,
        token_usage=TokenUsage(
            input_tokens=tracker.input_tokens,
            output_tokens=tracker.output_tokens,
            total_tokens=tracker.total_tokens
        )
    )
