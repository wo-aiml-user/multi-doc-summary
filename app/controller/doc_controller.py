from fastapi import APIRouter, File, UploadFile
from loguru import logger
from typing import List

from app.utils.response import error_response, success_response
from app.service.summary.pipeline import run_multi_doc_summarization

router = APIRouter()

@router.post("/summarize")
async def summarize_documents(files: List[UploadFile] = File(...)):
    """
    Accepts single or multiple PDF documents and returns their hierarchical map-reduced summaries.
    Executes synchronously from the client's perspective (blocking). 
    Includes rigorous Gemini token usage tracking.
    """
    if not files:
        return error_response("No files provided", 400)
        
    try:
        # Pipeline orchestration
        result = await run_multi_doc_summarization(files)
        
        return success_response(
            {
                "document_summaries": result.document_summaries,
                "final_summary": result.final_summary,
                "token_usage": result.token_usage.dict()
            },
            200
        )
    except Exception as e:
        logger.error(f"Summarization pipeline failed: {str(e)}")
        return error_response(f"Summarization failed: {str(e)}", 500)
