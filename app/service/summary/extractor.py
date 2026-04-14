import fitz  # PyMuPDF
from loguru import logger
from starlette.concurrency import run_in_threadpool

async def extract_pages_from_pdf_bytes_async(pdf_bytes: bytes, doc_name: str, pages_per_chunk: int = 50) -> list[str]:
    """
    Asynchronously extract text from PDF bytes using PyMuPDF.
    Groups multiple pages into a single chunk.
    """
    return await run_in_threadpool(_extract_pages_sync, pdf_bytes, doc_name, pages_per_chunk)

def _extract_pages_sync(pdf_bytes: bytes, doc_name: str, pages_per_chunk: int) -> list[str]:
    """Synchronous helper function to extract pages from PDF stream."""
    try:
        logger.info(f"Extracting chunks from {doc_name} ({pages_per_chunk} pages per chunk)")
        chunks = []
        with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
            current_chunk = []
            for i, page in enumerate(doc):
                text = page.get_text().strip()
                if text:
                    current_chunk.append(text)
                
                # Close the chunk after collecting `pages_per_chunk` pages
                if (i + 1) % pages_per_chunk == 0:
                    chunks.append("\n\n".join(current_chunk))
                    current_chunk = []
            
            # Append any remaining pages in the last partial chunk
            if current_chunk:
                chunks.append("\n\n".join(current_chunk))
        
        logger.info(f"Successfully extracted {len(chunks)} chunks from {doc_name}")
        return chunks
    except Exception as e:
        logger.error(f"Failed to extract text from {doc_name}: {str(e)}")
        raise e
