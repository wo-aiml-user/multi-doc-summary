from pydantic import BaseModel, Field
from typing import List, Dict

class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0

class SummarizationResponse(BaseModel):
    document_summaries: Dict[str, str] = Field(
        default_factory=dict, 
        description="Individual summaries for each input document."
    )
    token_usage: TokenUsage = Field(
        default_factory=TokenUsage,
        description="Total Gemini API token usage for this request."
    )
