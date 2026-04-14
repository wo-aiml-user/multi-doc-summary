map_prompt = """You are an expert summarizer. Summarize the following document excerpt. Focus on extracting the key entities, main themes, and critical information. Be concise and factual.

chunk {chunk_index} : {chunk}

Summary:"""

reduce_prompt = """You are an expert synthesizer. I am providing you with multiple sequential partial summaries from a single large document. Your task is to merge and synthesize these partial summaries into a single, comprehensive, and cohesive final document summary. Remove redundancies, ensure logical flow, and preserve all critical extracted information.

{combined_text}

Final Comprehensive Summary:"""
