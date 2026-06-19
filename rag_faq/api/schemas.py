from pydantic import BaseModel, Field
from typing import List, Optional

# --- /ask endpoint schemas ---

class AskRequest(BaseModel):
    question: str = Field(..., description="The user query or question to match in the FAQ dataset.")
    top_k: Optional[int] = Field(None, description="Number of top results to return. Overrides default config.")

class FAQResultSchema(BaseModel):
    rank: int
    question: str
    answer: str
    score: float
    category: str
    tags: List[str]

class AskResponse(BaseModel):
    question: str
    results: List[FAQResultSchema]
    total_results: int
    message: Optional[str] = None   # plain-text info when results are empty
    not_found: Optional[bool] = False  # True when relevance is too low or an error occurred

# --- /ingest endpoint schemas ---

class IngestRequest(BaseModel):
    force_reload: Optional[bool] = Field(False, description="If true, wipes existing storage databases before importing.")

class IngestResponse(BaseModel):
    status: str
    chunks_ingested: int

# --- /health endpoint schemas ---

class HealthResponse(BaseModel):
    status: str
    mongodb_count: int
    chroma_count: Optional[int] = 0
    faiss_loaded: Optional[bool] = True
    embed_model: str
