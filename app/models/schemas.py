from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime

class DocumentUpload(BaseModel):
    filename: str
    file_type: str

class DocumentResponse(BaseModel):
    id: str
    filename: str
    file_type: str
    upload_time: datetime
    status: str
    chunk_count: Optional[int] = None

class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    document_ids: Optional[List[str]] = None

class QuestionResponse(BaseModel):
    answer: str
    sources: List[str]
    confidence: float
    retrieval_time: float
    generation_time: float

class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None

class MetricsResponse(BaseModel):
    total_documents: int
    total_chunks: int
    avg_query_latency: float
    avg_similarity_score: float
