import os
import uuid
import aiofiles
from typing import List, Optional
from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks
from slowapi import Limiter
from slowapi.util import get_remote_address
from app.models.schemas import (
    DocumentResponse, QuestionRequest, QuestionResponse, 
    ErrorResponse, MetricsResponse
)
from app.services.document_processor import DocumentProcessor
from app.services.vector_store import VectorStore
from app.services.llm_service import LLMService
from app.services.metrics_service import MetricsService
from app.config import Config
import time

# Initialize rate limiter
limiter = Limiter(key_func=get_remote_address)

# Initialize services
processor = DocumentProcessor()
vector_store = VectorStore()
llm_service = LLMService()
metrics_service = MetricsService()

router = APIRouter()

@router.post("/upload", response_model=DocumentResponse)
async def upload_document(
    file: UploadFile = File(...)
):
    """Upload and process a document"""
    
    # Validate file type
    allowed_types = ['application/pdf', 'text/plain']
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400, 
            detail=f"Unsupported file type: {file.content_type}. Allowed types: PDF, TXT"
        )
    
    # Generate document ID
    doc_id = str(uuid.uuid4())
    
    # Save uploaded file
    file_extension = 'pdf' if file.content_type == 'application/pdf' else 'txt'
    filename = f"{doc_id}.{file_extension}"
    file_path = os.path.join(Config.UPLOAD_DIR, filename)
    
    async with aiofiles.open(file_path, 'wb') as f:
        content = await file.read()
        await f.write(content)
    
    # Process document synchronously for demo
    try:
        chunks, embeddings, embedding_time = processor.process_document(file_path, file.content_type)
        
        # Add to vector store
        chunk_count, add_time = vector_store.add_document(
            doc_id, 
            chunks, 
            embeddings,
            {"filename": filename, "file_type": file.content_type}
        )
        
        # Record metrics
        metrics_service.record_document_addition(chunk_count)
        
        # Clean up uploaded file
        os.remove(file_path)
        
        print(f"Successfully processed document {doc_id}: {chunk_count} chunks")
        
        return DocumentResponse(
            id=doc_id,
            filename=file.filename,
            file_type=file.content_type,
            upload_time=time.time(),
            status="completed",
            chunk_count=chunk_count
        )
        
    except Exception as e:
        print(f"Error processing document {doc_id}: {str(e)}")
        # Clean up file on error
        if os.path.exists(file_path):
            os.remove(file_path)
        
        raise HTTPException(
            status_code=500,
            detail=f"Error processing document: {str(e)}"
        )

async def process_document_background(
    doc_id: str, 
    filename: str, 
    file_type: str, 
    file_path: str
):
    """Background task to process document"""
    try:
        # Process document
        chunks, embeddings, embedding_time = processor.process_document(file_path, file_type)
        
        # Add to vector store
        chunk_count, add_time = vector_store.add_document(
            doc_id, 
            chunks, 
            embeddings,
            {"filename": filename, "file_type": file_type}
        )
        
        # Record metrics
        metrics_service.record_document_addition(chunk_count)
        
        # Clean up uploaded file
        os.remove(file_path)
        
        print(f"Successfully processed document {doc_id}: {chunk_count} chunks")
        
    except Exception as e:
        print(f"Error processing document {doc_id}: {str(e)}")
        # Clean up file on error
        if os.path.exists(file_path):
            os.remove(file_path)

@router.post("/ask", response_model=QuestionResponse)
async def ask_question(request: QuestionRequest):
    """Ask a question about uploaded documents"""
    
    start_time = time.time()
    
    try:
        # Generate query embedding
        query_embedding, _ = processor.generate_embeddings([request.question])
        
        # Search for relevant chunks
        results, retrieval_time = vector_store.search(
            query_embedding, 
            k=Config.MAX_RETRIEVED_CHUNKS,
            doc_ids=request.document_ids
        )
        
        if not results:
            raise HTTPException(
                status_code=404,
                detail="No relevant information found in the documents"
            )
        
        # Extract context chunks and similarity scores
        context_chunks = [result[1] for result in results]
        similarity_scores = [result[2] for result in results]
        
        # Generate answer
        answer, generation_time = llm_service.generate_answer(request.question, context_chunks)
        
        # Calculate confidence
        confidence = llm_service.calculate_confidence(context_chunks, answer)
        
        # Prepare sources
        sources = [f"Document: {result[0]}, Similarity: {result[2]:.3f}" for result in results]
        
        # Record metrics
        metrics_service.record_query(retrieval_time, generation_time, similarity_scores)
        
        total_time = time.time() - start_time
        
        return QuestionResponse(
            answer=answer,
            sources=sources,
            confidence=confidence,
            retrieval_time=retrieval_time,
            generation_time=generation_time
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing question: {str(e)}"
        )

@router.get("/metrics", response_model=MetricsResponse)
async def get_metrics():
    """Get system metrics"""
    try:
        metrics = metrics_service.get_metrics()
        return MetricsResponse(
            total_documents=metrics["total_documents"],
            total_chunks=metrics["total_chunks"],
            avg_query_latency=metrics["avg_query_latency"],
            avg_similarity_score=metrics["avg_similarity_score"]
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error retrieving metrics: {str(e)}"
        )

@router.get("/documents", response_model=List[DocumentResponse])
async def list_documents():
    """List all uploaded documents"""
    try:
        documents = []
        for doc_id, doc_data in vector_store.documents.items():
            documents.append(DocumentResponse(
                id=doc_id,
                filename=doc_data["metadata"]["filename"],
                file_type=doc_data["metadata"]["file_type"],
                upload_time=0,  # We don't store upload time in current implementation
                status="processed",
                chunk_count=len(doc_data["chunks"])
            ))
        return documents
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error listing documents: {str(e)}"
        )

@router.delete("/documents/{doc_id}")
async def delete_document(doc_id: str):
    """Delete a document"""
    try:
        success = vector_store.delete_document(doc_id)
        if not success:
            raise HTTPException(
                status_code=404,
                detail=f"Document {doc_id} not found"
            )
        return {"message": f"Document {doc_id} deleted successfully"}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error deleting document: {str(e)}"
        )
