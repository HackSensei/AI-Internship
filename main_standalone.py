#!/usr/bin/env python3
"""
Standalone RAG System - Completely Free
No external dependencies or API keys required
"""

import os
import uuid
import time
import asyncio
from typing import List, Optional
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
import aiofiles

# Import our free services
from app.services.document_processor import DocumentProcessor
from app.services.vector_store import VectorStore  
from app.services.llm_service import LLMService
from app.services.metrics_service import MetricsService
from app.models.schemas import (
    DocumentResponse, QuestionRequest, QuestionResponse, 
    ErrorResponse, MetricsResponse
)
from app.config import Config

# Initialize FastAPI app
app = FastAPI(
    title="RAG Question Answering System (Free Version)",
    description="A completely free RAG system with no external dependencies",
    version="1.0.0"
)

# Initialize rate limiter
limiter = Limiter(key_func=get_remote_address)

# Initialize services
processor = DocumentProcessor()
vector_store = VectorStore()
llm_service = LLMService()
metrics_service = MetricsService()

# Include API routes
from app.api.routes import router
app.include_router(router, prefix="/api/v1", tags=["rag"])

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup_event():
    """Initialize application on startup"""
    try:
        Config.validate()
        print("🚀 Free RAG System started successfully!")
        print("📋 No external API keys required!")
        print("🔧 Using completely local processing")
    except Exception as e:
        print(f"❌ Startup error: {e}")
        raise

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Free RAG Question Answering System",
        "version": "1.0.0",
        "status": "completely offline",
        "endpoints": {
            "upload": "/api/v1/upload",
            "ask": "/api/v1/ask", 
            "documents": "/api/v1/documents",
            "metrics": "/api/v1/metrics"
        },
        "features": [
            "No external dependencies",
            "Local processing only",
            "Free to use"
        ]
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "mode": "completely_free",
        "config": {
            "chunk_size": Config.CHUNK_SIZE,
            "chunk_overlap": Config.CHUNK_OVERLAP,
            "max_retrieved_chunks": Config.MAX_RETRIEVED_CHUNKS,
            "external_dependencies": "none"
        }
    }

@app.post("/api/v1/upload", response_model=DocumentResponse)
@limiter.limit("10/minute")
async def upload_document(file: UploadFile = File(...)):
    """Upload and process a document - completely free version"""
    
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
    
    try:
        # Process document synchronously (no background tasks needed)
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
        
        print(f"✅ Successfully processed document {doc_id}: {chunk_count} chunks")
        
        return DocumentResponse(
            id=doc_id,
            filename=file.filename,
            file_type=file.content_type,
            upload_time=time.time(),
            status="completed",
            chunk_count=chunk_count
        )
        
    except Exception as e:
        print(f"❌ Error processing document {doc_id}: {str(e)}")
        # Clean up file on error
        if os.path.exists(file_path):
            os.remove(file_path)
        
        raise HTTPException(
            status_code=500,
            detail=f"Error processing document: {str(e)}"
        )

@app.post("/api/v1/ask", response_model=QuestionResponse)
@limiter.limit("30/minute")
async def ask_question(request: QuestionRequest):
    """Ask a question about uploaded documents - completely free version"""
    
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
                detail="No relevant information found in documents"
            )
        
        # Extract context chunks and similarity scores
        context_chunks = [result['chunk'] for result in results]
        similarity_scores = [result['similarity'] for result in results]
        
        # Generate answer using free LLM service
        answer, generation_time = llm_service.generate_answer(request.question, context_chunks)
        
        # Calculate confidence
        confidence = llm_service.calculate_confidence(context_chunks, answer)
        
        # Prepare sources
        sources = [f"Document: {result['doc_id']}, Similarity: {result['similarity']:.3f}" for result in results]
        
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

@app.get("/api/v1/documents")
async def list_documents():
    """List all uploaded documents"""
    try:
        documents = []
        for doc_id, doc_data in vector_store.documents.items():
            documents.append({
                "id": doc_id,
                "filename": doc_data["metadata"]["filename"],
                "file_type": doc_data["metadata"]["file_type"],
                "chunk_count": len(doc_data["chunks"]),
                "status": "processed"
            })
        return documents
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error listing documents: {str(e)}"
        )

@app.delete("/api/v1/documents/{doc_id}")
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
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error deleting document: {str(e)}"
        )

@app.get("/api/v1/metrics", response_model=MetricsResponse)
async def get_metrics():
    """Get system metrics"""
    try:
        # Get vector store stats
        vector_stats = vector_store.get_document_stats()
        
        # Get metrics from service
        metrics = metrics_service.get_metrics()
        
        return MetricsResponse(
            total_documents=vector_stats["total_documents"],
            total_chunks=vector_stats["total_chunks"],
            avg_query_latency=metrics["avg_query_latency"],
            avg_similarity_score=metrics["avg_similarity_score"]
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error retrieving metrics: {str(e)}"
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
