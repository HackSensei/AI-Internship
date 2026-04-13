from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from app.api.routes import router
from app.config import Config
from app.services.metrics_service import MetricsService

# Initialize FastAPI app
app = FastAPI(
    title="RAG Question Answering System",
    description="A Retrieval-Augmented Generation system for document-based Q&A",
    version="1.0.0"
)

# Initialize rate limiter
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(router, prefix="/api/v1", tags=["rag"])

# Initialize metrics service
metrics_service = MetricsService()

@app.on_event("startup")
async def startup_event():
    """Initialize application on startup"""
    try:
        Config.validate()
        print("RAG System started successfully")
    except Exception as e:
        print(f"Startup error: {e}")
        raise

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "RAG Question Answering System",
        "version": "1.0.0",
        "endpoints": {
            "upload": "/api/v1/upload",
            "ask": "/api/v1/ask",
            "documents": "/api/v1/documents",
            "metrics": "/api/v1/metrics"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "config": {
            "chunk_size": Config.CHUNK_SIZE,
            "chunk_overlap": Config.CHUNK_OVERLAP,
            "max_retrieved_chunks": Config.MAX_RETRIEVED_CHUNKS
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
