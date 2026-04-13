# RAG System Architecture Diagram

## System Overview

```
                    +---------------------+
                    |     User/Client     |
                    +---------------------+
                              |
                              | HTTP Requests
                              v
                    +---------------------+
                    |   FastAPI Server    |
                    |   (Port 8000)       |
                    +---------------------+
                              |
        +---------------------+---------------------+
        |                     |                     |
        v                     v                     v
+----------------+  +----------------+  +----------------+
| Document Upload |  | Question Ask   |  | Metrics/Status |
|    Endpoint     |  |   Endpoint     |  |   Endpoints    |
+----------------+  +----------------+  +----------------+
        |                     |                     |
        | Background Tasks    | Query Processing    |
        v                     v                     v
+----------------+  +----------------+  +----------------+
| Document       |  | Embedding      |  | Metrics        |
| Processor      |  | Generation     |  | Service        |
| - PDF/TXT      |  | - Sentence     |  | - Latency      |
| - Chunking     |  |   Transformers |  | - Similarity   |
| - Overlap      |  | - MiniLM-L6-v2 |  | - Query Count  |
+----------------+  +----------------+  +----------------+
        |                     |
        |                     |
        v                     v
+----------------+  +----------------+
| Vector Store   |  | Vector Store   |
| (FAISS)        |  | (FAISS)        |
| - Index        |  | - Search       |
| - Metadata     |  | - Similarity   |
| - Persistence  |  | - Retrieval    |
+----------------+  +----------------+
        |                     |
        |                     |
        v                     v
+----------------+  +----------------+
| Local Storage  |  | LLM Service    |
| - ./uploads    |  | - OpenAI GPT   |
| - ./vector_store| | - 3.5-turbo    |
| - Pickle Files |  | - Answer Gen   |
+----------------+  +----------------+
```

## Data Flow Diagram

### Document Upload Flow

```
User Uploads File
       |
       v
FastAPI Receives Multipart Data
       |
       v
File Validation (PDF/TXT)
       |
       v
Save to ./uploads (Temporary)
       |
       v
Background Task Started
       |
       v
Text Extraction (PyPDF2/Plain Text)
       |
       v
Chunking (1000 chars, 200 overlap)
       |
       v
Embedding Generation (Sentence Transformers)
       |
       v
Store in FAISS Index
       |
       v
Save Metadata (Pickle)
       |
       v
Cleanup Temporary File
       |
       v
Return Document ID to User
```

### Question Answering Flow

```
User Asks Question
       |
       v
FastAPI Receives Question
       |
       v
Query Embedding Generation
       |
       v
FAISS Similarity Search
       |
       v
Retrieve Top-K Chunks
       |
       v
Format Context for LLM
       |
       v
Call OpenAI GPT-3.5-turbo
       |
       v
Generate Answer
       |
       v
Calculate Confidence Score
       |
       v
Format Response with Sources
       |
       v
Return to User
```

## Component Architecture

### 1. API Layer (FastAPI)
```
/api/v1/
  |- POST /upload          # Document upload
  |- POST /ask             # Question answering
  |- GET  /documents       # List documents
  |- DELETE /documents/{id} # Delete document
  |- GET  /metrics         # System metrics
  |- GET  /health          # Health check
```

### 2. Service Layer
```
Services/
  |- DocumentProcessor     # Text extraction & chunking
  |- VectorStore          # FAISS management
  |- LLMService           # OpenAI integration
  |- MetricsService       # Performance tracking
```

### 3. Data Layer
```
Storage/
  |- ./uploads/           # Temporary files
  |- ./vector_store/      # FAISS index & metadata
    |- faiss.index       # FAISS vector index
    |- metadata.pkl      # Document metadata
```

## Technology Stack

### Backend Framework
- **FastAPI**: High-performance async web framework (0.104.1)
- **Pydantic**: Data validation and serialization (2.5.0)
- **Uvicorn**: ASGI server

### Document Processing
- **PyPDF2**: PDF text extraction (3.0.1)
- **Sentence Transformers**: Text embeddings (all-MiniLM-L6-v2)

### Vector Storage
- **FAISS**: Facebook AI Similarity Search (CPU version) (1.8.0)
- **NumPy**: Numerical computations
- **Pickle**: Metadata persistence

### LLM Integration
- **Free Local Processing**: No external API required
- **Ollama Support**: Optional local LLM integration
- **Fallback System**: Keyword-based answer generation

### Performance & Monitoring
- **SlowAPI**: Rate limiting
- **Custom Metrics**: Latency and similarity tracking

## Configuration Management

### Environment Variables
```env
OPENAI_API_KEY=your_key_here
REDIS_URL=redis://localhost:6379/0
UPLOAD_DIR=./uploads
VECTOR_STORE_DIR=./vector_store
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
MAX_RETRIEVED_CHUNKS=5
```

### Key Design Decisions

1. **Chunk Size**: 1000 characters with 200 overlap
   - Balances context preservation and processing efficiency
   - Overlap prevents information loss at chunk boundaries

2. **Vector Store**: FAISS CPU version
   - Efficient similarity search without GPU requirements
   - Persistent storage with automatic loading

3. **Background Processing**: FastAPI BackgroundTasks
   - Non-blocking document ingestion
   - Better user experience

4. **Rate Limiting**: SlowAPI with IP-based limits
   - Prevents system abuse
   - Configurable rate limits

## Security Considerations

1. **File Upload Validation**
   - Content type checking (PDF/TXT only)
   - File size limits
   - Temporary file cleanup

2. **API Security**
   - Rate limiting per IP
   - Input validation with Pydantic
   - Error handling without information leakage

3. **Data Privacy**
   - No persistent storage of original files
   - Temporary files cleaned after processing
   - OpenAI API calls for LLM (review privacy policy)

## Performance Characteristics

### Expected Latency
- **Document Upload**: 2-5 seconds (background processing)
- **Question Answering**: 1-3 seconds
- **Similarity Search**: <100ms for typical document sets

### Scalability Factors
- **FAISS Index Size**: Linear growth with document count
- **Memory Usage**: Proportional to stored embeddings
- **Concurrent Requests**: Limited by OpenAI API rate limits

### Bottlenecks
1. **OpenAI API**: External dependency with rate limits
2. **Embedding Generation**: CPU-intensive for large documents
3. **FAISS Search**: Performance degrades with very large indices

## Monitoring & Observability

### Metrics Tracked
- Query latency (end-to-end)
- Retrieval time vs generation time
- Similarity scores distribution
- Document processing success rate
- API request rates

### Health Checks
- API endpoint availability
- Vector store accessibility
- OpenAI API connectivity
- Disk space for uploads

## Deployment Architecture

### Development Setup
```
Local Machine
  |- Python 3.8+
  |- FastAPI Development Server
  |- Local FAISS Index
  |- OpenAI API (Internet)
```

### Production Considerations
```
Load Balancer
  |- Multiple FastAPI Instances
  |- Shared Vector Store (Redis/Cloud)
  |- Container Orchestration
  |- Monitoring & Logging
```

This architecture provides a solid foundation for the RAG system while maintaining flexibility for future enhancements and scaling.
