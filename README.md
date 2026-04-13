# RAG-Based Question Answering System

A Retrieval-Augmented Generation (RAG) system that allows users to upload documents and ask questions based on their content using FastAPI, FAISS vector store, and OpenAI GPT.

## Features

- **Document Upload**: Support for PDF and TXT file formats
- **Intelligent Chunking**: Configurable chunk size with overlap for better context preservation
- **Vector Storage**: FAISS-based local vector store for efficient similarity search
- **Background Processing**: Asynchronous document ingestion using FastAPI background tasks
- **Question Answering**: GPT-3.5-turbo powered answers with context retrieval
- **Rate Limiting**: Basic rate limiting to prevent abuse
- **Metrics Tracking**: Performance monitoring including latency and similarity scores
- **RESTful API**: Clean API design with Pydantic validation

## Architecture

```
RAG System Architecture
======================

User Request
    |
    v
FastAPI Application
    |
    |--- Document Upload Endpoint
    |    |--- File Validation
    |    |--- Background Processing
    |    |--- Text Extraction (PDF/TXT)
    |    |--- Chunking Strategy
    |    |--- Embedding Generation
    |    |--- Vector Store Storage
    |
    |--- Question Answering Endpoint
    |    |--- Query Embedding
    |    |--- Similarity Search (FAISS)
    |    |--- Context Retrieval
    |    |--- LLM Generation (OpenAI)
    |    |--- Response Formatting
    |
    |--- Metrics Endpoint
    |    |--- Performance Tracking
    |    |--- System Statistics
    |
    v
Vector Store (FAISS)
    |
    |--- Document Chunks
    |--- Embeddings
    |--- Metadata
    |
    v
Persistent Storage
```

## Setup Instructions

### Prerequisites

- Python 3.8+
- No external API keys required (free version)

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd rag-qa-system
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements_free.txt
   ```

3. **Create necessary directories**
   ```bash
   mkdir -p uploads vector_store
   ```

### Configuration

The system works with default configuration. No API keys required!

```env
UPLOAD_DIR=./uploads
VECTOR_STORE_DIR=./vector_store
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
MAX_RETRIEVED_CHUNKS=5
```

### Running the Application

1. **Start the FastAPI server**
   ```bash
   python main.py
   ```

2. **Or use uvicorn directly**
   ```bash
   uvicorn main:app --host 0.0.0.0 --port 8000 --reload
   ```

3. **Access the API documentation**
   - Swagger UI: `http://localhost:8000/docs`
   - ReDoc: `http://localhost:8000/redoc`

## 3. Test the System

### Run the Free Web API
```bash
# Start the completely free web server (no API keys required)
python main_standalone.py
```

### Test Functionality
```bash
# Upload a document
curl -X POST "http://localhost:8000/api/v1/upload" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@test_sample.txt"

# Ask a question
curl -X POST "http://localhost:8000/api/v1/ask" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What are the applications of AI mentioned in the text?"
  }'
```

### Verify System Status
```bash
# Check that system is completely free
curl http://localhost:8000/health
```

## API Documentation

Visit `http://localhost:8000/docs` for interactive API documentation.

## API Usage

### Upload Document

```bash
curl -X POST "http://localhost:8000/api/v1/upload" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@document.pdf"
```

### Ask Question

```bash
curl -X POST "http://localhost:8000/api/v1/ask" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the main topic of the document?",
    "document_ids": ["doc-id-1", "doc-id-2"]
  }'
```

### Get Metrics

```bash
curl -X GET "http://localhost:8000/api/v1/metrics"
```

### List Documents

```bash
curl -X GET "http://localhost:8000/api/v1/documents"
```

## Technical Decisions

### Chunk Size Selection

**Chosen Chunk Size**: 1000 characters with 200 character overlap

**Rationale**:
- **Context Preservation**: 1000 characters provide sufficient context for most questions while maintaining focus
- **Processing Efficiency**: Balances between embedding generation time and retrieval quality
- **Overlap Strategy**: 200 character overlap ensures important information spanning chunk boundaries is not lost
- **Model Compatibility**: Works well with the chosen embedding model's context window

### Retrieval Failure Cases

**Observed Failure Case**: Questions requiring information from multiple distant chunks

**Example**: "What are the key differences between concepts mentioned in the introduction and conclusion?"

**Root Cause**: The similarity search retrieves chunks based on individual relevance, but may miss connections between distant but related content.

**Mitigation**: 
- Increased chunk overlap to capture more context
- Configurable retrieval count (MAX_RETRIEVED_CHUNKS)
- Future enhancement: implement multi-hop retrieval

### Metrics Tracking

**Tracked Metric**: Average Query Latency

**Implementation**:
- Tracks end-to-end query processing time
- Separates retrieval and generation times
- Maintains rolling window of last 100 queries
- Provides P95 latency for performance monitoring

**Value**: Helps identify performance bottlenecks and optimize system responsiveness

## Project Structure

```
rag-qa-system/
|
|--- app/
|    |--- __init__.py
|    |--- config.py              # Configuration management
|    |--- main.py                # FastAPI application entry point
|    |
|    |--- models/
|    |    |--- __init__.py
|    |    |--- schemas.py        # Pydantic models
|    |
|    |--- services/
|    |    |--- __init__.py
|    |    |--- document_processor.py  # Text extraction and chunking
|    |    |--- vector_store.py        # FAISS vector store management
|    |    |--- llm_service.py         # OpenAI integration
|    |    |--- metrics_service.py     # Performance tracking
|    |
|    |--- api/
|    |    |--- __init__.py
|    |    |--- routes.py         # API endpoints
|    |
|    |--- utils/
|         |--- __init__.py
|
|--- uploads/                    # Temporary file storage
|--- vector_store/              # FAISS index storage
|--- requirements.txt
|--- .env
|--- main.py
|--- README.md
```

## Dependencies

- **FastAPI**: Web framework for building APIs
- **PyPDF2**: PDF text extraction
- **sentence-transformers**: Text embedding generation
- **faiss-cpu**: Vector similarity search
- **openai**: GPT model integration
- **slowapi**: Rate limiting
- **pydantic**: Data validation
- **aiofiles**: Async file operations

## Performance Considerations

- **Vector Store**: FAISS provides efficient similarity search with O(log n) complexity
- **Background Processing**: Document ingestion doesn't block API responses
- **Caching**: Embeddings are cached in vector store for reuse
- **Rate Limiting**: Prevents system overload from excessive requests

## Future Enhancements

- **Redis Integration**: For distributed caching and job queue
- **Advanced Chunking**: Semantic chunking based on content structure
- **Multiple LLM Support**: Support for different language models
- **Document Management**: Version control and document updates
- **User Authentication**: Multi-tenant support
- **Advanced Metrics**: More detailed performance analytics

## Troubleshooting

### Common Issues

1. **OpenAI API Key Error**
   - Ensure your API key is correctly set in `.env`
   - Check your OpenAI API quota

2. **PDF Processing Errors**
   - Some PDFs may be scanned images (need OCR)
   - Corrupted PDF files may cause extraction failures

3. **Memory Issues**
   - Large documents may require chunk size adjustment
   - Monitor system memory usage with large document sets

4. **Slow Performance**
   - Check vector store size and consider indexing strategies
   - Monitor embedding generation time

### Health Check

```bash
curl http://localhost:8000/health
```

## License

This project is for educational purposes as part of the AI Internship assignment.
