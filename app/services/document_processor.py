import os
import uuid
from typing import List, Tuple
import PyPDF2
from app.config import Config
import time

class DocumentProcessor:
    def __init__(self):
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.chunk_size = Config.CHUNK_SIZE
        self.chunk_overlap = Config.CHUNK_OVERLAP
    
    def extract_text_from_pdf(self, file_path: str) -> str:
        """Extract text from PDF file"""
        text = ""
        try:
            with open(file_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                for page in reader.pages:
                    text += page.extract_text() + "\n"
        except Exception as e:
            raise ValueError(f"Error processing PDF: {str(e)}")
        return text
    
    def extract_text_from_txt(self, file_path: str) -> str:
        """Extract text from TXT file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read()
        except UnicodeDecodeError:
            with open(file_path, 'r', encoding='latin-1') as file:
                return file.read()
    
    def chunk_text(self, text: str) -> List[str]:
        """Split text into chunks with overlap"""
        if len(text) <= self.chunk_size:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            
            if end >= len(text):
                chunks.append(text[start:])
                break
            
            # Try to break at word boundary
            chunk = text[start:end]
            last_space = chunk.rfind(' ')
            if last_space > self.chunk_size * 0.8:  # If we have a good break point
                chunk = text[start:start + last_space]
                end = start + last_space
            
            chunks.append(chunk.strip())
            start = end - self.chunk_overlap if end < len(text) else end
        
        return [chunk for chunk in chunks if chunk.strip()]
    
    def generate_embeddings(self, chunks: List[str]) -> Tuple[np.ndarray, float]:
        """Generate simple word frequency embeddings without external dependencies"""
        start_time = time.time()
        
        # Simple word frequency based embeddings (100-dim)
        embeddings_list = []
        for chunk in chunks:
            # Simple word tokenization
            words = chunk.lower().split()
            # Create 100-dim vector based on word frequencies
            embedding = [0.0] * 100
            
            # Hash first 100 words to positions 0-99
            for i, word in enumerate(words[:100]):
                # Simple hash function
                hash_val = sum(ord(c) for c in word) % 100
                embedding[i % 100] = hash_val / 100.0
            
            embeddings_list.append(embedding)
        
        embeddings_array = np.array(embeddings_list)
        generation_time = time.time() - start_time
        return embeddings_array, generation_time
    
    def process_document(self, file_path: str, file_type: str) -> Tuple[List[str], np.ndarray, float]:
        """Process document: extract text, chunk, and generate embeddings"""
        # Extract text
        if file_type.lower() == 'pdf':
            text = self.extract_text_from_pdf(file_path)
        elif file_type.lower() == 'txt':
            text = self.extract_text_from_txt(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_type}")
        
        # Chunk text
        chunks = self.chunk_text(text)
        
        # Generate embeddings
        embeddings, embedding_time = self.generate_embeddings(chunks)
        
        return chunks, embeddings, embedding_time
