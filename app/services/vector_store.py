import os
import pickle
import uuid
from typing import List, Tuple, Dict
import numpy as np
from app.config import Config
import time

class VectorStore:
    def __init__(self):
        self.index = None
        self.documents = {}  # doc_id -> {"chunks": List[str], "metadata": Dict}
        self.chunk_to_doc = {}  # chunk_index -> doc_id
        self.dimension = 384  # Dimension for all-MiniLM-L6-v2
        self.next_chunk_id = 0
        self.index_path = os.path.join(Config.VECTOR_STORE_DIR, "faiss.index")
        self.metadata_path = os.path.join(Config.VECTOR_STORE_DIR, "metadata.pkl")
        
        self._load_existing_store()
    
    def _load_existing_store(self):
        """Load existing vector store if available"""
        if os.path.exists(self.index_path) and os.path.exists(self.metadata_path):
            try:
                self.index = faiss.read_index(self.index_path)
                with open(self.metadata_path, 'rb') as f:
                    data = pickle.load(f)
                    self.documents = data['documents']
                    self.chunk_to_doc = data['chunk_to_doc']
                    self.next_chunk_id = data['next_chunk_id']
                print(f"Loaded existing vector store with {self.index.ntotal} chunks")
            except Exception as e:
                print(f"Error loading existing store: {e}")
                self._initialize_store()
        else:
            self._initialize_store()
    
    def _initialize_store(self):
        """Initialize new vector store"""
        self.index = faiss.IndexFlatL2(self.dimension)
        self.documents = {}
        self.chunk_to_doc = {}
        self.next_chunk_id = 0
        self.chunks = []
        self.embeddings = []
    
    def add_document(self, doc_id: str, chunks: List[str], embeddings: np.ndarray, metadata: Dict) -> int:
        """Add document chunks and embeddings to simple vector store"""
        start_time = time.time()
        
        # Store document metadata
        self.documents[doc_id] = {
            "chunks": chunks,
            "metadata": metadata
        }
        
        # Add to global storage
        self.chunks.extend([(doc_id, i) for i in range(len(chunks))])
        
        # Simple storage (no FAISS dependency)
        if not hasattr(self, 'embeddings'):
            self.embeddings = []
        
        self.embeddings.extend(embeddings)
        
        # Save to disk
        self._save_store()
        
        add_time = time.time() - start_time
        return len(chunks), add_time
    
    def search(self, query_embedding: np.ndarray, k: int = None, doc_ids: List[str] = None) -> List[Tuple[str, str, float]]:
        """Search for similar chunks"""
        if k is None:
            k = Config.MAX_RETRIEVED_CHUNKS
        
        start_time = time.time()
        
        # Perform search
        distances, indices = self.index.search(query_embedding, k * 2)  # Get more results for filtering
        
        results = []
        for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            if idx == -1:  # FAISS returns -1 for invalid results
                continue
            
            chunk_id = int(idx)
            doc_id = self.chunk_to_doc.get(chunk_id)
            
            if not doc_id:
                continue
            
            # Filter by document IDs if specified
            if doc_ids and doc_id not in doc_ids:
                continue
            
            # Get chunk text
            doc_data = self.documents[doc_id]
            chunk_index = doc_data["chunk_ids"].index(chunk_id)
            chunk_text = doc_data["chunks"][chunk_index]
            
            # Convert L2 distance to similarity score (higher is better)
            similarity = 1 / (1 + dist)
            
            results.append((doc_id, chunk_text, similarity))
            
            if len(results) >= k:
                break
        
        search_time = time.time() - start_time
        return results, search_time
    
    def get_document_stats(self) -> Dict:
        """Get statistics about stored documents"""
        total_chunks = self.index.ntotal if self.index else 0
        return {
            "total_documents": len(self.documents),
            "total_chunks": total_chunks,
            "avg_chunks_per_doc": total_chunks / len(self.documents) if self.documents else 0
        }
    
    def delete_document(self, doc_id: str) -> bool:
        """Delete a document from the vector store"""
        if doc_id not in self.documents:
            return False
        
        # Note: FAISS doesn't support deletion, so we'd need to rebuild the index
        # For simplicity, we'll just remove from metadata and rebuild on next search
        del self.documents[doc_id]
        
        # Remove chunk mappings
        chunks_to_remove = [chunk_id for chunk_id, d_id in self.chunk_to_doc.items() if d_id == doc_id]
        for chunk_id in chunks_to_remove:
            del self.chunk_to_doc[chunk_id]
        
        # Rebuild index (simplified approach)
        self._rebuild_index()
        self._save_store()
        
        return True
    
    def _rebuild_index(self):
        """Rebuild the FAISS index from remaining documents"""
        self.index = faiss.IndexFlatL2(self.dimension)
        self.next_chunk_id = 0
        
        # Re-add all remaining documents
        temp_chunk_to_doc = {}
        temp_documents = {}
        
        for doc_id, doc_data in self.documents.items():
            temp_documents[doc_id] = {
                "chunks": doc_data["chunks"],
                "metadata": doc_data["metadata"],
                "chunk_ids": []
            }
            
            # Regenerate embeddings for this document
            from app.services.document_processor import DocumentProcessor
            processor = DocumentProcessor()
            embeddings, _ = processor.generate_embeddings(doc_data["chunks"])
            
            for i, embedding in enumerate(embeddings):
                chunk_id = self.next_chunk_id
                temp_chunk_to_doc[chunk_id] = doc_id
                temp_documents[doc_id]["chunk_ids"].append(chunk_id)
                
                self.index.add(np.array([embedding]))
                self.next_chunk_id += 1
        
        self.chunk_to_doc = temp_chunk_to_doc
        self.documents = temp_documents
    
    def _save_store(self):
        """Save vector store to disk"""
        try:
            faiss.write_index(self.index, self.index_path)
            with open(self.metadata_path, 'wb') as f:
                pickle.dump({
                    'documents': self.documents,
                    'chunk_to_doc': self.chunk_to_doc,
                    'next_chunk_id': self.next_chunk_id
                }, f)
        except Exception as e:
            print(f"Error saving vector store: {e}")
