import time
from typing import Dict, List
from collections import deque
import statistics

class MetricsService:
    def __init__(self):
        self.query_latencies = deque(maxlen=100)  # Keep last 100 queries
        self.similarity_scores = deque(maxlen=100)  # Keep last 100 similarity scores
        self.retrieval_times = deque(maxlen=100)
        self.generation_times = deque(maxlen=100)
        self.total_queries = 0
        self.total_documents = 0
        self.total_chunks = 0
    
    def record_query(self, retrieval_time: float, generation_time: float, similarity_scores: List[float]):
        """Record metrics for a query"""
        total_latency = retrieval_time + generation_time
        self.query_latencies.append(total_latency)
        self.retrieval_times.append(retrieval_time)
        self.generation_times.append(generation_time)
        
        # Record average similarity score for this query
        if similarity_scores:
            avg_similarity = statistics.mean(similarity_scores)
            self.similarity_scores.append(avg_similarity)
        
        self.total_queries += 1
    
    def record_document_addition(self, chunk_count: int):
        """Record metrics for document addition"""
        self.total_documents += 1
        self.total_chunks += chunk_count
    
    def get_metrics(self) -> Dict:
        """Get current metrics"""
        return {
            "total_queries": self.total_queries,
            "total_documents": self.total_documents,
            "total_chunks": self.total_chunks,
            "avg_query_latency": statistics.mean(self.query_latencies) if self.query_latencies else 0,
            "avg_retrieval_time": statistics.mean(self.retrieval_times) if self.retrieval_times else 0,
            "avg_generation_time": statistics.mean(self.generation_times) if self.generation_times else 0,
            "avg_similarity_score": statistics.mean(self.similarity_scores) if self.similarity_scores else 0,
            "p95_query_latency": statistics.quantiles(self.query_latencies, n=20)[18] if len(self.query_latencies) >= 20 else 0,
            "recent_queries": list(self.query_latencies)[-10:],  # Last 10 query latencies
            "recent_similarities": list(self.similarity_scores)[-10:]  # Last 10 similarity scores
        }
    
    def reset_metrics(self):
        """Reset all metrics"""
        self.query_latencies.clear()
        self.similarity_scores.clear()
        self.retrieval_times.clear()
        self.generation_times.clear()
        self.total_queries = 0
        self.total_documents = 0
        self.total_chunks = 0
