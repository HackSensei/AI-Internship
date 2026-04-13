import time
from typing import List, Tuple

class LLMService:
    def __init__(self):
        # Completely free - no external dependencies
        pass
    
    def generate_answer(self, question: str, context_chunks: List[str]) -> Tuple[str, float]:
        """Generate answer using simple keyword matching - completely free"""
        start_time = time.time()
        
        print("💭 Generating answer using free keyword matching...")
        
        if not context_chunks:
            answer = "I don't have any relevant information to answer your question."
            generation_time = time.time() - start_time
            return answer, generation_time
        
        # Simple keyword-based answer generation
        question_words = set(question.lower().split())
        best_chunk = ""
        best_score = 0
        
        for chunk in context_chunks:
            chunk = chunk if isinstance(chunk, str) else str(chunk.get('chunk', ''))
            chunk_lower = chunk.lower()
            
            # Count matching words
            matches = sum(1 for word in question_words if word in chunk_lower)
            score = matches / len(question_words) if question_words else 0
            
            if score > best_score:
                best_score = score
                best_chunk = chunk
        
        if best_score > 0.3:
            answer = f"Based on the documents, here's what I found:\n\n{best_chunk[:500]}..."
        else:
            answer = "I found some information in the documents, but I need more specific context to provide a complete answer. Try rephrasing your question."
        
        generation_time = time.time() - start_time
        return answer, generation_time
    
    def calculate_confidence(self, context_chunks: List[str], answer: str) -> float:
        """Calculate confidence score based on context relevance and answer quality"""
        if not context_chunks:
            return 0.0
        
        # Simple confidence calculation based on context length and answer specificity
        context_length = sum(len(chunk) for chunk in context_chunks)
        answer_length = len(answer)
        
        # Base confidence on having sufficient context
        base_confidence = min(0.7, context_length / 5000)
        
        # Boost confidence if answer is specific enough
        if answer_length > 50:
            specificity_bonus = min(0.3, answer_length / 500)
        else:
            specificity_bonus = 0.1
        
        confidence = base_confidence + specificity_bonus
        return min(confidence, 1.0)
