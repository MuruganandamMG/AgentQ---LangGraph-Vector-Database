from app.memory.chroma_store import ChromaStore
from app.utils import logger

class HybridRetriever:
    def __init__(self, chroma_store: ChromaStore = None):
        self.chroma_store = chroma_store or ChromaStore()

    def retrieve_context(self, query: str, k: int = 3, max_distance: float = 1.0) -> str:
        """Retrieves and formats semantic context for the prompt, filtering out irrelevant memories."""
        try:
            memories = self.chroma_store.query_memories(query, k=k)
            if not memories:
                return "No previous relevant memories found."
                
            context_parts = []
            for i, mem in enumerate(memories):
                distance = mem.get("distance", 0.0)
                # Skip memories that are not semantically close enough
                if distance > max_distance:
                    logger.debug(f"Skipped memory {mem['id']} due to high distance score ({distance:.2f} > {max_distance})")
                    continue
                    
                doc = mem["document"]
                meta = mem.get("metadata", {})
                source = meta.get("session_id", "unknown")
                context_parts.append(f"Memory {i+1} [Session: {source}, Relevance: {1.0 - distance/2:.2f}]:\n{doc}")
                
            if not context_parts:
                return "No previous relevant memories found."
                
            return "\n\n".join(context_parts)
        except Exception as e:
            logger.error(f"Error in HybridRetriever: {e}")
            return "No previous relevant memories found due to a retriever error."
