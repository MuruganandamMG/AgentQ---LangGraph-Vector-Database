from typing import List
from langchain_core.embeddings import Embeddings
from sentence_transformers import SentenceTransformer
from app.config import settings
from app.utils import logger

class LocalSentenceTransformerEmbeddings(Embeddings):
    def __init__(self, model_name: str = None, device: str = None):
        self.model_name = model_name or settings.EMBEDDING_MODEL
        self.device = device or settings.DEVICE
        logger.info(f"Loading embedding model {self.model_name} on {self.device}")
        self.client = SentenceTransformer(self.model_name, device=self.device)
        logger.info("Embedding model loaded successfully.")
        
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of documents using local SentenceTransformer."""
        try:
            embeddings = self.client.encode(
                texts, 
                show_progress_bar=False, 
                convert_to_numpy=True,
                normalize_embeddings=True
            )
            return embeddings.tolist()
        except Exception as e:
            logger.error(f"Error embedding documents: {e}")
            raise e
        
    def embed_query(self, text: str) -> List[float]:
        """Embed a single query using local SentenceTransformer."""
        try:
            embedding = self.client.encode(
                text, 
                show_progress_bar=False, 
                convert_to_numpy=True,
                normalize_embeddings=True
            )
            return embedding.tolist()
        except Exception as e:
            logger.error(f"Error embedding query: {e}")
            raise e

_embeddings_instance = None

def get_embeddings() -> LocalSentenceTransformerEmbeddings:
    """Lazy loads and returns the global local Embeddings instance."""
    global _embeddings_instance
    if _embeddings_instance is None:
        _embeddings_instance = LocalSentenceTransformerEmbeddings()
    return _embeddings_instance
