import chromadb
from typing import List, Dict, Any, Optional
from app.config import settings
from app.memory.embeddings import get_embeddings
from app.utils import logger

class ChromaStore:
    def __init__(self, persist_dir: str = None, embeddings = None):
        self.persist_dir = persist_dir or settings.CHROMA_DB_DIR
        self.embeddings = embeddings or get_embeddings()
        self.client = chromadb.PersistentClient(path=self.persist_dir)
        self.collection_name = "agentq_memories"
        self.collection = self.client.get_or_create_collection(self.collection_name)
        logger.info(f"ChromaDB persistent client loaded at {self.persist_dir}.")

    def add_memory(self, doc_id: str, document: str, metadata: Dict[str, Any]):
        """Adds a text memory document to vector store with metadata."""
        try:
            embedding = self.embeddings.embed_query(document)
            self.collection.add(
                ids=[doc_id],
                embeddings=[embedding],
                metadatas=[metadata],
                documents=[document]
            )
            logger.debug(f"Memory {doc_id} successfully indexed in ChromaDB.")
        except Exception as e:
            logger.error(f"Error adding memory to ChromaDB: {e}")

    def query_memories(self, query_text: str, k: int = 3) -> List[Dict[str, Any]]:
        """Queries vector database for top-k similar memory logs."""
        try:
            # Check size of collection
            count = self.collection.count()
            if count == 0:
                return []
            
            actual_k = min(k, count)
            query_emb = self.embeddings.embed_query(query_text)
            results = self.collection.query(
                query_embeddings=[query_emb],
                n_results=actual_k
            )
            
            memories = []
            if results and 'documents' in results and results['documents']:
                docs = results['documents'][0]
                metas = results['metadatas'][0] if 'metadatas' in results and results['metadatas'] else [{}] * len(docs)
                ids = results['ids'][0]
                distances = results['distances'][0] if 'distances' in results and results['distances'] else [0.0] * len(docs)
                
                for idx in range(len(docs)):
                    memories.append({
                        "id": ids[idx],
                        "document": docs[idx],
                        "metadata": metas[idx],
                        "distance": distances[idx]
                    })
            return memories
        except Exception as e:
            logger.error(f"Error querying ChromaDB: {e}")
            return []

    def clear_all(self):
        """Resets collection."""
        try:
            self.client.delete_collection(self.collection_name)
            self.collection = self.client.get_or_create_collection(self.collection_name)
            logger.info("ChromaDB vector store cleared.")
        except Exception as e:
            logger.error(f"Error deleting ChromaDB collection: {e}")
