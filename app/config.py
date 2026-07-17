import os
import torch
from pathlib import Path
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # Base paths
    WORKSPACE_DIR: Path = Path("d:/AI/Models").resolve()
    
    # Model configuration
    MODEL_PATH: str = str(WORKSPACE_DIR / "Qwen3-0.6B")
    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Vector store (ChromaDB) configuration
    CHROMA_DB_DIR: str = str(WORKSPACE_DIR / "chroma_db")
    EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
    
    # SQLite configuration
    SQLITE_DB_PATH: str = str(WORKSPACE_DIR / "memory.db")
    
    # Logs and traces
    LOG_DIR: str = str(WORKSPACE_DIR / "logs")
    LOG_LEVEL: str = "DEBUG"
    CONSOLE_LOG_LEVEL: str = "WARNING"
    
    class Config:
        env_prefix = "AGENTQ_"
        case_sensitive = True

settings = Settings()
