import os
import shutil
import pytest
import asyncio
import gc
import time
from pathlib import Path
from app.memory.sqlite_store import SQLiteStore
from app.memory.chroma_store import ChromaStore
from app.memory.embeddings import LocalSentenceTransformerEmbeddings

# Test directory setup
TEST_DB_DIR = Path("d:/AI/Models/tests/temp_db")

@pytest.fixture(scope="module", autouse=True)
def setup_test_env():
    TEST_DB_DIR.mkdir(parents=True, exist_ok=True)
    yield
    # Force close file handles by running garbage collection and waiting
    gc.collect()
    time.sleep(0.5)
    if TEST_DB_DIR.exists():
        try:
            shutil.rmtree(TEST_DB_DIR)
        except PermissionError:
            pass

@pytest.mark.asyncio
async def test_sqlite_store():
    db_path = str(TEST_DB_DIR / "test_memory.db")
    store = SQLiteStore(db_path=db_path)
    
    # Test Create Session
    session_id = "test_sess_123"
    await store.create_session(session_id, "test user query")
    
    # Test Save Plan
    plan = [{"description": "Step 1", "status": "pending", "output": ""}]
    await store.save_plan(session_id, plan)
    fetched_plan = await store.get_plan(session_id)
    assert fetched_plan == plan
    
    # Test Add Message
    await store.add_message(session_id, "user", "Hello assistant")
    await store.add_message(session_id, "assistant", "Hello user", "I am thinking about a response.")
    
    msgs = await store.get_session_messages(session_id)
    assert len(msgs) == 2
    assert msgs[0]["role"] == "user"
    assert msgs[1]["role"] == "assistant"
    assert msgs[1]["reasoning_content"] == "I am thinking about a response."
    
    # Test update session answer
    await store.update_session_answer(session_id, "final answer text")
    
    # Test clear
    await store.clear_all()
    msgs_after = await store.get_session_messages(session_id)
    assert len(msgs_after) == 0

def test_chroma_store():
    # Setup test persistent directory
    chroma_dir = str(TEST_DB_DIR / "test_chroma")
    
    # Use fake embeddings or small local sentence transformer
    # Since downloading model takes time, let's instantiate the chroma client and mock embeddings
    class MockEmbeddings:
        def embed_query(self, text: str):
            # Return dummy 384-dimensional vector matching bge-small-en-v1.5
            return [0.1] * 384
            
    store = ChromaStore(persist_dir=chroma_dir, embeddings=MockEmbeddings())
    
    # Test adding memory
    doc_id = "mem_test_1"
    doc_text = "Python execution tool output was successful."
    metadata = {"session_id": "test_sess_123"}
    
    store.add_memory(doc_id, doc_text, metadata)
    
    # Test querying memory
    results = store.query_memories("python", k=1)
    assert len(results) == 1
    assert results[0]["id"] == doc_id
    assert results[0]["document"] == doc_text
    assert results[0]["metadata"]["session_id"] == "test_sess_123"
    
    # Test clear
    store.clear_all()
    assert len(store.query_memories("python", k=1)) == 0
