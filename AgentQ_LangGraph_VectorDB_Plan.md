
# AgentQ - LangGraph + Vector Database Architecture Plan

## Vision

Build a production-ready **local agentic AI framework** using:

- Local LLM: Qwen3-0.6B
- Orchestration: LangGraph
- Vector Database: ChromaDB fully
- Embedding Model: BAAI/bge-small-en-v1.5 (upgradeable)
- Memory: Hybrid (Short-term + Long-term + Semantic)
- UI: None (CLI only)

---

# Core Stack

| Layer | Technology |
|--------|------------|
| Agent Framework | LangGraph |
| LLM | transformers |
| Runtime | torch + accelerate |
| Embeddings | sentence-transformers |
| Vector DB | ChromaDB |
| Metadata DB | usign vector db |
| Config | pydantic-settings |
| Logging | loguru |
| CLI | typer + rich |
| Testing | pytest |

---

# High-Level Architecture

```text
                User
                  │
                  ▼
           LangGraph Graph
                  │
    ┌─────────────┼─────────────┐
    ▼             ▼             ▼
 Manager      Planner      Memory Retriever
    │             │             │
    └─────────────┼─────────────┘
                  ▼
             Executor
                  │
          Tool Registry
                  │
     Calculator | Python | Files | Search
                  │
                  ▼
              Reviewer
                  │
          Memory Writer
                  │
        SQLite + ChromaDB
                  │
                  ▼
             Final Answer
```

---

# Project Structure

```text
AgentQ/
├── app/
│   ├── graph/
│   ├── agents/
│   ├── llm/
│   ├── memory/
│   │   ├── chroma_store.py
│   │   ├── embeddings.py
│   │   ├── retriever.py
│   │   ├── sqlite_store.py
│   │   └── summarizer.py
│   ├── tools/
│   ├── models/
│   ├── config.py
│   └── utils.py
├── chroma_db/
├── logs/
├── tests/
└── main.py
```

---

# Development Phases

## Phase 1
- uv environment
- Install dependencies
- Load local Qwen3-0.6B
- CLI chat

Deliverable: Local chatbot.

---

## Phase 2
- Create LangGraph State
- Build graph
- Define nodes and edges

Deliverable: Executable graph.

---

## Phase 3
- Tool registry
- Calculator
- Filesystem
- Python execution

Deliverable: Tool-calling agent.

---

## Phase 4
- Planner
- Executor
- Reviewer loop

Deliverable: ReAct workflow.

---

## Phase 5 — Hybrid Memory

### Short-Term
- Current conversation in graph state.

### Long-Term
- SQLite stores conversations, plans, tool traces.

### Semantic Memory
- Generate embeddings.
- Store chunks in ChromaDB.
- Retrieve top-k relevant memories before each task.

Memory flow:

```text
Conversation
      │
      ▼
 Summarize
      │
      ▼
 Embedding
      │
      ▼
 ChromaDB
      │
Similarity Search
      │
      ▼
Context for LLM
```

---

## Phase 6
- Reflection
- Retry failed plans
- Update memory

---

## Phase 7
Add tools:
- Web search
- PDF
- CSV
- Git
- OCR

---

## Phase 8
Multi-agent:
- Manager
- Planner
- Researcher
- Coder
- Reviewer

Shared memory via ChromaDB.

---

# Recommended Packages

```bash
uv add langgraph
uv add langchain-core
uv add transformers
uv add torch
uv add accelerate
uv add sentence-transformers
uv add chromadb
uv add sqlalchemy
uv add aiosqlite
uv add pydantic
uv add pydantic-settings
uv add loguru
uv add rich
uv add typer
uv add httpx
uv add duckduckgo-search
uv add python-dotenv
uv add pytest
```

---

# Why ChromaDB?

- Runs locally
- Easy persistence
- Excellent LangChain/LangGraph support
- Good for semantic memory
- Simple migration to larger vector databases later

Future upgrades:
- FAISS
- Qdrant
- Milvus
- Weaviate

---

# Final Deliverables

- [ ] Local Qwen agent
- [ ] LangGraph workflow
- [ ] Tool registry
- [ ] Planner/Executor/Reviewer
- [ ] SQLite metadata
- [ ] ChromaDB semantic memory
- [ ] Multi-agent architecture
- [ ] Production-ready CLI
