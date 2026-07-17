# AgentQ 🧠

AgentQ is a local-first, LLM-first agentic framework designed for speed, privacy, and intelligent routing. Built entirely around running language models locally on your GPU (specifically tailored for Qwen models), AgentQ uses a dynamic LangGraph workflow to intelligently route user queries to the most efficient execution path.

## 🌟 Key Features

* **Local-First & Private:** All LLM inference, embedding generation, and memory storage happen strictly locally. Your data never leaves your machine.
* **Intelligent Execution Router:** AgentQ doesn't waste time planning simple queries. It uses a 3-way routing system:
  * **CHAT Mode:** Fast-path heuristic and direct LLM invocation for basic conversation and greetings.
  * **TOOL Mode:** Immediate execution of a single tool for straightforward tasks (e.g., calculations, web searches) without the overhead of planning.
  * **WORKFLOW Mode:** Full autonomous planning, execution, and verification loop for complex, multi-step goals.
* **Token Streaming:** Enjoy real-time, ChatGPT-like streaming responses directly in your CLI, minimizing perceived latency.
* **Smart Memory System:** 
  * Relational storage (SQLite) for exact chat history and execution traces.
  * Semantic storage (ChromaDB) for long-term knowledge retention. 
  * **Importance Scoring:** The memory system uses an LLM-driven summarizer to score sessions (0.0 - 1.0). Only high-value insights (score > 0.7) are embedded into ChromaDB, keeping your context window pristine and free of small talk.
* **Knowledge Tools Built-in:** Includes highly capable tools out-of-the-box: Web Search, Web Page Reader, PDF Reader, and CSV Analyzer (Pandas-powered).

## 🏗️ Architecture

AgentQ's core is powered by LangGraph, routing through the following state machine:

```mermaid
graph TD
    Start([User Query]) --> Router[Execution Router]
    
    %% CHAT Mode
    Router -- "CHAT" --> ChatNode[Direct Response]
    
    %% TOOL Mode
    Router -- "TOOL" --> ToolExec[Tool Execution]
    ToolExec --> Synthesize[Synthesize Answer]
    
    %% WORKFLOW Mode
    Router -- "WORKFLOW" --> Retrieve[Retrieve Memory]
    Retrieve --> Planning[Planning Node]
    Planning --> Exec[Execution Node]
    Exec --> Review{Reviewer}
    Review -- "RETRY" --> Exec
    Review -- "SUCCESS" --> Synthesize
    
    Synthesize --> MemoryWriter[Memory Writer]
    ChatNode --> MemoryWriter
    MemoryWriter --> End([Session Complete])
```


## 🚀 Getting Started

### Prerequisites
* Python 3.10+
* `uv` package manager (recommended) or `pip`
* A CUDA-capable GPU for reasonable inference speeds

### Installation
1. Clone the repository and navigate to the project directory.
2. Install dependencies:
   ```bash
   uv venv
   uv pip install -r requirements.txt
   ```
   *(Ensure you install PyTorch with CUDA support if applicable)*

### Usage
AgentQ is operated via a rich interactive CLI powered by Typer.

Start the interactive chat interface:
```bash
uv run main.py
```
*Note: The first run will download the Qwen model weights and tokenizer from HuggingFace to your local cache.*

Start a single task directly:
```bash
uv run main.py --query "Read my dataset.csv and tell me the highest selling product."
```

Clear all local memory and vector stores:
```bash
uv run main.py clear
```

## 🛠️ Adding New Tools
Tools are registered automatically via the Tool Registry. Simply define a function with the `@tool` decorator in `app/tools/definitions.py` or `app/tools/knowledge_tools.py`, and the Agent will automatically have access to it.

```python
from app.tools.registry import tool

@tool("my_custom_tool", "Description of what this tool does.")
def my_custom_tool(arg1: str) -> str:
    """Detailed docstring for the LLM to understand usage."""
    return f"Result: {arg1}"
```

## 🧪 Testing
Run the test suite using pytest to verify graph compilation and tool mocks:
```bash
uv run python -m pytest tests/ -v
```
