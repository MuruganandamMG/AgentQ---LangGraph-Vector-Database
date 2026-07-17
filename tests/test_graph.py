import pytest
from unittest.mock import patch, MagicMock
from app.graph.builder import build_graph

def test_graph_compilation():
    """Verify that the LangGraph compiles and structure contains all nodes."""
    with patch("app.llm.qwen_client.AutoTokenizer.from_pretrained"), \
         patch("app.llm.qwen_client.AutoModelForCausalLM.from_pretrained"):
         
        compiled_graph = build_graph()
        assert compiled_graph is not None
        
        # Verify node registrations
        nodes = compiled_graph.nodes
        assert "retrieve_memory" in nodes
        assert "planning" in nodes
        assert "execution" in nodes
        assert "review" in nodes
        assert "synthesize_answer" in nodes
        assert "memory_writer" in nodes
