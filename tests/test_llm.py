import pytest
from unittest.mock import MagicMock, patch
from app.llm.qwen_client import QwenChatModel
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage

@pytest.fixture
def mock_qwen_chat_model():
    """Returns a QwenChatModel instance with mocked HuggingFace tokenizer and model."""
    with patch("app.llm.qwen_client.AutoTokenizer.from_pretrained") as mock_tok_init, \
         patch("app.llm.qwen_client.AutoModelForCausalLM.from_pretrained") as mock_mod_init:
        
        # Setup mocks
        mock_tok = MagicMock()
        mock_mod = MagicMock()
        mock_tok_init.return_value = mock_tok
        mock_mod_init.return_value = mock_mod
        
        # Instantiate model
        model = QwenChatModel(model_path="dummy_path", device="cpu")
        return model

def test_parse_thinking_and_content(mock_qwen_chat_model):
    model = mock_qwen_chat_model
    
    # Test case 1: Response with thinking block
    raw_response = "<think>I need to run the calculator tool first.</think> The result is 42."
    reasoning, clean_content = model._parse_thinking_and_content(raw_response)
    assert reasoning == "I need to run the calculator tool first."
    assert clean_content == "The result is 42."

    # Test case 2: Response without thinking block
    raw_response_2 = "Simple message response."
    reasoning_2, clean_content_2 = model._parse_thinking_and_content(raw_response_2)
    assert reasoning_2 == ""
    assert clean_content_2 == "Simple message response."

def test_parse_tool_calls(mock_qwen_chat_model):
    model = mock_qwen_chat_model
    
    # Test case 1: Standard XML tags tool call
    tool_text = "<tool_call>\n{\"name\": \"calculator_tool\", \"arguments\": {\"expression\": \"12 * 12\"}}\n</tool_call>"
    calls = model._parse_tool_calls(tool_text)
    assert len(calls) == 1
    assert calls[0]["name"] == "calculator_tool"
    assert calls[0]["args"] == {"expression": "12 * 12"}

    # Test case 2: Markdown JSON code block fallback
    markdown_text = "Let's call the Python tool:\n```json\n{\n  \"name\": \"python_exec_tool\",\n  \"args\": {\"code\": \"print('hello')\"}\n}\n```"
    calls_md = model._parse_tool_calls(markdown_text)
    assert len(calls_md) == 1
    assert calls_md[0]["name"] == "python_exec_tool"
    assert calls_md[0]["args"] == {"code": "print('hello')"}

def test_convert_messages_to_dicts(mock_qwen_chat_model):
    model = mock_qwen_chat_model
    
    messages = [
        SystemMessage(content="System prompt"),
        HumanMessage(content="Hello"),
        AIMessage(
            content="Plan is done.", 
            additional_kwargs={"reasoning_content": "Thinking trace"},
            tool_calls=[{"name": "calculator_tool", "args": {"expression": "2+2"}, "id": "call_1"}]
        ),
        ToolMessage(content="4", name="calculator_tool", tool_call_id="call_1")
    ]
    
    converted = model._convert_messages_to_dicts(messages)
    assert len(converted) == 4
    assert converted[0] == {"role": "system", "content": "System prompt"}
    assert converted[1] == {"role": "user", "content": "Hello"}
    assert converted[2]["role"] == "assistant"
    assert converted[2]["content"] == "Plan is done."
    assert converted[2]["reasoning_content"] == "Thinking trace"
    assert len(converted[2]["tool_calls"]) == 1
    assert converted[2]["tool_calls"][0]["function"]["name"] == "calculator_tool"
    assert converted[2]["tool_calls"][0]["function"]["arguments"] == {"expression": "2+2"}
    assert converted[3] == {"role": "tool", "name": "calculator_tool", "content": "4"}
