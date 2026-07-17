import re
import json
from typing import Any, List, Optional, Dict
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, AIMessage, HumanMessage, SystemMessage, ToolMessage, AIMessageChunk
from langchain_core.outputs import ChatResult, ChatGeneration, ChatGenerationChunk
from pydantic import Field, PrivateAttr
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
import torch
from threading import Thread
from app.config import settings
from app.utils import logger

class QwenChatModel(BaseChatModel):
    model_path: str = Field(default_init=True)
    device: str = Field(default="cuda")
    max_tokens: int = Field(default=1024)
    temperature: float = Field(default=0.1)
    
    # Private attributes for HuggingFace objects to bypass Pydantic validations
    _model: Any = PrivateAttr()
    _tokenizer: Any = PrivateAttr()
    
    def __init__(self, **kwargs):
        # Override default settings if they are in settings
        kwargs.setdefault("model_path", settings.MODEL_PATH)
        kwargs.setdefault("device", settings.DEVICE)
        super().__init__(**kwargs)
        
        logger.info(f"Loading local Qwen model from {self.model_path} on {self.device}")
        
        # Load tokenizer
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, 
            trust_remote_code=True
        )
        
        # Load model
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            device_map=self.device,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            trust_remote_code=True
        )
        logger.info("Local Qwen model loaded successfully.")

    def _convert_messages_to_dicts(self, messages: List[BaseMessage]) -> List[Dict[str, Any]]:
        """Converts LangChain messages to the dictionary list representation for Qwen's chat template."""
        formatted = []
        for msg in messages:
            if isinstance(msg, SystemMessage):
                formatted.append({"role": "system", "content": msg.content})
            elif isinstance(msg, HumanMessage):
                formatted.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage):
                # Check for additional reasoning content or tool calls
                item = {"role": "assistant", "content": msg.content}
                if hasattr(msg, "additional_kwargs") and "reasoning_content" in msg.additional_kwargs:
                    item["reasoning_content"] = msg.additional_kwargs["reasoning_content"]
                
                # Check for tool calls to format back to the chat template
                if msg.tool_calls:
                    item["tool_calls"] = [
                        {
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": tc["args"]
                            }
                        }
                        for tc in msg.tool_calls
                    ]
                formatted.append(item)
            elif isinstance(msg, ToolMessage):
                formatted.append({
                    "role": "tool",
                    "name": msg.name,
                    "content": msg.content
                })
            else:
                formatted.append({"role": "user", "content": msg.content})
        return formatted

    def _parse_thinking_and_content(self, text: str) -> tuple[str, str]:
        """Separates thinking/reasoning content from the actual output response."""
        reasoning = ""
        content = text
        
        # Matches <think>...</think> blocks
        think_match = re.search(r"<think>(.*?)</think>", text, re.DOTALL)
        if think_match:
            reasoning = think_match.group(1).strip()
            # Remove the think block from the content
            content = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
            
        return reasoning, content

    def _parse_tool_calls(self, text: str) -> List[Dict[str, Any]]:
        """Parses tool calls from the assistant response if Qwen prints tool_calls tags."""
        tool_calls = []
        # Match <tool_call>...</tool_call>
        pattern = r"<tool_call>\s*(.*?)\s*</tool_call>"
        matches = re.findall(pattern, text, re.DOTALL)
        
        for match in matches:
            try:
                call_data = json.loads(match.strip())
                # Normalize arguments structure
                args = call_data.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                tool_calls.append({
                    "name": call_data.get("name"),
                    "args": args,
                    "id": f"call_{id(match)}" # Auto-generate unique call ID
                })
            except Exception as e:
                logger.error(f"Failed to parse tool call from JSON: {match}. Error: {e}")
                
        # Backup: check if there are markdown JSON codeblocks representing tool calls
        if not tool_calls and "tool" in text.lower():
            # Regex to search for potential json blocks
            json_block_pattern = r"```json\s*(.*?)\s*```"
            json_matches = re.findall(json_block_pattern, text, re.DOTALL)
            for j_match in json_matches:
                try:
                    data = json.loads(j_match.strip())
                    if "name" in data and ("args" in data or "arguments" in data):
                        tool_calls.append({
                            "name": data.get("name"),
                            "args": data.get("args") or data.get("arguments"),
                            "id": f"call_{id(j_match)}"
                        })
                except:
                    pass
        return tool_calls

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs: Any,
    ) -> ChatResult:
        # Convert to dictionary structure
        formatted_msgs = self._convert_messages_to_dicts(messages)
        
        # Pull tools if available in kwargs
        tools = kwargs.get("tools")
        
        # Apply chat template
        prompt = self._tokenizer.apply_chat_template(
            formatted_msgs,
            tools=tools,
            tokenize=False,
            add_generation_prompt=True
        )
        
        inputs = self._tokenizer([prompt], return_tensors="pt").to(self.device)
        
        # Generate outputs
        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=self.max_tokens,
                temperature=self.temperature,
                do_sample=self.temperature > 0,
                pad_token_id=self._tokenizer.eos_token_id,
            )
            
        input_len = inputs.input_ids.shape[1]
        generated_tokens = outputs[0][input_len:]
        response_text = self._tokenizer.decode(generated_tokens, skip_special_tokens=True)
        
        # Clean up response stops
        if stop:
            for s in stop:
                if s in response_text:
                    response_text = response_text.split(s)[0]
                    
        # Extract thinking and clean content
        reasoning, clean_content = self._parse_thinking_and_content(response_text)
        
        # Parse tool calls
        tool_calls = self._parse_tool_calls(clean_content)
        
        # Create standard LangChain AIMessage with additional properties
        ai_message = AIMessage(
            content=clean_content,
            additional_kwargs={
                "reasoning_content": reasoning,
                "raw_response": response_text
            },
            tool_calls=tool_calls
        )
        
        generation = ChatGeneration(message=ai_message)
        return ChatResult(generations=[generation])

    def _stream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs: Any,
    ) -> Any:
        # Convert to dictionary structure
        formatted_msgs = self._convert_messages_to_dicts(messages)
        tools = kwargs.get("tools")
        
        prompt = self._tokenizer.apply_chat_template(
            formatted_msgs,
            tools=tools,
            tokenize=False,
            add_generation_prompt=True
        )
        
        inputs = self._tokenizer([prompt], return_tensors="pt").to(self.device)
        streamer = TextIteratorStreamer(self._tokenizer, skip_prompt=True, skip_special_tokens=True)
        
        generation_kwargs = dict(
            **inputs,
            streamer=streamer,
            max_new_tokens=self.max_tokens,
            temperature=self.temperature,
            do_sample=self.temperature > 0,
            pad_token_id=self._tokenizer.eos_token_id,
        )
        
        thread = Thread(target=self._model.generate, kwargs=generation_kwargs)
        thread.start()
        
        for new_text in streamer:
            if stop:
                for s in stop:
                    if s in new_text:
                        new_text = new_text.split(s)[0]
                        # We might need to stop the thread here in a more robust implementation
            
            if new_text:
                chunk = ChatGenerationChunk(message=AIMessageChunk(content=new_text))
                if run_manager:
                    run_manager.on_llm_new_token(new_text, chunk=chunk)
                yield chunk

    @property
    def _llm_type(self) -> str:
        return "qwen-local"

_llm_instance = None

def get_llm() -> QwenChatModel:
    """Lazy loads and returns the global local LLM instance."""
    global _llm_instance
    if _llm_instance is None:
        _llm_instance = QwenChatModel()
    return _llm_instance
