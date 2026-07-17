from typing import Callable, Dict, List, Any, Optional
from langchain_core.tools import BaseTool, tool
from app.utils import logger

class ToolRegistry:
    def __init__(self):
        self._tools: Dict[str, BaseTool] = {}

    def register(self, func_or_tool) -> BaseTool:
        """Decorator or direct method to register a tool."""
        if isinstance(func_or_tool, BaseTool):
            self._tools[func_or_tool.name] = func_or_tool
            logger.info(f"Registered tool: {func_or_tool.name}")
            return func_or_tool
            
        # If it's a standard function, wrap it using LangChain's tool decorator
        if callable(func_or_tool):
            langchain_tool = tool(func_or_tool)
            self._tools[langchain_tool.name] = langchain_tool
            logger.info(f"Registered tool: {langchain_tool.name}")
            return langchain_tool
            
        raise ValueError("Only Callables or BaseTool instances can be registered.")

    def get_tool(self, name: str) -> Optional[BaseTool]:
        return self._tools.get(name)

    def list_tools(self) -> List[BaseTool]:
        return list(self._tools.values())

    def get_tool_definitions(self) -> List[Dict[str, Any]]:
        """Returns JSON schema definitions of tools for LLM tool calling prompts."""
        definitions = []
        for t in self.list_tools():
            definitions.append({
                "name": t.name,
                "description": t.description,
                "arguments": t.args
            })
        return definitions

# Singleton registry instance
registry = ToolRegistry()
