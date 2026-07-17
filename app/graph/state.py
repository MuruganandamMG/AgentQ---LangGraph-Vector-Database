from typing import TypedDict, List, Dict, Any, Annotated
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    session_id: str
    plan: List[Dict[str, Any]]
    current_step_index: int
    relevant_memories: str
    retry_count: int
    final_answer: str
    intent: str
