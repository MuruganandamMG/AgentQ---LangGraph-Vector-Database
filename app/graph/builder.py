from langgraph.graph import StateGraph, START, END
from app.graph.state import AgentState
from app.graph.nodes import (
    execution_router_node,
    direct_response_node,
    tool_execution_node,
    retrieve_memory_node,
    planning_node,
    execution_node,
    review_node,
    synthesize_answer_node,
    memory_writer_node
)
from app.utils import logger

def route_start(state: AgentState) -> str:
    """Routes initial node based on execution mode intent."""
    intent = state.get("intent", "workflow")
    
    if intent == "chat":
        logger.info("Routing to CHAT mode (direct response).")
        return "direct_response"
    elif intent == "tool":
        logger.info("Routing to TOOL mode (single tool execution).")
        return "tool_execution"
        
    logger.info("Routing to WORKFLOW mode (planning and execution).")
    return "retrieve"

def route_after_review(state: AgentState) -> str:
    """Routes execution based on review status and step index."""
    plan = state.get("plan", [])
    current_idx = state.get("current_step_index", 0)
    
    if current_idx < len(plan):
        logger.info(f"Routing to next step execution ({current_idx + 1}/{len(plan)})")
        return "execute"
    else:
        logger.info("All plan steps executed. Routing to final synthesis.")
        return "synthesize"

def build_graph():
    """Assembles and compiles the LangGraph AgentQ state workflow."""
    logger.info("Building AgentQ LangGraph workflow graph...")
    
    # Initialize graph state
    workflow = StateGraph(AgentState)
    
    # Register graph nodes
    workflow.add_node("execution_router", execution_router_node)
    workflow.add_node("direct_response", direct_response_node)
    workflow.add_node("tool_execution", tool_execution_node)
    workflow.add_node("retrieve_memory", retrieve_memory_node)
    workflow.add_node("planning", planning_node)
    workflow.add_node("execution", execution_node)
    workflow.add_node("review", review_node)
    workflow.add_node("synthesize_answer", synthesize_answer_node)
    workflow.add_node("memory_writer", memory_writer_node)
    
    # Set static execution paths
    workflow.add_edge(START, "execution_router")
    
    workflow.add_conditional_edges(
        "execution_router",
        route_start,
        {
            "direct_response": "direct_response",
            "tool_execution": "tool_execution",
            "retrieve": "retrieve_memory"
        }
    )
    
    # CHAT Mode
    workflow.add_edge("direct_response", "memory_writer")
    
    # TOOL Mode
    workflow.add_edge("tool_execution", "synthesize_answer")
    
    # WORKFLOW Mode
    workflow.add_edge("retrieve_memory", "planning")
    workflow.add_edge("planning", "execution")
    workflow.add_edge("execution", "review")
    
    workflow.add_conditional_edges(
        "review",
        route_after_review,
        {
            "execute": "execution",
            "synthesize": "synthesize_answer"
        }
    )
    
    # Closing edges
    workflow.add_edge("synthesize_answer", "memory_writer")
    workflow.add_edge("memory_writer", END)
    
    compiled = workflow.compile()
    logger.info("LangGraph workflow compiled successfully.")
    return compiled

