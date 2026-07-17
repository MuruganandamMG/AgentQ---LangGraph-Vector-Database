import re
from typing import Dict, Any, List
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from app.graph.state import AgentState
from app.llm.qwen_client import get_llm
from app.memory.sqlite_store import SQLiteStore
from app.memory.chroma_store import ChromaStore
from app.memory.retriever import HybridRetriever
from app.memory.summarizer import ConversationSummarizer
from app.tools.registry import registry
from app.utils import logger

# Import tool definitions to ensure registration decorator executes
import app.tools.definitions  # Auto-registers standard tools
import app.tools.knowledge_tools  # Auto-registers knowledge tools

async def execution_router_node(state: AgentState) -> Dict[str, Any]:
    """Analyzes the user query to classify execution mode: CHAT, TOOL, or WORKFLOW."""
    logger.info("Entering execution router node...")
    
    user_query = ""
    for msg in state["messages"]:
        if isinstance(msg, HumanMessage):
            user_query = msg.content.strip()
            break
            
    # Fast-path heuristic for basic chat to avoid double LLM latency
    conversational_keywords = ["hi", "hello", "hey", "sup", "greetings", "howdy", "what's up", "hey there", "hola", "how are you", "who are you", "what can you do", "hah", "haha", "nothing", "thanks", "thank you"]
    clean_query = user_query.lower()
    
    # If the query is very short and matches conversational keywords, route to CHAT immediately
    if len(clean_query.split()) <= 6 and any(clean_query == kw or clean_query.startswith(kw + " ") or clean_query.endswith(" " + kw) or clean_query == kw + "!" for kw in conversational_keywords):
        logger.info("Fast-path conversational intent detected.")
        return {"intent": "chat"}
        
    # Use LLM to classify the query as requested by the plan
    system_prompt = (
        "You are the Execution Router for AgentQ. Classify the user query into exactly one of three modes:\n"
        "1. CHAT: Greetings, explanations, opinions, casual chat, emotional support.\n"
        "2. TOOL: Single-step actions where one tool is sufficient (e.g. read file, calculate, search web).\n"
        "3. WORKFLOW: Complex, multi-step tasks requiring planning and verification (e.g. building an API, full project creation).\n\n"
        "Respond ONLY with the mode name: CHAT, TOOL, or WORKFLOW."
    )
    
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"User Query: {user_query}")
    ]
    
    try:
        llm = get_llm()
        response = llm.invoke(messages)
        decision = response.content.strip().upper()
        
        if "WORKFLOW" in decision:
            intent = "workflow"
        elif "TOOL" in decision:
            intent = "tool"
        else:
            intent = "chat"
    except Exception as e:
        logger.error(f"Error in execution router: {e}")
        intent = "workflow" # Safe fallback
        
    logger.info(f"Execution router classified intent as: {intent.upper()}")
    return {"intent": intent}

async def direct_response_node(state: AgentState) -> Dict[str, Any]:
    """Provides a natural LLM response directly for conversational queries, bypassing tools and planning."""
    logger.info("Entering direct response node...")
    
    user_query = ""
    for msg in state["messages"]:
        if isinstance(msg, HumanMessage):
            user_query = msg.content
            break
            
    system_prompt = (
        "You are AgentQ, a helpful and highly capable local AI assistant powered by the Qwen language model. "
        "You can answer questions, execute code, perform calculations, and help with tasks on the user's computer. "
        "Respond naturally and conversationally to the user."
    )
    
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_query)
    ]
    
    llm = get_llm()
    
    from app.utils import console
    console.print("[bold cyan]AgentQ:[/bold cyan] ", end="")
    
    full_response = ""
    in_think = False
    buffer = ""
    
    for chunk in llm.stream(messages):
        content = chunk.content
        if content:
            buffer += content
            full_response += content
            
            if not in_think:
                if "<think>" in buffer:
                    parts = buffer.split("<think>", 1)
                    if parts[0]:
                        console.print(parts[0], end="")
                    buffer = "<think>" + parts[1]
                    in_think = True
                else:
                    if "<" in buffer:
                        idx = buffer.rfind("<")
                        if idx > 0:
                            console.print(buffer[:idx], end="")
                            buffer = buffer[idx:]
                    else:
                        console.print(buffer, end="")
                        buffer = ""
            
            if in_think:
                if "</think>" in buffer:
                    parts = buffer.split("</think>", 1)
                    buffer = parts[1].lstrip()
                    in_think = False
                    
    if buffer and not in_think:
        console.print(buffer, end="")
            
    console.print("\n")
    logger.info("Direct conversational response synthesized.")
    
    from langchain_core.messages import AIMessage
    response = AIMessage(content=full_response)
    
    return {
        "final_answer": response.content,
        "messages": [response]
    }

async def tool_execution_node(state: AgentState) -> Dict[str, Any]:
    """Executes a single tool directly without planning, for simple TOOL tasks."""
    logger.info("Entering single tool execution node...")
    
    user_query = ""
    for msg in state["messages"]:
        if isinstance(msg, HumanMessage):
            user_query = msg.content
            break
            
    system_prompt = (
        "You are an AI Tool Executor. Choose and execute the appropriate tool to solve the user's task. "
        "Do not explain your reasoning, just call the single best tool."
    )
    
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_query)
    ]
    
    llm = get_llm()
    tool_defs = registry.get_tool_definitions()
    
    response = llm.invoke(messages, tools=tool_defs)
    
    tool_results = []
    if response.tool_calls:
        logger.info(f"Tool execution generated tool calls: {response.tool_calls}")
        for tc in response.tool_calls:
            tool_name = tc["name"]
            tool_args = tc["args"]
            tool_inst = registry.get_tool(tool_name)
            if tool_inst:
                try:
                    logger.info(f"Invoking tool {tool_name}")
                    result = tool_inst.invoke(tool_args)
                    tool_results.append(f"Tool '{tool_name}' Result:\n{result}")
                except Exception as e:
                    tool_results.append(f"Tool '{tool_name}' returned an error: {e}")
            else:
                tool_results.append(f"Error: Tool '{tool_name}' not found.")
                
    step_output = "\n\n".join(tool_results) if tool_results else response.content
    
    # We create a dummy single-step plan to pass into synthesize_answer_node
    plan_steps = [{
        "description": f"Execute tool for query: {user_query}",
        "status": "completed",
        "output": step_output
    }]
    
    return {
        "messages": [response],
        "plan": plan_steps,
        "current_step_index": 1
    }

async def retrieve_memory_node(state: AgentState) -> Dict[str, Any]:
    """Retrieves relevant semantic memories based on the initial query."""
    logger.info("Entering memory retrieval node...")
    
    # The first human message is the initial user query
    user_query = ""
    for msg in state["messages"]:
        if isinstance(msg, HumanMessage):
            user_query = msg.content
            break
            
    if not user_query:
        logger.warning("No human query found in messages; skipping semantic memory.")
        return {"relevant_memories": "No query found."}
        
    retriever = HybridRetriever()
    memories = retriever.retrieve_context(user_query, k=3)
    logger.info(f"Retrieved memories:\n{memories}")
    
    return {"relevant_memories": memories}

async def planning_node(state: AgentState) -> Dict[str, Any]:
    """Generates a step-by-step execution plan based on query and memories."""
    logger.info("Entering planning node...")
    
    # Extract query
    user_query = ""
    for msg in state["messages"]:
        if isinstance(msg, HumanMessage):
            user_query = msg.content
            break
            
    memories = state.get("relevant_memories", "")
    
    system_prompt = (
        "You are an AI Planner. Your job is to create a step-by-step execution plan to solve the user's task. "
        "Formulate a plan consisting of discrete, actionable steps. "
        "Keep the plan simple and direct. For each step, explain briefly what needs to be done. "
        "Format the plan as a bulleted list starting with '- '.\n"
        "CRITICAL: Do not copy the text of the Past Memories or Retrieved Context. "
        "Only generate new actionable execution steps for the current User Task."
    )
    
    user_prompt = f"User Task: {user_query}\n\n"
    if memories and "No previous relevant memories" not in memories:
        user_prompt += f"Relevant Context/Past Memories:\n<memories>\n{memories}\n</memories>\n\n"
    user_prompt += "Generate the plan:"
    
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ]
    
    llm = get_llm()
    response = llm.invoke(messages)
    logger.info(f"Planner response:\n{response.content}")
    
    # Parse the plan response into structure
    lines = response.content.split("\n")
    plan_steps = []
    for line in lines:
        line = line.strip()
        # Parse typical bullet items
        if line.startswith("-") or line.startswith("*") or (line and line[0].isdigit() and len(line) > 1 and line[1] in [".", ")"]):
            clean_step = re.sub(r"^[-*\d.)\s]+", "", line).strip()
            if clean_step:
                plan_steps.append({"description": clean_step, "status": "pending", "output": ""})
                
    if not plan_steps:
        # Fallback if no bullets generated
        logger.warning("No bullets generated by planner LLM; splitting response lines.")
        raw_content = response.content.strip()
        if raw_content:
            plan_steps = [{"description": raw_content, "status": "pending", "output": ""}]
        else:
            plan_steps = [{"description": f"Solve the task: {user_query}", "status": "pending", "output": ""}]
            
    logger.info(f"Parsed plan: {plan_steps}")
    
    # Write session to sqlite immediately
    sqlite_store = SQLiteStore()
    await sqlite_store.create_session(state["session_id"], user_query)
    await sqlite_store.save_plan(state["session_id"], plan_steps)
    
    return {
        "plan": plan_steps,
        "current_step_index": 0,
        "retry_count": 0,
        "messages": [response]
    }

async def execution_node(state: AgentState) -> Dict[str, Any]:
    """Executes the current pending step using available tools or direct reasoning."""
    current_idx = state["current_step_index"]
    plan = state["plan"]
    step = plan[current_idx]
    
    logger.info(f"Entering execution node for step {current_idx+1}/{len(plan)}: '{step['description']}'")
    
    system_prompt = (
        "You are an AI Executor. Your task is to execute the active step of a plan. "
        "You can call tools to execute computations, read/write files, or run Python code. "
        "If you can solve the step directly without calling any tools, explain the answer and output it. "
        "Make sure to report all outputs clearly."
    )
    
    user_prompt = (
        f"Active Step to Execute: {step['description']}\n\n"
        f"Plan Progress and Logs:\n"
    )
    # Inject previous steps output for contextual awareness
    for i in range(current_idx):
        user_prompt += f"- Step {i+1} ({plan[i]['description']}): {plan[i]['output']}\n"
        
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ]
    
    llm = get_llm()
    tool_defs = registry.get_tool_definitions()
    
    response = llm.invoke(messages, tools=tool_defs)
    logger.info(f"Executor raw response: {response.content}")
    
    # Handle tool calls if generated
    if response.tool_calls:
        logger.info(f"Executor generated tool calls: {response.tool_calls}")
        tool_results = []
        for tc in response.tool_calls:
            tool_name = tc["name"]
            tool_args = tc["args"]
            tool_inst = registry.get_tool(tool_name)
            if tool_inst:
                try:
                    logger.info(f"Invoking tool {tool_name} with args {tool_args}")
                    result = tool_inst.invoke(tool_args)
                    tool_results.append(f"Tool '{tool_name}' Result:\n{result}")
                except Exception as e:
                    tool_results.append(f"Tool '{tool_name}' returned an error: {e}")
            else:
                tool_results.append(f"Error: Tool '{tool_name}' not found in registry.")
        step_output = "\n\n".join(tool_results)
    else:
        # Standard reasoning output
        step_output = response.content
        
    # Update active step in state
    updated_plan = list(plan)
    updated_plan[current_idx]["output"] = step_output
    
    return {
        "messages": [response],
        "plan": updated_plan
    }

async def review_node(state: AgentState) -> Dict[str, Any]:
    """Reviews active step execution output and determines if it succeeded or needs retry."""
    current_idx = state["current_step_index"]
    plan = state["plan"]
    step = plan[current_idx]
    
    logger.info(f"Entering review node for step {current_idx+1}: '{step['description']}'")
    
    review_prompt = (
        f"You are a strict task review assistant.\n"
        f"Task Description: {step['description']}\n"
        f"Execution Output: {step['output']}\n\n"
        f"Evaluate the execution output. Is the task solved successfully? "
        f"If there is a traceback error, missing result, or incomplete explanation, respond with 'RETRY'. "
        f"If the task is resolved correctly, respond with 'SUCCESS'.\n"
        f"Output ONLY either SUCCESS or RETRY (no extra words)."
    )
    
    messages = [
        SystemMessage(content="You are a strict execution reviewer. Respond only with SUCCESS or RETRY."),
        HumanMessage(content=review_prompt)
    ]
    
    llm = get_llm()
    response = llm.invoke(messages)
    decision = response.content.strip().upper()
    logger.info(f"Reviewer decision: {decision}")
    
    updated_plan = list(plan)
    if "SUCCESS" in decision:
        updated_plan[current_idx]["status"] = "completed"
        return {
            "plan": updated_plan,
            "current_step_index": current_idx + 1,
            "retry_count": 0,
            "messages": [response]
        }
    else:
        retry = state.get("retry_count", 0) + 1
        logger.warning(f"Step '{step['description']}' marked for retry ({retry}/3)")
        if retry >= 3:
            logger.error("Max retries exceeded. Marking step as failed and proceeding.")
            updated_plan[current_idx]["status"] = "failed"
            return {
                "plan": updated_plan,
                "current_step_index": current_idx + 1,
                "retry_count": 0,
                "messages": [response]
            }
        else:
            return {
                "retry_count": retry,
                "messages": [response]
            }

async def synthesize_answer_node(state: AgentState) -> Dict[str, Any]:
    """Synthesizes final comprehensive answer from executed plan trace."""
    logger.info("Entering synthesize answer node...")
    
    plan = state.get("plan", [])
    user_query = ""
    for msg in state["messages"]:
        if isinstance(msg, HumanMessage):
            user_query = msg.content
            break
            
    intent = state.get("intent", "workflow")
    if intent == "chat" and state.get("final_answer"):
        return {} # Keep the direct response from direct_response_node
        
    summary_prompt = (
        f"Synthesize a final, complete, and helpful response for the user's initial query: '{user_query}'.\n\n"
        f"Here is the execution trace of the plan:\n"
    )
    for i, step in enumerate(plan):
        summary_prompt += f"Step {i+1} [{step['status']}]: {step['description']}\nOutput: {step['output']}\n\n"
        
    summary_prompt += "Formulate the final response. Keep it clean and readable. Make sure to list any files modified or created."
    
    messages = [
        SystemMessage(content="You are a helpful assistant. Provide a final compiled response from the given step traces."),
        HumanMessage(content=summary_prompt)
    ]
    
    llm = get_llm()
    response = llm.invoke(messages)
    logger.info("Final answer synthesized.")
    
    return {
        "final_answer": response.content,
        "messages": [response]
    }

async def memory_writer_node(state: AgentState) -> Dict[str, Any]:
    """Stores full details in sqlite database and indexes conversation summary in ChromaDB."""
    logger.info("Entering memory writer node...")
    
    session_id = state["session_id"]
    final_ans = state.get("final_answer", "")
    plan = state.get("plan", [])
    
    # Grab initial query
    user_query = ""
    for msg in state["messages"]:
        if isinstance(msg, HumanMessage):
            user_query = msg.content
            break
            
    sqlite_store = SQLiteStore()
    chroma_store = ChromaStore()
    
    # 1. Update session final answer in SQL
    await sqlite_store.update_session_answer(session_id, final_ans)
    
    # 2. Save plan status
    await sqlite_store.save_plan(session_id, plan)
    
    # 3. Store conversation messages
    for msg in state["messages"]:
        role = "user"
        if isinstance(msg, AIMessage):
            role = "assistant"
        elif isinstance(msg, SystemMessage):
            role = "system"
        elif isinstance(msg, ToolMessage):
            role = "tool"
            
        reasoning = msg.additional_kwargs.get("reasoning_content", "") if hasattr(msg, "additional_kwargs") else ""
        await sqlite_store.add_message(session_id, role, msg.content, reasoning_content=reasoning)
        
    # Skip semantic embedding and ChromaDB storage if it's just casual conversation
    intent = state.get("intent", "task")
    if intent == "chat":
        logger.info(f"Skipping ChromaDB memory injection for CHAT session {session_id}.")
        return {}
        
    # 4. Generate summary and write to ChromaDB
    llm = get_llm()
    summarizer = ConversationSummarizer(llm=llm)
    
    msgs_dict_list = []
    for msg in state["messages"]:
        role = "user"
        if isinstance(msg, AIMessage):
            role = "assistant"
        elif isinstance(msg, SystemMessage):
            role = "system"
        elif isinstance(msg, ToolMessage):
            role = "tool"
        msgs_dict_list.append({"role": role, "content": msg.content})
        
    summary_raw = summarizer.summarize_conversation(user_query, msgs_dict_list, final_ans)
    
    # Parse Importance Score
    score = 0.5
    summary = summary_raw
    score_match = re.search(r"Importance Score:\s*([0-9.]+)", summary_raw)
    if score_match:
        try:
            score = float(score_match.group(1))
        except ValueError:
            pass
            
    if score < 0.7:
        logger.info(f"Skipping ChromaDB memory injection. Importance score {score} is below threshold (0.7).")
        return {}
        
    # Add to ChromaDB
    chroma_store.add_memory(
        doc_id=session_id,
        document=summary,
        metadata={"session_id": session_id, "query": user_query, "importance": score}
    )
    
    logger.info(f"Relational and semantic memory successfully populated for session {session_id} (Importance: {score}).")
    return {}
