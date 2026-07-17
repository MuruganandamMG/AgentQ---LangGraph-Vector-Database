from app.llm.qwen_client import QwenChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from app.utils import logger

class ConversationSummarizer:
    def __init__(self, llm: QwenChatModel = None):
        # Allow passing an existing LLM model instance to avoid loading it twice
        self.llm = llm or QwenChatModel()

    def summarize_conversation(self, query: str, messages_list: list, final_answer: str) -> str:
        """Summarizes conversation into key learnings, highlights, or facts to remember."""
        # Build a textual transcript of the conversation
        transcript_lines = []
        for msg in messages_list:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            transcript_lines.append(f"{role.capitalize()}: {content}")
            
        transcript = "\n".join(transcript_lines)
        
        prompt = (
            f"Analyze the following conversation transcript between the User and the AI Assistant. "
            f"Extract a concise summary of the key facts, solutions discovered, tools used, and lessons learned "
            f"that should be remembered for future similar tasks.\n\n"
            f"Additionally, rate the importance of storing this memory on a scale from 0.0 to 1.0, where:\n"
            f"- < 0.3: Greetings, small talk, casual conversations (Ignore)\n"
            f"- 0.3 to 0.7: Session-specific details, temporary context\n"
            f"- > 0.7: Important facts, reusable code, user preferences, or major solutions\n\n"
            f"User Query: {query}\n"
            f"Final Answer: {final_answer}\n\n"
            f"Transcript:\n{transcript}\n\n"
            f"Return the response EXACTLY in the following format:\n"
            f"Importance Score: [0.0 - 1.0]\n"
            f"Summary: [Your concise bulleted summary here]"
        )
        
        try:
            logger.info("Generating semantic memory summary using local LLM...")
            response = self.llm.invoke([
                SystemMessage(content="You are a memory writer assistant. You write concise summaries and score their long-term importance."),
                HumanMessage(content=prompt)
            ])
            summary = response.content.strip()
            logger.info("Summary generated successfully.")
            return summary
        except Exception as e:
            logger.error(f"Error during semantic memory summarization: {e}")
            # Fallback to a simple heuristic summary with default score 0.5
            return f"Importance Score: 0.5\nSummary: User solved task: '{query}'. Tools were executed. Outcome: {final_answer[:200]}"
