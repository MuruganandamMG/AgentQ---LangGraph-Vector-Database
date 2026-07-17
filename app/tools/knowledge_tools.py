import json
import subprocess
import tempfile
import sys
import os
from pathlib import Path
from langchain_core.tools import tool
from app.tools.registry import registry
from app.utils import logger
from app.config import settings

@tool
def web_search_tool(query: str, max_results: int = 5) -> str:
    """Searches the internet using DuckDuckGo and returns summaries of the top results.
    Use this to find current events, documentation, news, or general web information.
    
    Args:
        query: The search query string.
        max_results: Number of results to return (default 5).
    """
    logger.info(f"Executing web search for: '{query}'")
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
            
        if not results:
            return "No results found."
            
        formatted = []
        for i, res in enumerate(results):
            formatted.append(f"{i+1}. Title: {res.get('title')}\n   URL: {res.get('href')}\n   Snippet: {res.get('body')}")
            
        return "\n\n".join(formatted)
    except Exception as e:
        logger.error(f"Error in web search tool: {e}")
        return f"Web search failed: {e}"

@tool
def web_page_reader_tool(url: str) -> str:
    """Fetches a URL and extracts the main article title, text, and metadata.
    Use this to read the content of a specific webpage.
    
    Args:
        url: The full HTTP/HTTPS URL of the page to read.
    """
    logger.info(f"Executing web page reader for URL: {url}")
    try:
        import httpx
        from bs4 import BeautifulSoup
        from readability import Document
        
        # Fetch HTML
        with httpx.Client(follow_redirects=True, timeout=15.0) as client:
            # Mask as a normal browser to avoid simple bot blocks
            headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
            response = client.get(url, headers=headers)
            response.raise_for_status()
            html = response.text
            
        # Parse content using readability
        doc = Document(html)
        title = doc.title()
        summary_html = doc.summary()
        
        # Clean HTML tags from the readability summary
        soup = BeautifulSoup(summary_html, "html.parser")
        main_text = soup.get_text(separator="\n", strip=True)
        
        # Truncate text to avoid blowing up the context window (approx 4000 chars)
        if len(main_text) > 4000:
            main_text = main_text[:4000] + "\n...[Content truncated for length]..."
            
        result = {
            "title": title,
            "text": main_text,
            "metadata": {"url": url}
        }
        
        return json.dumps(result, indent=2)
    except Exception as e:
        logger.error(f"Error reading web page: {e}")
        return f"Failed to extract web page content: {e}"

@tool
def pdf_reader_tool(file_path: str, max_pages: int = 10) -> str:
    """Extracts text content from a PDF file located within the workspace.
    
    Args:
        file_path: Relative or absolute path to the PDF file.
        max_pages: Maximum number of pages to read (default 10).
    """
    logger.info(f"Executing PDF reader for: {file_path}")
    try:
        path = Path(file_path)
        if not path.is_absolute():
            path = Path(settings.WORKSPACE_DIR) / path
        path = path.resolve()
        
        # Security check: must be within workspace
        if not str(path).startswith(str(Path(settings.WORKSPACE_DIR).resolve())):
            return "Error: Access denied. Paths must reside within the workspace directory."
            
        if not path.exists():
            return f"Error: PDF file {file_path} does not exist."
            
        import pymupdf # PyMuPDF
        
        text_parts = []
        with pymupdf.open(path) as doc:
            num_pages = min(len(doc), max_pages)
            for i in range(num_pages):
                page = doc[i]
                text_parts.append(f"--- Page {i+1} ---\n{page.get_text().strip()}")
                
        full_text = "\n\n".join(text_parts)
        
        # Truncate if insanely large
        if len(full_text) > 5000:
            full_text = full_text[:5000] + "\n...[Content truncated for length]..."
            
        return full_text
    except Exception as e:
        logger.error(f"Error reading PDF: {e}")
        return f"Failed to extract PDF content: {e}"

@tool
def csv_analyzer_tool(file_path: str, question: str) -> str:
    """Analyzes a CSV file using pandas based on a natural language question.
    It writes a temporary python script to perform the analysis.
    
    Args:
        file_path: Relative or absolute path to the CSV file.
        question: A natural language question asking what to extract or analyze from the CSV.
    """
    logger.info(f"Executing CSV analyzer for: {file_path} with question: '{question}'")
    try:
        path = Path(file_path)
        if not path.is_absolute():
            path = Path(settings.WORKSPACE_DIR) / path
        path = path.resolve()
        
        # Security check
        if not str(path).startswith(str(Path(settings.WORKSPACE_DIR).resolve())):
            return "Error: Access denied. Paths must reside within the workspace directory."
            
        if not path.exists():
            return f"Error: CSV file {file_path} does not exist."
            
        from app.llm.qwen_client import get_llm
        from langchain_core.messages import SystemMessage, HumanMessage
        
        script_prompt = (
            f"You are a pandas data analyst. Write a python script to answer this question: '{question}'.\n"
            f"The CSV file is located at: r'{str(path)}'\n"
            f"Your script must load the CSV with pandas, print the basic info (shape, columns), "
            f"perform the necessary analysis, and print the final answer to stdout.\n"
            f"Do not output markdown code blocks, JUST the raw python code."
        )
        
        llm = get_llm()
        response = llm.invoke([HumanMessage(content=script_prompt)])
        
        code = response.content.strip()
        # Clean up markdown if the LLM leaked it
        if code.startswith("```python"): code = code[9:]
        if code.startswith("```"): code = code[3:]
        if code.endswith("```"): code = code[:-3]
        
        temp_dir = Path(settings.WORKSPACE_DIR) / "scratch"
        temp_dir.mkdir(parents=True, exist_ok=True)
        
        with tempfile.NamedTemporaryFile(suffix=".py", dir=temp_dir, delete=False, mode="w", encoding="utf-8") as temp_file:
            temp_file.write(code.strip())
            temp_file_name = temp_file.name
            
        # Run it
        result = subprocess.run([sys.executable, temp_file_name], capture_output=True, text=True, timeout=15)
        
        output = []
        if result.stdout:
            output.append(f"Analysis Output:\n{result.stdout.strip()}")
        if result.stderr:
            output.append(f"Errors:\n{result.stderr.strip()}")
            
        try:
            os.remove(temp_file_name)
        except:
            pass
            
        return "\n".join(output) if output else "Script ran but produced no output."
        
    except Exception as e:
        logger.error(f"Error in CSV analyzer: {e}")
        return f"Failed to analyze CSV: {e}"

# Register all knowledge tools
registry.register(web_search_tool)
registry.register(web_page_reader_tool)
registry.register(pdf_reader_tool)
registry.register(csv_analyzer_tool)
