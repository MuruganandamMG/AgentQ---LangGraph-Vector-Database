import subprocess
import tempfile
import os
import sys
from pathlib import Path
from langchain_core.tools import tool
from app.tools.registry import registry
from app.utils import logger
from app.config import settings

@tool
def calculator_tool(expression: str) -> str:
    """Safely evaluates basic mathematical expressions. Useful for simple arithmetic.
    
    Args:
        expression: A mathematical expression (e.g. '2 + 2' or '2**10').
    """
    # Safe eval limits
    allowed_chars = "0123456789+-*/().** "
    if not all(c in allowed_chars for c in expression):
        return "Error: Expression contains invalid characters. Only arithmetic operators are allowed."
    try:
        # Use safe globals
        result = eval(expression, {"__builtins__": None}, {})
        return str(result)
    except Exception as e:
        return f"Error evaluating expression: {e}"

@tool
def read_file_tool(file_path: str) -> str:
    """Reads the contents of a file inside the workspace.
    
    Args:
        file_path: Relative or absolute path to the file.
    """
    try:
        path = Path(file_path)
        if not path.is_absolute():
            path = Path(settings.WORKSPACE_DIR) / path
        path = path.resolve()
        
        # Security check: must be within workspace
        if not str(path).startswith(str(Path(settings.WORKSPACE_DIR).resolve())):
            return "Error: Access denied. Paths must reside within the workspace directory."
            
        if not path.exists():
            return f"Error: File {file_path} does not exist."
            
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        return f"Error reading file: {e}"

@tool
def write_file_tool(file_path: str, content: str) -> str:
    """Writes content to a file inside the workspace.
    
    Args:
        file_path: Relative or absolute path to the file.
        content: The text content to write.
    """
    try:
        path = Path(file_path)
        if not path.is_absolute():
            path = Path(settings.WORKSPACE_DIR) / path
        path = path.resolve()
        
        # Security check: must be within workspace
        if not str(path).startswith(str(Path(settings.WORKSPACE_DIR).resolve())):
            return "Error: Access denied. Paths must reside within the workspace directory."
            
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"Success: File written to {path.name}"
    except Exception as e:
        return f"Error writing file: {e}"

@tool
def list_dir_tool(dir_path: str = ".") -> str:
    """Lists the files and subdirectories in a directory inside the workspace.
    
    Args:
        dir_path: The directory path relative to workspace. Defaults to '.' (workspace root).
    """
    try:
        path = Path(dir_path)
        if not path.is_absolute():
            path = Path(settings.WORKSPACE_DIR) / path
        path = path.resolve()
        
        # Security check: must be within workspace
        if not str(path).startswith(str(Path(settings.WORKSPACE_DIR).resolve())):
            return "Error: Access denied. Paths must reside within the workspace directory."
            
        if not path.exists():
            return f"Error: Directory {dir_path} does not exist."
            
        entries = os.listdir(path)
        result = []
        for entry in entries:
            entry_path = path / entry
            is_dir = "DIR" if entry_path.is_dir() else "FILE"
            size = entry_path.stat().st_size if entry_path.is_file() else 0
            result.append(f"[{is_dir}] {entry} ({size} bytes)")
        return "\n".join(result) if result else "Directory is empty."
    except Exception as e:
        return f"Error listing directory: {e}"

@tool
def python_exec_tool(code: str) -> str:
    """Executes Python code in a subprocess and returns standard output and error.
    Use this for complex logic, algorithms, file processing, or math.
    Always write print() statements to output results.
    
    Args:
        code: The Python code block to execute.
    """
    # Create temp directory under workspace for safety and debuggability
    temp_dir = Path(settings.WORKSPACE_DIR) / "scratch"
    temp_dir.mkdir(parents=True, exist_ok=True)
    
    with tempfile.NamedTemporaryFile(suffix=".py", dir=temp_dir, delete=False, mode="w", encoding="utf-8") as temp_file:
        temp_file.write(code)
        temp_file_name = temp_file.name

    try:
        logger.info(f"Executing Python code from temporary file: {temp_file_name}")
        # Run using the same python interpreter
        result = subprocess.run(
            [sys.executable, temp_file_name],
            capture_output=True,
            text=True,
            timeout=15
        )
        output = []
        if result.stdout:
            output.append(f"Stdout:\n{result.stdout}")
        if result.stderr:
            output.append(f"Stderr:\n{result.stderr}")
            
        # If exit code is not zero and no stderr, add message
        if result.returncode != 0 and not result.stderr:
            output.append(f"Process terminated with exit code {result.returncode}")
            
        return "\n".join(output) if output else "Process completed successfully with no output."
    except subprocess.TimeoutExpired:
        return "Error: Code execution timed out after 15 seconds."
    except Exception as e:
        return f"Error running code: {e}"
    finally:
        # Clean up temp file
        try:
            os.remove(temp_file_name)
        except Exception as e:
            logger.warning(f"Could not remove temp file {temp_file_name}: {e}")

# Register all tools
registry.register(calculator_tool)
registry.register(read_file_tool)
registry.register(write_file_tool)
registry.register(list_dir_tool)
registry.register(python_exec_tool)
