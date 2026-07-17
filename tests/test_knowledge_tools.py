import pytest
import os
import json
from unittest.mock import patch, MagicMock
from app.tools.knowledge_tools import (
    web_search_tool,
    web_page_reader_tool,
    pdf_reader_tool,
    csv_analyzer_tool
)
from app.config import settings

def test_web_search_tool():
    with patch("duckduckgo_search.DDGS") as MockDDGS:
        mock_instance = MagicMock()
        MockDDGS.return_value.__enter__.return_value = mock_instance
        
        # Mock search results
        mock_instance.text.return_value = [
            {"title": "Test Result", "href": "https://test.com", "body": "This is a test."}
        ]
        
        result = web_search_tool.invoke({"query": "test query", "max_results": 1})
        
        assert "Test Result" in result
        assert "https://test.com" in result
        assert "This is a test." in result

def test_web_page_reader_tool():
    with patch("httpx.Client") as MockClient, \
         patch("readability.Document") as MockDocument:
         
        mock_client_instance = MagicMock()
        MockClient.return_value.__enter__.return_value = mock_client_instance
        
        mock_response = MagicMock()
        mock_response.text = "<html><body><p>Main article text here.</p></body></html>"
        mock_client_instance.get.return_value = mock_response
        
        mock_doc = MagicMock()
        mock_doc.title.return_value = "Test Title"
        mock_doc.summary.return_value = "<html><body><p>Main article text here.</p></body></html>"
        MockDocument.return_value = mock_doc
        
        result = web_page_reader_tool.invoke({"url": "https://example.com"})
        
        data = json.loads(result)
        assert data["title"] == "Test Title"
        assert "Main article text here." in data["text"]
        assert data["metadata"]["url"] == "https://example.com"

def test_pdf_reader_tool(tmp_path):
    with patch("pymupdf.open") as MockOpen, patch("app.tools.knowledge_tools.Path.exists", return_value=True):
        mock_doc = MagicMock()
        MockOpen.return_value.__enter__.return_value = mock_doc
        
        mock_page = MagicMock()
        mock_page.get_text.return_value = "This is a test PDF page."
        
        mock_doc.__len__.return_value = 1
        mock_doc.__getitem__.return_value = mock_page
        
        fake_pdf = os.path.join(settings.WORKSPACE_DIR, "test.pdf")
        
        result = pdf_reader_tool.invoke({"file_path": fake_pdf})
        
        assert "This is a test PDF page." in result
        assert "Page 1" in result

def test_csv_analyzer_tool():
    with patch("subprocess.run") as MockSubprocess, \
         patch("app.llm.qwen_client.get_llm") as MockLLM, \
         patch("app.tools.knowledge_tools.Path.exists", return_value=True):
        
        mock_llm_instance = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "import pandas as pd\nprint('CSV Analysis Result: 42')"
        mock_llm_instance.invoke.return_value = mock_response
        MockLLM.return_value = mock_llm_instance
        
        mock_process = MagicMock()
        mock_process.stdout = "CSV Analysis Result: 42\n"
        mock_process.stderr = ""
        MockSubprocess.return_value = mock_process
        
        fake_csv = os.path.join(settings.WORKSPACE_DIR, "test.csv")
        
        result = csv_analyzer_tool.invoke({"file_path": fake_csv, "question": "What is the answer?"})
        
        assert "CSV Analysis Result: 42" in result
