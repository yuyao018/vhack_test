"""
Tests for MCP Agent Module

Tests the Model Context Protocol implementation for tool registration
and document search invocation.
"""

import pytest
from unittest.mock import Mock, MagicMock
from src.mcp_agent import MCPAgent
from src.models import ToolResult, DocumentChunk


class TestMCPAgentInitialization:
    """Test MCPAgent initialization."""
    
    def test_init_with_valid_retriever(self):
        """Test initialization with valid document retriever."""
        mock_retriever = Mock()
        agent = MCPAgent(mock_retriever)
        
        assert agent.document_retriever is mock_retriever
        assert "search_documents" in agent.tools
        
    def test_init_with_none_retriever(self):
        """Test initialization fails with None retriever."""
        with pytest.raises(ValueError, match="document_retriever cannot be None"):
            MCPAgent(None)


class TestToolRegistration:
    """Test tool registration following MCP specification."""
    
    def test_register_tools_creates_search_documents(self):
        """Test that register_tools creates search_documents tool."""
        mock_retriever = Mock()
        agent = MCPAgent(mock_retriever)
        
        assert "search_documents" in agent.tools
        tool = agent.tools["search_documents"]
        
        assert tool["name"] == "search_documents"
        assert "description" in tool
        assert "parameters" in tool
        assert tool["parameters"]["type"] == "object"
        assert "query" in tool["parameters"]["properties"]
        assert "query" in tool["parameters"]["required"]


class TestHandleToolCall:
    """Test tool call handling."""
    
    def test_handle_unknown_tool(self):
        """Test handling of unknown tool name."""
        mock_retriever = Mock()
        agent = MCPAgent(mock_retriever)
        
        result = agent.handle_tool_call("unknown_tool", {})
        
        assert isinstance(result, ToolResult)
        assert result.success is False
        assert "Unknown tool" in result.error
        
    def test_handle_invalid_arguments_type(self):
        """Test handling of invalid arguments type."""
        mock_retriever = Mock()
        agent = MCPAgent(mock_retriever)
        
        result = agent.handle_tool_call("search_documents", "not a dict")
        
        assert isinstance(result, ToolResult)
        assert result.success is False
        assert "Invalid arguments type" in result.error
        
    def test_handle_missing_query_parameter(self):
        """Test handling of missing query parameter."""
        mock_retriever = Mock()
        agent = MCPAgent(mock_retriever)
        
        result = agent.handle_tool_call("search_documents", {})
        
        assert isinstance(result, ToolResult)
        assert result.success is False
        assert "Missing required parameter: query" in result.error
        
    def test_handle_empty_query(self):
        """Test handling of empty query string."""
        mock_retriever = Mock()
        agent = MCPAgent(mock_retriever)
        
        result = agent.handle_tool_call("search_documents", {"query": ""})
        
        assert isinstance(result, ToolResult)
        assert result.success is False
        assert "non-empty string" in result.error
        
    def test_handle_valid_search_call(self):
        """Test handling of valid search_documents call."""
        mock_retriever = Mock()
        mock_chunk = DocumentChunk(
            text="Sample text",
            source="test.pdf",
            page_number=1,
            chunk_index=0,
            similarity_score=0.8
        )
        mock_retriever.search.return_value = [mock_chunk]
        
        agent = MCPAgent(mock_retriever)
        result = agent.handle_tool_call("search_documents", {"query": "test query"})
        
        assert isinstance(result, ToolResult)
        assert result.success is True
        assert result.error is None
        assert len(result.content) > 0


class TestSearchDocumentsTool:
    """Test search_documents tool implementation."""
    
    def test_search_with_results(self):
        """Test search returns formatted results with metadata."""
        mock_retriever = Mock()
        mock_chunks = [
            DocumentChunk(
                text="First chunk text",
                source="document1.pdf",
                page_number=1,
                chunk_index=0,
                similarity_score=0.85
            ),
            DocumentChunk(
                text="Second chunk text",
                source="document2.pdf",
                page_number=3,
                chunk_index=5,
                similarity_score=0.72
            )
        ]
        mock_retriever.search.return_value = mock_chunks
        
        agent = MCPAgent(mock_retriever)
        result = agent.search_documents_tool("test query")
        
        # Verify retriever was called correctly
        mock_retriever.search.assert_called_once_with(
            query="test query",
            top_k=5,
            min_similarity=0.6
        )
        
        # Verify result format
        assert "Found 2 relevant document sections" in result
        assert "document1.pdf" in result
        assert "document2.pdf" in result
        assert "Page: 1" in result
        assert "Page: 3" in result
        assert "0.85" in result
        assert "0.72" in result
        assert "First chunk text" in result
        assert "Second chunk text" in result
        
    def test_search_with_no_results(self):
        """Test search with no results returns appropriate message."""
        mock_retriever = Mock()
        mock_retriever.search.return_value = []
        
        agent = MCPAgent(mock_retriever)
        result = agent.search_documents_tool("test query")
        
        assert "No relevant information found" in result
        
    def test_search_with_retriever_error(self):
        """Test search handles retriever errors gracefully."""
        mock_retriever = Mock()
        mock_retriever.search.side_effect = Exception("Connection failed")
        
        agent = MCPAgent(mock_retriever)
        result = agent.search_documents_tool("test query")
        
        assert "Technical error" in result
        assert "try again" in result.lower()
