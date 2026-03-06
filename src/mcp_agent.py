"""
MCP Agent Module

Implements Model Context Protocol for tool registration and invocation,
allowing the LLM to search documents dynamically.
"""

import logging
from typing import Dict, Any, List
from src.document_retriever import DocumentRetriever
from src.models import ToolResult

logger = logging.getLogger(__name__)


class MCPAgent:
    """
    Implements MCP server to expose document search tool to Response Generator.
    
    Validates: Requirements 4.1, 4.2, 4.5, 4.7, 7.4
    """
    
    def __init__(self, document_retriever: DocumentRetriever):
        """
        Initialize MCP server with document retriever.
        
        Args:
            document_retriever: DocumentRetriever instance for search operations
            
        Raises:
            ValueError: If document_retriever is None
        """
        if document_retriever is None:
            raise ValueError("document_retriever cannot be None")
            
        self.document_retriever = document_retriever
        self.tools = {}
        self.register_tools()
        logger.info("MCPAgent initialized successfully")
        
    def register_tools(self) -> None:
        """
        Register available tools following MCP specification.
        
        Registers the search_documents tool with its schema definition
        according to the Model Context Protocol specification.
        """
        self.tools = {
            "search_documents": {
                "name": "search_documents",
                "description": "Search Malaysian government documents for information relevant to the user's query",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "The search query to find relevant document sections"
                        }
                    },
                    "required": ["query"]
                }
            }
        }
        logger.info(f"Registered {len(self.tools)} MCP tools")
        
    def handle_tool_call(self, tool_name: str, arguments: dict) -> ToolResult:
        """
        Process tool invocation from LLM.
        
        Args:
            tool_name: Name of the tool to invoke
            arguments: Tool arguments as dictionary
            
        Returns:
            ToolResult with success status and content
            
        Validates: Requirements 4.2, 7.4
        """
        try:
            # Validate tool exists
            if tool_name not in self.tools:
                error_msg = f"Unknown tool: {tool_name}"
                logger.error(error_msg)
                return ToolResult(
                    success=False,
                    content="",
                    error=error_msg
                )
            
            # Validate arguments
            if not isinstance(arguments, dict):
                error_msg = f"Invalid arguments type: expected dict, got {type(arguments)}"
                logger.error(error_msg)
                return ToolResult(
                    success=False,
                    content="",
                    error=error_msg
                )
            
            # Route to appropriate tool handler
            if tool_name == "search_documents":
                # Validate required parameter
                if "query" not in arguments:
                    error_msg = "Missing required parameter: query"
                    logger.error(error_msg)
                    return ToolResult(
                        success=False,
                        content="",
                        error=error_msg
                    )
                
                query = arguments["query"]
                if not isinstance(query, str) or not query.strip():
                    error_msg = "Query must be a non-empty string"
                    logger.error(error_msg)
                    return ToolResult(
                        success=False,
                        content="",
                        error=error_msg
                    )
                
                # Invoke the search tool
                result_content = self.search_documents_tool(query)
                return ToolResult(
                    success=True,
                    content=result_content,
                    error=None
                )
            
            # Should not reach here if tools are registered correctly
            error_msg = f"Tool handler not implemented: {tool_name}"
            logger.error(error_msg)
            return ToolResult(
                success=False,
                content="",
                error=error_msg
            )
            
        except Exception as e:
            error_msg = f"Error handling tool call '{tool_name}': {str(e)}"
            logger.error(error_msg, exc_info=True)
            return ToolResult(
                success=False,
                content="",
                error=error_msg
            )
        
    def search_documents_tool(self, query: str) -> str:
        """
        MCP tool: Search government documents and return formatted results.
        
        Invokes the document retriever to perform semantic search and formats
        the results with source metadata for the Response Generator.
        
        Args:
            query: Search query text
            
        Returns:
            Formatted search results as string with chunks and metadata
            
        Validates: Requirements 4.2, 4.5, 7.4
        """
        try:
            logger.info(f"Searching documents for query: {query[:50]}...")
            
            # Invoke document retriever (Requirements 4.2)
            chunks = self.document_retriever.search(
                query=query,
                top_k=5,
                min_similarity=0.6
            )
            
            # Handle empty results (Requirements 4.6)
            if not chunks:
                logger.info("No relevant documents found for query")
                return "No relevant information found in the government documents."
            
            # Format results with source metadata (Requirements 4.5)
            formatted_results = []
            formatted_results.append(f"Found {len(chunks)} relevant document sections:\n")
            
            for i, chunk in enumerate(chunks, 1):
                formatted_results.append(f"\n--- Result {i} ---")
                formatted_results.append(f"Source: {chunk.source}")
                formatted_results.append(f"Page: {chunk.page_number}")
                formatted_results.append(f"Relevance: {chunk.similarity_score:.2f}")
                formatted_results.append(f"Content: {chunk.text}")
                formatted_results.append("")
            
            result = "\n".join(formatted_results)
            logger.info(f"Successfully retrieved {len(chunks)} document chunks")
            return result
            
        except Exception as e:
            # Error handling for connection failures (Requirements 7.4)
            error_msg = f"Error searching documents: {str(e)}"
            logger.error(error_msg, exc_info=True)
            return f"Technical error occurred while searching documents. Please try again."
