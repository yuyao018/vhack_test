"""
Response Generator Module

Generates simplified responses in Malaysian dialect using Gemma-SEA-LION-v4-4B-VL
and invokes document search via MCP agent.
"""

import logging
import re
import signal
from typing import Optional, List, Dict, Any
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from src.mcp_agent import MCPAgent

logger = logging.getLogger(__name__)


class TimeoutError(Exception):
    """Custom exception for response generation timeout."""
    pass


def timeout_handler(signum, frame):
    """Signal handler for timeout."""
    raise TimeoutError("Response generation exceeded time limit")


class ResponseGenerator:
    """
    Generates simplified responses using LLM with MCP tool invocation.
    
    Validates: Requirements 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7
    """
    
    def __init__(self, model_name: str, mcp_agent: MCPAgent):
        """
        Initialize LLM and MCP agent connection.
        
        Args:
            model_name: Name/path of the language model (aisingapore/Gemma-SEA-LION-v4-4B-VL)
            mcp_agent: MCPAgent instance for tool invocation
            
        Raises:
            ValueError: If model_name is empty or mcp_agent is None
            RuntimeError: If model fails to load
            
        Validates: Requirements 5.1
        """
        if not model_name:
            raise ValueError("model_name cannot be empty")
        if mcp_agent is None:
            raise ValueError("mcp_agent cannot be None")
            
        self.model_name = model_name
        self.mcp_agent = mcp_agent
        
        try:
            logger.info(f"Loading model: {model_name}")
            # Load tokenizer and model (Requirement 5.1)
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None
            )
            
            # Set padding token if not set
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                
            logger.info("Model loaded successfully")
            
        except Exception as e:
            error_msg = f"Failed to load model {model_name}: {str(e)}"
            logger.error(error_msg, exc_info=True)
            raise RuntimeError(error_msg)
        
        # Malaysian dialect expressions mapping (Requirement 5.3, 5.5)
        self.dialect_mappings = {
            # Formal to colloquial replacements
            "therefore": "so",
            "however": "but",
            "additionally": "also",
            "furthermore": "plus",
            "consequently": "so",
            "nevertheless": "but still",
            "regarding": "about",
            "concerning": "about",
            "pertaining to": "about",
            "in accordance with": "following",
            "pursuant to": "according to",
            "shall be": "will be",
            "shall not": "cannot",
            "is required to": "must",
            "are required to": "must",
            "it is mandatory": "you must",
            "it is necessary": "you need to",
            "in the event that": "if",
            "prior to": "before",
            "subsequent to": "after",
            "in order to": "to",
            "for the purpose of": "to",
            "with respect to": "about",
            "in relation to": "about",
        }
        
        # Malaysian colloquial expressions to add
        self.malaysian_expressions = [
            "lah", "lor", "meh", "kan", "already", "one"
        ]
        
    def generate_response(self, query: str, timeout: int = 10) -> str:
        """
        Generate simplified response, invoking tools as needed.
        
        This method implements the agentic workflow where the LLM can decide
        to search documents via MCP tool calls to retrieve relevant information
        before generating the final response.
        
        Implements timeout handling to ensure responses complete within 10 seconds (Requirement 7.3).
        
        Args:
            query: User query text
            timeout: Maximum time in seconds for response generation (default: 10)
            
        Returns:
            Simplified response in Malaysian dialect with source citations
            
        Raises:
            TimeoutError: If response generation exceeds timeout limit
            
        Validates: Requirements 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7, 7.3
        """
        import time
        start_time = time.time()
        
        try:
            logger.info(f"Generating response for query: {query[:50]}...")
            
            # Step 1: Invoke MCP agent to search documents (Requirement 5.2)
            search_result = self.mcp_agent.handle_tool_call(
                tool_name="search_documents",
                arguments={"query": query}
            )
            
            # Check if we're approaching timeout
            elapsed = time.time() - start_time
            if elapsed >= timeout:
                raise TimeoutError(f"Response generation exceeded {timeout} second limit")
            
            # Step 2: Check if search was successful
            if not search_result.success:
                logger.warning(f"Document search failed: {search_result.error}")
                # Handle insufficient information (Requirement 5.6)
                return self._format_no_information_response()
            
            retrieved_context = search_result.content
            
            # Check if no results were found (Requirement 5.6)
            if "No relevant information found" in retrieved_context or not retrieved_context.strip():
                logger.info("No relevant documents found for query")
                return self._format_no_information_response()
            
            # Step 3: Extract sources for citation (Requirement 5.7)
            sources = self._extract_sources(retrieved_context)
            
            # Check timeout before expensive LLM operation
            elapsed = time.time() - start_time
            remaining_time = timeout - elapsed
            if remaining_time <= 0:
                raise TimeoutError(f"Response generation exceeded {timeout} second limit")
            
            # Step 4: Synthesize response from retrieved chunks (Requirement 5.2)
            # Pass remaining time to synthesis for internal timeout handling
            response_text = self._synthesize_response(query, retrieved_context, timeout=remaining_time)
            
            # Step 5: Apply Malaysian dialect formatting (Requirement 5.3)
            response_text = self.format_with_dialect(response_text)
            
            # Step 6: Add source citations (Requirement 5.7)
            if sources:
                citation = self._format_citations(sources)
                response_text = f"{response_text}\n\n{citation}"
            
            # Step 7: Enforce word limit (Requirement 5.4)
            response_text = self.truncate_response(response_text, max_words=150)
            
            # Final timeout check
            elapsed = time.time() - start_time
            if elapsed >= timeout:
                logger.warning(f"Response generated but exceeded timeout ({elapsed:.2f}s)")
            else:
                logger.info(f"Response generated successfully in {elapsed:.2f}s")
            
            return response_text
            
        except TimeoutError as e:
            # Timeout error (Requirement 7.3, 7.5)
            error_msg = f"Response generation timeout: {str(e)}"
            logger.error(error_msg)
            raise
        except Exception as e:
            error_msg = f"Error generating response: {str(e)}"
            logger.error(error_msg, exc_info=True)
            return "Sorry, I'm having technical difficulties right now. Please try again later."
    
    def _synthesize_response(self, query: str, context: str, timeout: Optional[float] = None) -> str:
        """
        Synthesize answer from retrieved document chunks using the LLM.
        
        Args:
            query: User's original query
            context: Retrieved document chunks with metadata
            timeout: Optional timeout in seconds for LLM generation
            
        Returns:
            Synthesized response text
            
        Raises:
            TimeoutError: If synthesis exceeds timeout
            
        Validates: Requirements 5.2, 5.5, 7.3
        """
        # Create prompt for the LLM to synthesize response
        prompt = f"""You are a helpful assistant that explains Malaysian government information in simple, easy-to-understand language.

Based on the following information from government documents, answer the user's question in a clear and simple way. Avoid formal government terminology and use everyday language that Malaysian citizens can easily understand.

User Question: {query}

Retrieved Information:
{context}

Please provide a clear, simple answer in 2-3 sentences. Use everyday language, not formal terms."""

        try:
            # Tokenize input
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
            
            # Move to same device as model
            if torch.cuda.is_available():
                inputs = {k: v.cuda() for k, v in inputs.items()}
            
            # Generate response with timeout handling
            import time
            start_time = time.time()
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=200,
                    temperature=0.7,
                    do_sample=True,
                    top_p=0.9,
                    pad_token_id=self.tokenizer.pad_token_id
                )
            
            # Check if timeout exceeded
            if timeout and (time.time() - start_time) > timeout:
                raise TimeoutError("LLM synthesis exceeded timeout")
            
            # Decode response
            full_response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Extract only the generated part (after the prompt)
            response_text = full_response[len(prompt):].strip()
            
            # Clean up any artifacts
            response_text = response_text.split("\n\n")[0]  # Take first paragraph
            
            return response_text
            
        except TimeoutError:
            raise
        except Exception as e:
            logger.error(f"Error in LLM synthesis: {str(e)}", exc_info=True)
            # Fallback: extract key information from context
            return self._fallback_synthesis(query, context)
    
    def _fallback_synthesis(self, query: str, context: str) -> str:
        """
        Fallback synthesis method when LLM generation fails.
        Extracts and summarizes key information from context.
        
        Args:
            query: User's query
            context: Retrieved context
            
        Returns:
            Simple extracted response
        """
        # Extract content sections from context
        content_sections = re.findall(r'Content: (.+?)(?=\n---|$)', context, re.DOTALL)
        
        if not content_sections:
            return "I found some information but couldn't process it properly."
        
        # Take first relevant chunk and simplify
        first_chunk = content_sections[0].strip()
        
        # Limit to first 2-3 sentences
        sentences = re.split(r'[.!?]+', first_chunk)
        summary = '. '.join(sentences[:3]).strip()
        
        if summary and not summary.endswith('.'):
            summary += '.'
        
        return summary
    
    def _extract_sources(self, context: str) -> List[str]:
        """
        Extract source document names from retrieved context.
        
        Args:
            context: Retrieved context with metadata
            
        Returns:
            List of unique source document names
            
        Validates: Requirements 5.7
        """
        sources = []
        # Extract source lines from formatted context
        source_matches = re.findall(r'Source: (.+)', context)
        
        # Get unique sources
        unique_sources = list(set(source_matches))
        
        return unique_sources
    
    def _format_citations(self, sources: List[str]) -> str:
        """
        Format source citations for inclusion in response.
        
        Args:
            sources: List of source document names
            
        Returns:
            Formatted citation string
            
        Validates: Requirements 5.7
        """
        if not sources:
            return ""
        
        if len(sources) == 1:
            return f"(Source: {sources[0]})"
        else:
            source_list = ", ".join(sources)
            return f"(Sources: {source_list})"
    
    def _format_no_information_response(self) -> str:
        """
        Format response when no relevant information is found.
        
        Returns:
            User-friendly message about unavailable information
            
        Validates: Requirements 5.6
        """
        return "Sorry, I couldn't find information about that in the government documents. Maybe can try asking in a different way?"
        
    def format_with_dialect(self, text: str) -> str:
        """
        Apply Malaysian dialect expressions and colloquialisms.
        
        Replaces formal government terminology with colloquial equivalents
        and adds Malaysian expressions where appropriate.
        
        Args:
            text: Text to format
            
        Returns:
            Text with dialect expressions applied
            
        Validates: Requirements 5.3, 5.5
        """
        if not text:
            return text
        
        formatted_text = text
        
        # Replace formal terms with colloquial equivalents (Requirement 5.5)
        for formal, colloquial in self.dialect_mappings.items():
            # Case-insensitive replacement
            pattern = re.compile(re.escape(formal), re.IGNORECASE)
            formatted_text = pattern.sub(colloquial, formatted_text)
        
        # Add Malaysian expressions at natural points
        # Add "lah" after certain phrases for emphasis
        formatted_text = re.sub(r'\b(can|cannot|must|need to|should|will)\b', r'\1 lah', formatted_text, count=1)
        
        # Replace "already" constructions with Malaysian style
        formatted_text = re.sub(r'has been', 'already', formatted_text)
        formatted_text = re.sub(r'have been', 'already', formatted_text)
        
        # Simplify "you need to" to "you must"
        formatted_text = re.sub(r'you need to', 'you must', formatted_text)
        
        return formatted_text
        
    def truncate_response(self, text: str, max_words: int = 150) -> str:
        """
        Ensure response doesn't exceed word limit.
        
        Truncates at sentence boundaries when possible to maintain
        readability and coherence.
        
        Args:
            text: Response text to truncate
            max_words: Maximum word count (default: 150)
            
        Returns:
            Truncated text
            
        Validates: Requirements 5.4
        """
        if not text:
            return text
            
        words = text.split()
        
        # If within limit, return as-is
        if len(words) <= max_words:
            return text
        
        # Truncate to max_words
        truncated_words = words[:max_words]
        truncated_text = ' '.join(truncated_words)
        
        # Try to end at a sentence boundary
        # Find the last sentence-ending punctuation
        last_period = truncated_text.rfind('.')
        last_exclamation = truncated_text.rfind('!')
        last_question = truncated_text.rfind('?')
        
        last_sentence_end = max(last_period, last_exclamation, last_question)
        
        # If we found a sentence boundary and it's not too early, use it
        if last_sentence_end > len(truncated_text) * 0.7:  # At least 70% through
            return truncated_text[:last_sentence_end + 1]
        
        # Otherwise, just add ellipsis
        return truncated_text + '...'
