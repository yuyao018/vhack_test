"""
Unit tests for ResponseGenerator module.

Tests the response generation, dialect formatting, truncation,
and source citation functionality.
"""

import pytest
from unittest.mock import Mock, MagicMock, patch
from src.response_generator import ResponseGenerator
from src.models import ToolResult


class TestResponseGeneratorInit:
    """Test ResponseGenerator initialization."""
    
    def test_init_with_valid_params(self):
        """Test initialization with valid parameters."""
        mock_agent = Mock()
        
        # Mock the transformers library
        with patch('src.response_generator.AutoTokenizer') as mock_tokenizer, \
             patch('src.response_generator.AutoModelForCausalLM') as mock_model:
            
            mock_tokenizer.from_pretrained.return_value = Mock(
                pad_token=None,
                eos_token="</s>"
            )
            mock_model.from_pretrained.return_value = Mock()
            
            generator = ResponseGenerator(
                model_name="aisingapore/Gemma-SEA-LION-v4-4B-VL",
                mcp_agent=mock_agent
            )
            
            assert generator.model_name == "aisingapore/Gemma-SEA-LION-v4-4B-VL"
            assert generator.mcp_agent == mock_agent
            assert len(generator.dialect_mappings) > 0
    
    def test_init_with_empty_model_name(self):
        """Test initialization fails with empty model name."""
        mock_agent = Mock()
        
        with pytest.raises(ValueError, match="model_name cannot be empty"):
            ResponseGenerator(model_name="", mcp_agent=mock_agent)
    
    def test_init_with_none_mcp_agent(self):
        """Test initialization fails with None MCP agent."""
        with pytest.raises(ValueError, match="mcp_agent cannot be None"):
            ResponseGenerator(
                model_name="aisingapore/Gemma-SEA-LION-v4-4B-VL",
                mcp_agent=None
            )


class TestResponseGeneratorDialect:
    """Test dialect formatting functionality."""
    
    @pytest.fixture
    def generator(self):
        """Create a ResponseGenerator instance for testing."""
        mock_agent = Mock()
        
        with patch('src.response_generator.AutoTokenizer') as mock_tokenizer, \
             patch('src.response_generator.AutoModelForCausalLM') as mock_model:
            
            mock_tokenizer.from_pretrained.return_value = Mock(
                pad_token=None,
                eos_token="</s>"
            )
            mock_model.from_pretrained.return_value = Mock()
            
            return ResponseGenerator(
                model_name="test-model",
                mcp_agent=mock_agent
            )
    
    def test_format_with_dialect_replaces_formal_terms(self, generator):
        """Test that formal terms are replaced with colloquial equivalents."""
        text = "Therefore, you are required to submit the form."
        result = generator.format_with_dialect(text)
        
        assert "therefore" not in result.lower()
        assert "so" in result.lower()
    
    def test_format_with_dialect_adds_malaysian_expressions(self, generator):
        """Test that Malaysian expressions are added."""
        text = "You must submit the form."
        result = generator.format_with_dialect(text)
        
        # Should add "lah" after "must"
        assert "lah" in result.lower()
    
    def test_format_with_dialect_empty_text(self, generator):
        """Test formatting empty text returns empty."""
        result = generator.format_with_dialect("")
        assert result == ""
    
    def test_format_with_dialect_multiple_replacements(self, generator):
        """Test multiple formal terms are replaced."""
        text = "However, in order to proceed, you are required to submit."
        result = generator.format_with_dialect(text)
        
        assert "however" not in result.lower()
        assert "in order to" not in result.lower()
        assert "but" in result.lower()
        assert "to" in result.lower()


class TestResponseGeneratorTruncation:
    """Test response truncation functionality."""
    
    @pytest.fixture
    def generator(self):
        """Create a ResponseGenerator instance for testing."""
        mock_agent = Mock()
        
        with patch('src.response_generator.AutoTokenizer') as mock_tokenizer, \
             patch('src.response_generator.AutoModelForCausalLM') as mock_model:
            
            mock_tokenizer.from_pretrained.return_value = Mock(
                pad_token=None,
                eos_token="</s>"
            )
            mock_model.from_pretrained.return_value = Mock()
            
            return ResponseGenerator(
                model_name="test-model",
                mcp_agent=mock_agent
            )
    
    def test_truncate_response_within_limit(self, generator):
        """Test that text within limit is not truncated."""
        text = "This is a short response."
        result = generator.truncate_response(text, max_words=10)
        assert result == text
    
    def test_truncate_response_exceeds_limit(self, generator):
        """Test that text exceeding limit is truncated."""
        text = " ".join(["word"] * 200)
        result = generator.truncate_response(text, max_words=150)
        
        word_count = len(result.split())
        assert word_count <= 150
    
    def test_truncate_response_at_sentence_boundary(self, generator):
        """Test truncation at sentence boundary when possible."""
        # Create text with sentences
        sentences = [f"This is sentence {i}." for i in range(50)]
        text = " ".join(sentences)
        
        result = generator.truncate_response(text, max_words=20)
        
        # Should end with period if possible
        assert result.endswith('.') or result.endswith('...')
    
    def test_truncate_response_empty_text(self, generator):
        """Test truncating empty text returns empty."""
        result = generator.truncate_response("", max_words=150)
        assert result == ""
    
    def test_truncate_response_default_max_words(self, generator):
        """Test default max_words is 150."""
        text = " ".join(["word"] * 200)
        result = generator.truncate_response(text)
        
        word_count = len(result.split())
        assert word_count <= 150


class TestResponseGeneratorSourceExtraction:
    """Test source extraction and citation functionality."""
    
    @pytest.fixture
    def generator(self):
        """Create a ResponseGenerator instance for testing."""
        mock_agent = Mock()
        
        with patch('src.response_generator.AutoTokenizer') as mock_tokenizer, \
             patch('src.response_generator.AutoModelForCausalLM') as mock_model:
            
            mock_tokenizer.from_pretrained.return_value = Mock(
                pad_token=None,
                eos_token="</s>"
            )
            mock_model.from_pretrained.return_value = Mock()
            
            return ResponseGenerator(
                model_name="test-model",
                mcp_agent=mock_agent
            )
    
    def test_extract_sources_single_source(self, generator):
        """Test extracting a single source from context."""
        context = """Found 1 relevant document sections:

--- Result 1 ---
Source: document1.pdf
Page: 5
Content: Some content here"""
        
        sources = generator._extract_sources(context)
        assert len(sources) == 1
        assert "document1.pdf" in sources
    
    def test_extract_sources_multiple_sources(self, generator):
        """Test extracting multiple sources from context."""
        context = """Found 2 relevant document sections:

--- Result 1 ---
Source: document1.pdf
Page: 5
Content: Some content

--- Result 2 ---
Source: document2.pdf
Page: 3
Content: More content"""
        
        sources = generator._extract_sources(context)
        assert len(sources) == 2
        assert "document1.pdf" in sources
        assert "document2.pdf" in sources
    
    def test_extract_sources_duplicate_sources(self, generator):
        """Test that duplicate sources are deduplicated."""
        context = """Found 2 relevant document sections:

--- Result 1 ---
Source: document1.pdf
Page: 5
Content: Some content

--- Result 2 ---
Source: document1.pdf
Page: 7
Content: More content"""
        
        sources = generator._extract_sources(context)
        assert len(sources) == 1
        assert "document1.pdf" in sources
    
    def test_format_citations_single_source(self, generator):
        """Test formatting citation for single source."""
        sources = ["document1.pdf"]
        citation = generator._format_citations(sources)
        
        assert "Source:" in citation
        assert "document1.pdf" in citation
    
    def test_format_citations_multiple_sources(self, generator):
        """Test formatting citation for multiple sources."""
        sources = ["document1.pdf", "document2.pdf"]
        citation = generator._format_citations(sources)
        
        assert "Sources:" in citation
        assert "document1.pdf" in citation
        assert "document2.pdf" in citation
    
    def test_format_citations_empty_sources(self, generator):
        """Test formatting citation with no sources."""
        citation = generator._format_citations([])
        assert citation == ""


class TestResponseGeneratorGeneration:
    """Test response generation functionality."""
    
    @pytest.fixture
    def generator(self):
        """Create a ResponseGenerator instance for testing."""
        mock_agent = Mock()
        
        with patch('src.response_generator.AutoTokenizer') as mock_tokenizer, \
             patch('src.response_generator.AutoModelForCausalLM') as mock_model:
            
            mock_tokenizer_instance = Mock(
                pad_token=None,
                eos_token="</s>"
            )
            mock_tokenizer.from_pretrained.return_value = mock_tokenizer_instance
            mock_model.from_pretrained.return_value = Mock()
            
            gen = ResponseGenerator(
                model_name="test-model",
                mcp_agent=mock_agent
            )
            
            return gen
    
    def test_generate_response_no_information_found(self, generator):
        """Test response when no information is found."""
        # Mock MCP agent to return no results
        generator.mcp_agent.handle_tool_call = Mock(
            return_value=ToolResult(
                success=True,
                content="No relevant information found in the government documents.",
                error=None
            )
        )
        
        response = generator.generate_response("What is the tax rate?")
        
        assert "couldn't find information" in response.lower() or "not available" in response.lower()
    
    def test_generate_response_tool_call_failure(self, generator):
        """Test response when tool call fails."""
        # Mock MCP agent to return failure
        generator.mcp_agent.handle_tool_call = Mock(
            return_value=ToolResult(
                success=False,
                content="",
                error="Connection failed"
            )
        )
        
        response = generator.generate_response("What is the tax rate?")
        
        assert "couldn't find information" in response.lower() or "not available" in response.lower()
    
    def test_format_no_information_response(self, generator):
        """Test formatting of no information response."""
        response = generator._format_no_information_response()
        
        assert len(response) > 0
        assert "couldn't find" in response.lower() or "not available" in response.lower()


class TestResponseGeneratorFallback:
    """Test fallback synthesis functionality."""
    
    @pytest.fixture
    def generator(self):
        """Create a ResponseGenerator instance for testing."""
        mock_agent = Mock()
        
        with patch('src.response_generator.AutoTokenizer') as mock_tokenizer, \
             patch('src.response_generator.AutoModelForCausalLM') as mock_model:
            
            mock_tokenizer.from_pretrained.return_value = Mock(
                pad_token=None,
                eos_token="</s>"
            )
            mock_model.from_pretrained.return_value = Mock()
            
            return ResponseGenerator(
                model_name="test-model",
                mcp_agent=mock_agent
            )
    
    def test_fallback_synthesis_with_content(self, generator):
        """Test fallback synthesis extracts content from context."""
        context = """Found 1 relevant document sections:

--- Result 1 ---
Source: document1.pdf
Page: 5
Content: The tax rate is 10%. This applies to all residents. You must file annually."""
        
        result = generator._fallback_synthesis("What is the tax rate?", context)
        
        assert len(result) > 0
        assert "tax rate" in result.lower() or "10%" in result
    
    def test_fallback_synthesis_no_content(self, generator):
        """Test fallback synthesis with no extractable content."""
        context = "No content available"
        
        result = generator._fallback_synthesis("What is the tax rate?", context)
        
        assert len(result) > 0
        assert "couldn't process" in result.lower() or "information" in result.lower()
