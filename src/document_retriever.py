"""
Document Retriever Module

Handles document ingestion, embedding generation, and semantic search
using ChromaDB vector database.
"""

import os
from dataclasses import dataclass
from typing import List, Optional
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from PyPDF2 import PdfReader
import hashlib


@dataclass
class DocumentChunk:
    """A chunk of text from a document with metadata."""
    text: str
    source: str
    page_number: int
    chunk_index: int
    similarity_score: float


class DocumentRetriever:
    """
    Ingests PDF documents, generates embeddings, and performs semantic search.
    
    Validates: Requirements 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 9.4
    """
    
    def __init__(self, chroma_db_path: str, embedding_model: str, documents_directory: Optional[str] = None):
        """
        Initialize ChromaDB client and embedding model.
        
        Args:
            chroma_db_path: Path to ChromaDB storage directory
            embedding_model: Name/path of the embedding model
            documents_directory: Configured directory for document access (for security validation)
            
        Raises:
            ValueError: If paths are invalid
            RuntimeError: If ChromaDB connection or model loading fails
        """
        if not chroma_db_path:
            raise ValueError("ChromaDB path cannot be empty")
        if not embedding_model:
            raise ValueError("Embedding model name cannot be empty")
            
        self.chroma_db_path = chroma_db_path
        self.embedding_model_name = embedding_model
        self.documents_directory = documents_directory
        
        # Initialize ChromaDB client with error handling
        try:
            os.makedirs(chroma_db_path, exist_ok=True)
            self.client = chromadb.PersistentClient(path=chroma_db_path)
        except Exception as e:
            raise RuntimeError(f"Failed to connect to ChromaDB at '{chroma_db_path}': {e}") from e
        
        # Initialize sentence-transformers embedding model with error handling
        try:
            self.embedding_model = SentenceTransformer(embedding_model)
        except Exception as e:
            raise RuntimeError(f"Failed to load embedding model '{embedding_model}': {e}") from e
        
        # Get or create collection with error handling
        try:
            self.collection = self.client.get_or_create_collection(
                name="government_documents",
                metadata={"description": "Malaysian government document embeddings"}
            )
        except Exception as e:
            raise RuntimeError(f"Failed to access ChromaDB collection: {e}") from e
    
    def _validate_document_path(self, pdf_path: str) -> None:
        """
        Validate that document path is within configured directory.
        
        Ensures document access is restricted to configured directory only (Requirement 9.4).
        
        Args:
            pdf_path: Path to PDF document
            
        Raises:
            ValueError: If path is outside configured directory
            
        Validates: Requirement 9.4
        """
        if self.documents_directory is None:
            # No restriction configured
            return
        
        # Resolve absolute paths to prevent directory traversal attacks
        doc_path = os.path.abspath(pdf_path)
        allowed_dir = os.path.abspath(self.documents_directory)
        
        # Check if document path is within allowed directory
        if not doc_path.startswith(allowed_dir):
            raise ValueError(
                f"Document access denied: '{pdf_path}' is outside configured directory '{self.documents_directory}'"
            )
        
    def _extract_text_from_pdf(self, pdf_path: str) -> List[tuple[str, int]]:
        """
        Extract text content from PDF document.
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            List of tuples (text, page_number)
        """
        reader = PdfReader(pdf_path)
        pages_text = []
        
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text()
            if text.strip():  # Only include pages with text
                pages_text.append((text, page_num))
                
        return pages_text
    
    def _chunk_text(self, text: str, chunk_size: int = 512, overlap: int = 50) -> List[str]:
        """
        Chunk text into segments with overlap.
        
        Args:
            text: Text to chunk
            chunk_size: Number of tokens per chunk
            overlap: Number of overlapping tokens between chunks
            
        Returns:
            List of text chunks
        """
        # Simple word-based tokenization (approximation)
        # In production, use proper tokenizer matching the embedding model
        words = text.split()
        chunks = []
        
        if len(words) == 0:
            return chunks
        
        start = 0
        while start < len(words):
            end = start + chunk_size
            chunk = ' '.join(words[start:end])
            chunks.append(chunk)
            
            # Move start position with overlap
            start = end - overlap
            
            # Prevent infinite loop if chunk_size <= overlap
            if start <= (end - chunk_size):
                start = end
                
        return chunks
    
    def ingest_document(self, pdf_path: str) -> None:
        """
        Extract text, chunk, embed, and store in ChromaDB.
        
        Args:
            pdf_path: Path to PDF document to ingest
            
        Raises:
            ValueError: If path is outside configured directory
            
        Validates: Requirement 9.4
        """
        # Validate document path is within configured directory (Requirement 9.4)
        self._validate_document_path(pdf_path)
        
        # Extract text from PDF
        pages_text = self._extract_text_from_pdf(pdf_path)
        
        # Get document filename for source metadata
        source = os.path.basename(pdf_path)
        
        # Process each page
        all_chunks = []
        all_metadatas = []
        all_ids = []
        
        global_chunk_index = 0
        
        for page_text, page_number in pages_text:
            # Chunk the page text
            chunks = self._chunk_text(page_text)
            
            for chunk_index, chunk in enumerate(chunks):
                # Create unique ID for this chunk
                chunk_id = f"{source}_p{page_number}_c{chunk_index}"
                
                # Store chunk and metadata
                all_chunks.append(chunk)
                all_metadatas.append({
                    "source": source,
                    "page_number": page_number,
                    "chunk_index": global_chunk_index
                })
                all_ids.append(chunk_id)
                
                global_chunk_index += 1
        
        # Generate embeddings and store in ChromaDB
        if all_chunks:
            embeddings = self.embedding_model.encode(all_chunks).tolist()
            
            self.collection.add(
                embeddings=embeddings,
                documents=all_chunks,
                metadatas=all_metadatas,
                ids=all_ids
            )
        
    def search(self, query: str, top_k: int = 5, min_similarity: float = 0.6) -> List[DocumentChunk]:
        """
        Perform semantic search and return relevant chunks.
        
        Args:
            query: Search query text
            top_k: Maximum number of results to return
            min_similarity: Minimum similarity score threshold
            
        Returns:
            List of relevant document chunks
            
        Raises:
            ValueError: If query is empty
            RuntimeError: If ChromaDB search fails
        """
        if not query or not query.strip():
            raise ValueError("Search query cannot be empty")
        
        try:
            # Generate query embedding
            query_embedding = self.embedding_model.encode([query]).tolist()
        except Exception as e:
            raise RuntimeError(f"Failed to generate query embedding: {e}") from e
        
        try:
            # Search in ChromaDB
            results = self.collection.query(
                query_embeddings=query_embedding,
                n_results=top_k
            )
        except Exception as e:
            # ChromaDB connection error (Requirement 7.4, 7.5)
            raise RuntimeError(f"ChromaDB search failed: {e}") from e
        
        # Parse results into DocumentChunk objects
        chunks = []
        
        if results['documents'] and len(results['documents'][0]) > 0:
            for i in range(len(results['documents'][0])):
                # ChromaDB returns distances, convert to similarity score
                # Distance is L2 distance, convert to similarity (1 / (1 + distance))
                distance = results['distances'][0][i]
                similarity = 1.0 / (1.0 + distance)
                
                # Filter by minimum similarity
                if similarity >= min_similarity:
                    metadata = results['metadatas'][0][i]
                    
                    chunk = DocumentChunk(
                        text=results['documents'][0][i],
                        source=metadata['source'],
                        page_number=metadata['page_number'],
                        chunk_index=metadata['chunk_index'],
                        similarity_score=similarity
                    )
                    chunks.append(chunk)
        
        return chunks
        
    def update_document(self, pdf_path: str) -> None:
        """
        Re-index an updated document.
        
        Args:
            pdf_path: Path to updated PDF document
            
        Raises:
            ValueError: If path is outside configured directory
            
        Validates: Requirement 9.4
        """
        # Validate document path is within configured directory (Requirement 9.4)
        self._validate_document_path(pdf_path)
        
        # Get document filename
        source = os.path.basename(pdf_path)
        
        # Delete existing chunks for this document
        # Query all chunks from this source
        all_results = self.collection.get(
            where={"source": source}
        )
        
        if all_results['ids']:
            self.collection.delete(ids=all_results['ids'])
        
        # Re-ingest the document
        self.ingest_document(pdf_path)
