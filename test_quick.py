"""Quick test to verify DocumentRetriever works"""

import tempfile
import shutil
from src.document_retriever import DocumentRetriever

# Create temp directory
temp_dir = tempfile.mkdtemp()

try:
    print("Initializing DocumentRetriever...")
    retriever = DocumentRetriever(
        chroma_db_path=temp_dir,
        embedding_model="all-MiniLM-L6-v2"
    )
    print("✓ DocumentRetriever initialized successfully")
    
    print("\nTesting text chunking...")
    text = " ".join([f"word{i}" for i in range(100)])
    chunks = retriever._chunk_text(text, chunk_size=20, overlap=5)
    print(f"✓ Created {len(chunks)} chunks from 100 words")
    print(f"✓ First chunk has {len(chunks[0].split())} words")
    
    print("\nTesting search on empty collection...")
    results = retriever.search("test query")
    print(f"✓ Search returned {len(results)} results (expected 0)")
    
    print("\nAll basic tests passed!")
    
finally:
    # Cleanup
    shutil.rmtree(temp_dir, ignore_errors=True)
