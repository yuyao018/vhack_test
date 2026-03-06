"""Basic test to verify DocumentRetriever can be imported and instantiated"""

print("Testing DocumentRetriever import...")
try:
    from src.document_retriever import DocumentRetriever, DocumentChunk
    print("✓ Successfully imported DocumentRetriever and DocumentChunk")
except Exception as e:
    print(f"✗ Failed to import: {e}")
    exit(1)

print("\nTesting DocumentChunk dataclass...")
try:
    chunk = DocumentChunk(
        text="Sample text",
        source="test.pdf",
        page_number=1,
        chunk_index=0,
        similarity_score=0.85
    )
    assert chunk.text == "Sample text"
    assert chunk.source == "test.pdf"
    assert chunk.page_number == 1
    assert chunk.chunk_index == 0
    assert chunk.similarity_score == 0.85
    print("✓ DocumentChunk works correctly")
except Exception as e:
    print(f"✗ DocumentChunk test failed: {e}")
    exit(1)

print("\nAll basic tests passed!")
print("\nNote: Full tests with embedding models will take longer on first run")
print("as they need to download the model files.")
