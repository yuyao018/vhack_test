"""
Verification script to check project setup.

Run this script after initial setup to verify all directories and files are in place.
"""

import sys
from pathlib import Path


def check_directory_structure():
    """Verify all required directories exist."""
    required_dirs = [
        "src",
        "tests",
        "config",
        "data/documents",
        "data/chroma_db",
    ]
    
    print("Checking directory structure...")
    all_exist = True
    
    for dir_path in required_dirs:
        path = Path(dir_path)
        if path.exists() and path.is_dir():
            print(f"  ✓ {dir_path}")
        else:
            print(f"  ✗ {dir_path} - MISSING")
            all_exist = False
    
    return all_exist


def check_required_files():
    """Verify all required files exist."""
    required_files = [
        "requirements.txt",
        "config/settings.yaml",
        "src/__init__.py",
        "src/wake_word_detector.py",
        "src/voice_query_processor.py",
        "src/document_retriever.py",
        "src/mcp_agent.py",
        "src/response_generator.py",
        "src/tts_engine.py",
        "src/system_orchestrator.py",
        "tests/__init__.py",
        "tests/conftest.py",
        "README.md",
    ]
    
    print("\nChecking required files...")
    all_exist = True
    
    for file_path in required_files:
        path = Path(file_path)
        if path.exists() and path.is_file():
            print(f"  ✓ {file_path}")
        else:
            print(f"  ✗ {file_path} - MISSING")
            all_exist = False
    
    return all_exist


def check_dependencies():
    """Check if requirements.txt contains all required dependencies."""
    required_deps = [
        "pvporcupine",
        "openai-whisper",
        "chromadb",
        "sentence-transformers",
        "transformers",
        "torch",
        "pyttsx3",
        "pypdf2",
        "hypothesis",
        "pytest",
    ]
    
    print("\nChecking dependencies in requirements.txt...")
    
    requirements_file = Path("requirements.txt")
    if not requirements_file.exists():
        print("  ✗ requirements.txt not found")
        return False
    
    content = requirements_file.read_text()
    all_present = True
    
    for dep in required_deps:
        if dep.lower() in content.lower():
            print(f"  ✓ {dep}")
        else:
            print(f"  ✗ {dep} - MISSING")
            all_present = False
    
    return all_present


def check_config_template():
    """Verify config template has required placeholders."""
    required_keys = [
        "porcupine",
        "access_key",
        "chromadb",
        "path",
        "model_name",
    ]
    
    print("\nChecking config/settings.yaml template...")
    
    config_file = Path("config/settings.yaml")
    if not config_file.exists():
        print("  ✗ config/settings.yaml not found")
        return False
    
    content = config_file.read_text()
    all_present = True
    
    for key in required_keys:
        if key in content:
            print(f"  ✓ {key}")
        else:
            print(f"  ✗ {key} - MISSING")
            all_present = False
    
    return all_present


def main():
    """Run all verification checks."""
    print("=" * 60)
    print("The Inclusive Citizen - Project Setup Verification")
    print("=" * 60)
    
    checks = [
        ("Directory Structure", check_directory_structure),
        ("Required Files", check_required_files),
        ("Dependencies", check_dependencies),
        ("Configuration Template", check_config_template),
    ]
    
    results = []
    for name, check_func in checks:
        result = check_func()
        results.append((name, result))
    
    print("\n" + "=" * 60)
    print("Verification Summary")
    print("=" * 60)
    
    all_passed = True
    for name, result in results:
        status = "PASS" if result else "FAIL"
        symbol = "✓" if result else "✗"
        print(f"{symbol} {name}: {status}")
        if not result:
            all_passed = False
    
    print("=" * 60)
    
    if all_passed:
        print("\n✓ All checks passed! Project setup is complete.")
        print("\nNext steps:")
        print("1. Edit config/settings.yaml and add your Picovoice access key")
        print("2. Install dependencies: pip install -r requirements.txt")
        print("3. Add government PDF documents to data/documents/")
        return 0
    else:
        print("\n✗ Some checks failed. Please review the output above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
