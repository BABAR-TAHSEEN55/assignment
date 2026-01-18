#!/usr/bin/env python3
"""
Minimal test script to debug the documents route issue.
"""

import sys
from pathlib import Path

# Add parent directory to path to import our modules
sys.path.append(str(Path(__file__).parent.parent))

from config import settings


def test_path_access():
    """Test if we can access the PDF directory directly."""
    print("🔍 Testing direct path access...")

    pdf_dir = settings.PDF_DIRECTORY
    print(f"📁 PDF Directory: {pdf_dir}")
    print(f"📁 Directory exists: {pdf_dir.exists()}")
    print(
        f"📁 Directory is readable: {pdf_dir.is_dir() if pdf_dir.exists() else False}"
    )

    if pdf_dir.exists():
        try:
            pdf_files = list(pdf_dir.glob("*.pdf"))
            print(f"📄 PDF files found: {len(pdf_files)}")
            for i, file in enumerate(pdf_files):
                print(f"   {i + 1}. {file.name} ({file.stat().st_size} bytes)")

            # Test the logic that would be in the route
            result = {"documents": [f.name for f in pdf_files], "count": len(pdf_files)}
            print(f"✅ Route logic result: {result}")
            return True

        except Exception as e:
            print(f"❌ Error accessing files: {e}")
            return False
    else:
        print("❌ Directory does not exist")
        return False


def test_imports():
    """Test if all imports work correctly."""
    print("\n🔍 Testing imports...")

    try:
        from services.pdf_loader import PDFLoaderService

        print("✅ PDFLoaderService import OK")
    except Exception as e:
        print(f"❌ PDFLoaderService import failed: {e}")
        return False

    try:
        from services.vectorstore import VectorStoreService

        print("✅ VectorStoreService import OK")
    except Exception as e:
        print(f"❌ VectorStoreService import failed: {e}")
        return False

    try:
        from fastapi import APIRouter, HTTPException

        print("✅ FastAPI imports OK")
    except Exception as e:
        print(f"❌ FastAPI imports failed: {e}")
        return False

    return True


def test_route_logic_simulation():
    """Simulate the exact logic from the documents route."""
    print("\n🔍 Simulating route logic...")

    try:
        pdf_directory = settings.PDF_DIRECTORY

        if not pdf_directory.exists():
            result = {"documents": []}
            print(f"✅ Directory doesn't exist case: {result}")
            return True

        pdf_files = [f.name for f in pdf_directory.glob("*.pdf")]

        result = {"documents": pdf_files, "count": len(pdf_files)}

        print(f"✅ Simulated route result: {result}")
        return True

    except Exception as e:
        print(f"❌ Route logic simulation failed: {e}")
        import traceback

        traceback.print_exc()
        return False


def test_config():
    """Test configuration access."""
    print("\n🔍 Testing configuration...")

    try:
        print(f"📁 PDF_DIRECTORY: {settings.PDF_DIRECTORY}")
        print(f"🔧 OPENAI_API_KEY set: {'Yes' if settings.OPENAI_API_KEY else 'No'}")
        print(f"🔧 QDRANT_URL: {settings.QDRANT_URL}")
        print(f"🔧 API_TITLE: {settings.API_TITLE}")
        return True
    except Exception as e:
        print(f"❌ Config access failed: {e}")
        return False


if __name__ == "__main__":
    print("🚀 Minimal Documents Route Debug")
    print("=" * 50)

    tests = [
        ("Configuration", test_config),
        ("Imports", test_imports),
        ("Path Access", test_path_access),
        ("Route Logic Simulation", test_route_logic_simulation),
    ]

    results = []

    for test_name, test_func in tests:
        print(f"\n{'=' * 20} {test_name} {'=' * 20}")
        success = test_func()
        results.append((test_name, success))

    print("\n" + "=" * 50)
    print("📊 SUMMARY")
    print("=" * 50)

    for test_name, success in results:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{status} | {test_name}")

    all_passed = all(success for _, success in results)

    if all_passed:
        print("\n🎉 All tests passed! The issue might be server-side.")
        print("💡 Try restarting your FastAPI server.")
    else:
        failed_tests = [name for name, success in results if not success]
        print(f"\n⚠️ Some tests failed: {failed_tests}")
