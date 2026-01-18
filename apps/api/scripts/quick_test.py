#!/usr/bin/env python3
"""
Quick test script to debug specific issues with the API
"""

import json
import sys
from pathlib import Path

import requests

# Add parent directory to path to import our modules
sys.path.append(str(Path(__file__).parent.parent))

from config import settings

BASE_URL = "http://localhost:8000"


def test_documents_debug():
    """Debug the documents listing issue."""
    print("🔍 Debugging documents route...")

    # Check if PDF directory exists
    pdf_dir = settings.PDF_DIRECTORY
    print(f"📁 PDF Directory: {pdf_dir}")
    print(f"📁 Directory exists: {pdf_dir.exists()}")

    if pdf_dir.exists():
        pdf_files = list(pdf_dir.glob("*.pdf"))
        print(f"📄 PDF files found: {[f.name for f in pdf_files]}")

    # Test the API endpoint
    try:
        response = requests.get(f"{BASE_URL}/api/v1/documents/list")
        print(f"🌐 Status Code: {response.status_code}")
        print(f"🌐 Response: {response.text}")

        if response.status_code == 200:
            data = response.json()
            print(f"✅ Success: {data}")
        else:
            print(f"❌ Error: {response.status_code}")

    except Exception as e:
        print(f"❌ Exception: {e}")


def test_simple_chat():
    """Test simple chat without filters."""
    print("\n🔍 Testing simple chat...")

    payload = {"message": "What is a set?", "k": 3}

    try:
        response = requests.post(
            f"{BASE_URL}/api/v1/chat",
            json=payload,
            headers={"Content-Type": "application/json"},
        )

        print(f"🌐 Status Code: {response.status_code}")

        if response.status_code == 200:
            data = response.json()
            print(f"✅ Response length: {len(data.get('response', ''))}")
            print(f"✅ Sources count: {len(data.get('sources', []))}")
        else:
            print(f"❌ Error: {response.text}")

    except Exception as e:
        print(f"❌ Exception: {e}")


def test_filtered_chat():
    """Test chat with filters."""
    print("\n🔍 Testing filtered chat...")

    payload = {
        "message": "Show me mathematical formulas",
        "k": 3,
        "filter_by_type": "math",
    }

    try:
        response = requests.post(
            f"{BASE_URL}/api/v1/chat",
            json=payload,
            headers={"Content-Type": "application/json"},
        )

        print(f"🌐 Status Code: {response.status_code}")

        if response.status_code == 200:
            data = response.json()
            print(f"✅ Filtered chat worked!")
            print(f"✅ Response length: {len(data.get('response', ''))}")
        else:
            print(f"❌ Error: {response.text}")

    except Exception as e:
        print(f"❌ Exception: {e}")


if __name__ == "__main__":
    print("🚀 Quick Debug Tests")
    print("=" * 40)

    test_documents_debug()
    test_simple_chat()
    test_filtered_chat()

    print("\n🏁 Debug tests complete!")
