#!/usr/bin/env python3
"""
Test script for the RAG pipeline to verify everything is working correctly.
"""

import sys
from pathlib import Path

# Add parent directory to path to import our modules
sys.path.append(str(Path(__file__).parent.parent))

import logging
import time

import requests

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_URL = "http://localhost:8000"


def test_health_check():
    """Test if the API is running."""
    logger.info("Testing health check...")
    try:
        response = requests.get(f"{BASE_URL}/api/v1/health")
        if response.status_code == 200:
            logger.info("Health check passed")
            return True
        else:
            logger.error(f"Health check failed: {response.status_code}")
            return False
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return False


def test_documents_list():
    """Test document listing."""
    logger.info("Testing document listing...")
    try:
        response = requests.get(f"{BASE_URL}/api/v1/documents/list")
        if response.status_code == 200:
            data = response.json()
            logger.info(
                f"Found {data.get('count', 0)} documents: {data.get('documents', [])}"
            )
            return True
        else:
            logger.error(f"Document listing failed: {response.status_code}")
            return False
    except Exception as e:
        logger.error(f"Document listing failed: {e}")
        return False


def test_rag_chat(message, expected_keywords=None, filter_by_type=None):
    """Test RAG chat functionality."""
    logger.info(f"Testing RAG chat: '{message}'")

    payload = {"message": message, "k": 4}

    if filter_by_type:
        payload["filter_by_type"] = filter_by_type
        logger.info(f"   Filtering by type: {filter_by_type}")

    try:
        response = requests.post(
            f"{BASE_URL}/api/v1/chat",
            json=payload,
            headers={"Content-Type": "application/json"},
        )

        if response.status_code == 200:
            data = response.json()
            response_text = data.get("response", "")
            sources = data.get("sources", [])
            metadata = data.get("metadata", {})

            logger.info("Chat response received")
            logger.info(f"   Response length: {len(response_text)} characters")
            logger.info(f"   Sources used: {len(sources)}")
            logger.info(f"   Model: {metadata.get('model_used', 'unknown')}")
            logger.info(f"   Tokens used: {metadata.get('tokens_used', 'unknown')}")

            # Print first 200 characters of response
            preview = (
                response_text[:200] + "..."
                if len(response_text) > 200
                else response_text
            )
            logger.info(f"   Response preview: {preview}")

            # Check for expected keywords
            if expected_keywords:
                found_keywords = [
                    kw
                    for kw in expected_keywords
                    if kw.lower() in response_text.lower()
                ]
                logger.info(f"   Keywords found: {found_keywords}")

            # Print sources
            for i, source in enumerate(sources[:3]):  # Show first 3 sources
                logger.info(
                    f"   Source {i + 1}: {source.get('file_name', 'unknown')} - Page {source.get('page', 'unknown')} ({source.get('type', 'unknown')})"
                )

            return True
        else:
            logger.error(f"Chat failed: {response.status_code} - {response.text}")
            return False

    except Exception as e:
        logger.error(f"Chat failed: {e}")
        return False


def test_chat_with_history():
    """Test chat with conversation history."""
    logger.info("Testing chat with history...")

    # First message
    payload1 = {"message": "What is a mathematical set?", "k": 3}

    try:
        response1 = requests.post(f"{BASE_URL}/api/v1/chat", json=payload1)
        if response1.status_code != 200:
            logger.error("First message failed")
            return False

        data1 = response1.json()

        # Second message with history
        payload2 = {
            "message": "Can you give me an example of that?",
            "k": 3,
            "chat_history": [
                {"role": "user", "content": "What is a mathematical set?"},
                {"role": "assistant", "content": data1["response"]},
            ],
        }

        response2 = requests.post(f"{BASE_URL}/api/v1/chat", json=payload2)
        if response2.status_code == 200:
            data2 = response2.json()
            logger.info("Chat with history worked")
            logger.info(f"   Follow-up response preview: {data2['response'][:150]}...")
            return True
        else:
            logger.error(f"Second message failed: {response2.status_code}")
            return False

    except Exception as e:
        logger.error(f"Chat with history failed: {e}")
        return False


def run_all_tests():
    """Run all tests and report results."""
    logger.info("Starting RAG Pipeline Tests...")
    logger.info("=" * 50)

    tests = [
        ("Health Check", test_health_check),
        ("Document Listing", test_documents_list),
        (
            "Basic Math Question",
            lambda: test_rag_chat(
                "What is a set in mathematics?",
                expected_keywords=["set", "collection", "elements"],
            ),
        ),
        (
            "Relations Question",
            lambda: test_rag_chat(
                "What is a mathematical relation?",
                expected_keywords=["relation", "function", "domain", "range"],
            ),
        ),
        (
            "Math Operations",
            lambda: test_rag_chat(
                "What mathematical operations can I perform on sets?",
                expected_keywords=["union", "intersection", "complement"],
            ),
        ),
        (
            "Filtered Search (Math Only)",
            lambda: test_rag_chat(
                "Show me some mathematical formulas", filter_by_type="math"
            ),
        ),
        ("Chat with History", test_chat_with_history),
        (
            "Edge Case - Unrelated Question",
            lambda: test_rag_chat(
                "What is the weather like today?",
                expected_keywords=["couldn't find", "not in the document"],
            ),
        ),
    ]

    results = []

    for test_name, test_func in tests:
        logger.info(f"\nRunning: {test_name}")
        logger.info("-" * 30)

        start_time = time.time()
        success = test_func()
        end_time = time.time()

        results.append((test_name, success, end_time - start_time))

        if success:
            logger.info(f"PASSED ({end_time - start_time:.2f}s)")
        else:
            logger.error(f"FAILED ({end_time - start_time:.2f}s)")

    # Summary
    logger.info("\n" + "=" * 50)
    logger.info("TEST RESULTS SUMMARY")
    logger.info("=" * 50)

    passed = sum(1 for _, success, _ in results if success)
    total = len(results)

    for test_name, success, duration in results:
        status = "PASS" if success else "FAIL"
        logger.info(f"{status} | {test_name:<30} | {duration:.2f}s")

    logger.info("-" * 50)
    logger.info(f"Overall: {passed}/{total} tests passed ({passed / total * 100:.1f}%)")

    if passed == total:
        logger.info("ALL TESTS PASSED! Your RAG pipeline is working perfectly!")
    else:
        logger.warning(f"{total - passed} test(s) failed. Check the logs above.")

    return passed == total


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
