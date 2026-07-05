#!/usr/bin/env python
"""Test script to verify phi3:mini model is working with the medical chatbot."""

import sys
import ollama
from rag_utils import retrieve_disease_info

def test_model_availability():
    """Check if phi3:mini model is available."""
    print("\n🔍 Checking phi3:mini model availability...")
    try:
        # List available models
        models = ollama.list()
        available_models = [m['name'] for m in models.get('models', [])]
        print(f"Available models: {available_models}")
        
        if any('phi3:mini' in m for m in available_models):
            print("✅ phi3:mini model is installed!")
            return True
        else:
            print("❌ phi3:mini model not found. Pulling...")
            ollama.pull('phi3:mini')
            print("✅ phi3:mini model pulled successfully!")
            return True
    except Exception as e:
        print(f"❌ Error checking model: {e}")
        return False

def test_rag_retrieval():
    """Test RAG retrieval system."""
    print("\n🔍 Testing RAG retrieval...")
    try:
        test_query = "What are symptoms of diabetes?"
        docs = retrieve_disease_info(test_query, top_k=2)
        if docs:
            print(f"✅ RAG retrieval working! Found {len(docs)} documents")
            print(f"   Sample: {docs[0][:100]}...")
            return True
        else:
            print("⚠️  No documents retrieved")
            return False
    except Exception as e:
        print(f"❌ RAG retrieval error: {e}")
        return False

def test_model_response():
    """Test actual model response."""
    print("\n🔍 Testing phi3:mini model response...")
    try:
        test_prompt = "What is diabetes?"
        
        response = ollama.chat(
            model="phi3:mini",
            messages=[{"role": "user", "content": test_prompt}]
        )
        
        reply = response["message"]["content"]
        if reply:
            print(f"✅ Model response received!")
            print(f"   Response: {reply[:150]}...")
            return True
        else:
            print("❌ Empty model response")
            return False
    except Exception as e:
        print(f"❌ Model error: {e}")
        return False

def test_full_pipeline():
    """Test the complete chatbot pipeline."""
    print("\n🔍 Testing full chatbot pipeline...")
    try:
        query = "What are the symptoms of heart disease?"
        print(f"   Query: {query}")
        
        # RAG retrieval
        docs = retrieve_disease_info(query, top_k=3)
        context = "\n".join(docs)
        
        # Build prompt
        prompt = f"""
You are a helpful medical assistant.

Rules:
- Answer in 2 to 3 sentences only.
- Do NOT repeat the question.

Context:
{context}

Question:
{query}
"""
        
        # Get model response
        response = ollama.chat(
            model="phi3:mini",
            messages=[{"role": "user", "content": prompt}]
        )
        
        reply = response["message"]["content"].strip()
        print(f"✅ Full pipeline working!")
        print(f"   Bot response: {reply[:150]}...")
        return True
    except Exception as e:
        print(f"❌ Pipeline error: {e}")
        return False

if __name__ == "__main__":
    print("=" * 50)
    print("🩺 Medical Chatbot - phi3:mini Verification")
    print("=" * 50)
    
    results = []
    results.append(("Model Availability", test_model_availability()))
    results.append(("RAG Retrieval", test_rag_retrieval()))
    results.append(("Model Response", test_model_response()))
    results.append(("Full Pipeline", test_full_pipeline()))
    
    print("\n" + "=" * 50)
    print("📊 Test Summary")
    print("=" * 50)
    for test_name, passed in results:
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{test_name}: {status}")
    
    all_passed = all(r[1] for r in results)
    print("=" * 50)
    if all_passed:
        print("🎉 All tests passed! Your chatbot is ready with phi3:mini")
    else:
        print("⚠️  Some tests failed. Please check the errors above.")
    print("=" * 50 + "\n")
    
    sys.exit(0 if all_passed else 1)
