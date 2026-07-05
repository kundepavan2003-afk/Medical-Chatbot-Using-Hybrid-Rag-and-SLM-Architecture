#!/usr/bin/env python3
"""Test script to debug explanation generation"""

import sys
from pathlib import Path

# Add the project directory to path
sys.path.insert(0, str(Path(__file__).parent))

from rag_utils import retrieve_disease_info, explain_query_docs

# Test query
query = "What are the symptoms of flu?"

print("=" * 60)
print("Testing Explanation Generation")
print("=" * 60)

# Step 1: Retrieve documents
print("\n1. Retrieving disease information...")
docs = retrieve_disease_info(query, top_k=3)
print(f"   Retrieved {len(docs)} documents")
for i, doc in enumerate(docs):
    print(f"   Doc {i}: {doc[:100]}...")

# Step 2: Generate explanations
print("\n2. Generating explanations...")
try:
    explanation = explain_query_docs(query, docs)
    print(f"   ✓ Explanation generated successfully")
    
    # Step 3: Check the structure
    print("\n3. Explanation structure:")
    print(f"   Query: {explanation.get('query', 'N/A')}")
    print(f"   Summary: {explanation.get('summary', 'N/A')}")
    
    explanations_list = explanation.get('explanations', [])
    print(f"\n   Found {len(explanations_list)} explanations")

except Exception as e:
    print(f"   ✗ Error during explanation generation:")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
