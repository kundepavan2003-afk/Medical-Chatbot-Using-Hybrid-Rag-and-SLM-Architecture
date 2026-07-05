import concurrent.futures
import ollama
from rag_utils import retrieve_disease_info, explain_query_docs

executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)

print("\n🩺 Medical Chatbot Ready (type 'exit' to quit)\n")

while True:

    query = input("You: ")

    if query.lower() == "exit":
        break

    top_k = 3
    docs = retrieve_disease_info(query, top_k=top_k)
    context = "\n".join(docs)

    context = "\n".join(docs)

    prompt = f"""
You are a helpful medical assistant.

Use the following medical information to answer.

Context:
{context}

User Question:
{query}

Give a clear medical explanation.
"""

    response = ollama.chat(
        model="phi3:mini",
        messages=[{"role": "user", "content": prompt}]
    )
    reply = response["message"]["content"]

    print("\nBot:", reply)
    
    # Display explanation
    print("\n" + "=" * 60)
    print("📊 EXPLANATION SECTION:")
    print("=" * 60)
    
    try:
        explanation = explain_query_docs(query, docs)
        print(f"Summary: {explanation.get('summary', '')}\n")
        
        print("Document Relevance Analysis:")
        for exp in explanation.get('explanations', []):
            print(f"\n  📄 Document {exp.get('doc_index', '')}: Relevance Score = {exp.get('score', 0):.4f}")
            print(f"     Content: {exp.get('doc', '')[:80]}...")
            
            top_pos = exp.get('top_positive_tokens', [])
            if top_pos:
                tokens_str = ", ".join([f"{t} ({v:.3f})" for t, v in top_pos])
                print(f"     ✅ Top Positive Tokens: {tokens_str}")
            
            top_neg = exp.get('top_negative_tokens', [])
            if top_neg:
                tokens_str = ", ".join([f"{t} ({v:.3f})" for t, v in top_neg])
                print(f"     ❌ Top Negative Tokens: {tokens_str}")
    except Exception as e:
        print(f"Explanation generation failed: {e}")
    
    print("=" * 60 + "\n")