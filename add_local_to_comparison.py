"""
Add local Ollama model to comparison
"""

import json
import time
import re
import ollama
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma

# Test questions (same as Claude evaluation)
PM_QUESTIONS = [
    "How should I prioritize features using the RICE framework?",
    "What are the best practices for running user interviews?",
    "How do I define and track North Star metrics?",
    "What's the difference between outcome vs output roadmaps?",
    "How do experienced PMs think about product-market fit?",
]

def setup_retrieval():
    """Setup ChromaDB retrieval."""
    embedding_function = OllamaEmbeddings(model="nomic-embed-text")
    CHROMA_PATH = "chroma_db"

    vectorstore = Chroma(
        collection_name="lennys_podcast",
        embedding_function=embedding_function,
        persist_directory=CHROMA_PATH,
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

    def retrieve_context(question):
        results = retriever.invoke(question)
        context_parts = []
        sources = []
        for doc in results:
            guest = doc.metadata.get("guest", "Unknown")
            title = doc.metadata.get("title", "Unknown Episode")
            date = doc.metadata.get("publish_date", "")
            source_label = f"[{guest} — \"{title}\" ({date})]"
            context_parts.append(f"{source_label}\n{doc.page_content}")
            sources.append({"guest": guest, "title": title})
        return "\n\n".join(context_parts), sources

    return retrieve_context

def calculate_quality_score(answer, sources):
    """Simple quality scoring (0-10)."""
    score = 0.0

    # Length (max 3 points)
    if len(answer) >= 800:
        score += 3
    elif len(answer) >= 400:
        score += 1.5

    # Citations (max 3 points)
    citations = re.findall(r'\[.*?\]', answer)
    if len(citations) >= 2:
        score += 3
    elif len(citations) >= 1:
        score += 1.5

    # PM concepts (max 2 points)
    pm_keywords = ['framework', 'metric', 'process', 'approach', 'strategy', 'prioritization']
    concept_count = sum(1 for kw in pm_keywords if kw.lower() in answer.lower())
    if concept_count >= 2:
        score += 2
    elif concept_count >= 1:
        score += 1

    # Actionable advice (max 2 points)
    action_words = ['should', 'can', 'recommend', 'suggest', 'consider']
    if any(word in answer.lower() for word in action_words):
        score += 2

    return round(score, 1)

def query_local_llm(question, context):
    """Query local Ollama LLM."""
    system_prompt = (
        "You are a knowledgeable PM Copilot. "
        "Answer the user's question using ONLY the podcast transcript excerpts provided. "
        "For each key point in your answer, cite the guest and episode title in brackets. "
        "If the excerpts do not contain enough information, say so clearly."
    )
    formatted_prompt = f"Question: {question}\n\nTranscript excerpts:\n{context}"

    response = ollama.chat(
        model="llama3.2:latest",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": formatted_prompt},
        ]
    )

    return response["message"]["content"].strip()

def evaluate_local_model(retrieve_context):
    """Evaluate local llama3.2 model."""
    print("\n" + "="*70)
    print("Evaluating: Local Llama 3.2 (Ollama)")
    print("="*70)

    results = []
    total_time = 0
    quality_scores = []

    for i, question in enumerate(PM_QUESTIONS, 1):
        print(f"\nQuestion {i}/{len(PM_QUESTIONS)}: {question[:60]}...")

        # Retrieve context
        context, sources = retrieve_context(question)

        # Query local LLM
        start_time = time.time()
        answer = query_local_llm(question, context)
        response_time = time.time() - start_time

        # Calculate metrics
        quality_score = calculate_quality_score(answer, sources)

        total_time += response_time
        quality_scores.append(quality_score)

        # Estimate tokens (rough approximation: 1 token ≈ 4 chars)
        input_tokens = len(context + question) // 4
        output_tokens = len(answer) // 4

        print(f"✓ Response time: {response_time:.2f}s | Quality: {quality_score}/10")

        results.append({
            "question": question,
            "answer": answer,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "response_time": response_time,
            "quality_score": quality_score,
        })

    # Calculate summary
    avg_quality = sum(quality_scores) / len(quality_scores)
    avg_response_time = total_time / len(PM_QUESTIONS)
    total_input_tokens = sum(r["input_tokens"] for r in results)
    total_output_tokens = sum(r["output_tokens"] for r in results)

    summary = {
        "model_name": "Local Llama 3.2",
        "model_id": "llama3.2:latest",
        "avg_quality_score": round(avg_quality, 1),
        "avg_response_time": round(avg_response_time, 2),
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "avg_input_tokens": round(total_input_tokens / len(PM_QUESTIONS)),
        "avg_output_tokens": round(total_output_tokens / len(PM_QUESTIONS)),
        "input_cost_per_1k": 0.0,  # Local is free
        "output_cost_per_1k": 0.0,
        "total_cost": 0.0,
        "results": results,
    }

    return summary

def main():
    print("Adding Local Llama 3.2 to Model Comparison")
    print("="*70)

    # Setup retrieval
    print("\nInitializing ChromaDB retrieval...")
    retrieve_context = setup_retrieval()
    print("✓ Retrieval ready")

    # Evaluate local model
    local_result = evaluate_local_model(retrieve_context)

    # Load existing Claude results
    with open("claude_model_comparison.json", 'r') as f:
        claude_results = json.load(f)

    # Combine all results
    all_results = claude_results + [local_result]

    # Save combined results
    with open("all_models_comparison.json", 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*70}")
    print("FULL COMPARISON SUMMARY")
    print(f"{'='*70}\n")

    # Print comparison table
    print(f"{'Model':<25} {'Avg Quality':<12} {'Avg Time':<12} {'Total Cost':<12} {'Tokens (In/Out)'}")
    print("-" * 80)

    for result in all_results:
        cost_str = f"${result['total_cost']:.4f}" if result['total_cost'] > 0 else "$0.00 (local)"
        print(f"{result['model_name']:<25} "
              f"{result['avg_quality_score']}/10{'':<6} "
              f"{result['avg_response_time']:.2f}s{'':<6} "
              f"{cost_str:<12} "
              f"{result['avg_input_tokens']}/{result['avg_output_tokens']}")

    print(f"\n✓ Full comparison saved to: all_models_comparison.json")

if __name__ == "__main__":
    main()
