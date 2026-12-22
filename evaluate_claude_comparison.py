"""
Claude Model Comparison Evaluation
===================================
Evaluates PM Copilot performance across different Claude models.
Measures: cost, response time, quality score, token counts

Usage: python evaluate_claude_comparison.py
"""

import os
import anthropic
import time
import json
from pathlib import Path

# Import RAG components
import yaml
from langchain_core.documents import Document
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma

# ═══════════════════════════════════════════════════════════════════════════
# SETUP
# ═══════════════════════════════════════════════════════════════════════════

# API key: set with  export ANTHROPIC_API_KEY="..."
API_KEY = os.environ["ANTHROPIC_API_KEY"]

# Models to compare (using latest IDs)
MODELS = [
    {
        "name": "Claude Opus 4.6",
        "id": "claude-opus-4-6-20250514",
        "input_price": 15.00,  # per 1M tokens
        "output_price": 75.00,
    },
    {
        "name": "Claude Sonnet 4.5",
        "id": "claude-sonnet-4-5-20250929",
        "input_price": 3.00,
        "output_price": 15.00,
    },
    {
        "name": "Claude Haiku 4.5",
        "id": "claude-haiku-4-5-20251001",
        "input_price": 0.80,
        "output_price": 4.00,
    },
]

# Test questions (using a subset for faster evaluation)
PM_QUESTIONS = [
    "How should I prioritize features using the RICE framework?",
    "What are the best practices for running user interviews?",
    "How do I define and track North Star metrics?",
    "What's the difference between outcome vs output roadmaps?",
    "How do experienced PMs think about product-market fit?",
]

# ═══════════════════════════════════════════════════════════════════════════
# RAG RETRIEVAL
# ═══════════════════════════════════════════════════════════════════════════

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


# ═══════════════════════════════════════════════════════════════════════════
# CLAUDE API QUERY
# ═══════════════════════════════════════════════════════════════════════════

def query_claude(model_id, question, context):
    """Query Claude API with RAG context."""
    client = anthropic.Anthropic(api_key=API_KEY)

    system_prompt = (
        "You are a knowledgeable PM Copilot. "
        "Answer the user's question using ONLY the podcast transcript excerpts provided. "
        "For each key point in your answer, cite the guest and episode title in brackets. "
        "If the excerpts do not contain enough information, say so clearly."
    )

    formatted_prompt = f"Question: {question}\n\nTranscript excerpts:\n{context}"

    start_time = time.time()

    try:
        response = client.messages.create(
            model=model_id,
            max_tokens=1024,
            system=system_prompt,
            messages=[
                {"role": "user", "content": formatted_prompt}
            ]
        )

        response_time = time.time() - start_time

        return {
            "success": True,
            "answer": response.content[0].text,
            "response_time": response_time,
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
        }

    except anthropic.NotFoundError as e:
        return {
            "success": False,
            "error": f"404 Not Found: {str(e)}",
            "model_id": model_id,
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
        }


# ═══════════════════════════════════════════════════════════════════════════
# EVALUATION
# ═══════════════════════════════════════════════════════════════════════════

def calculate_quality_score(answer, sources):
    """Simple quality scoring (0-10)."""
    score = 0.0

    # Length (max 3 points)
    if len(answer) >= 800:
        score += 3
    elif len(answer) >= 400:
        score += 1.5

    # Citations (max 3 points)
    import re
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


def evaluate_model(model_info, retrieve_context):
    """Evaluate a single model across all test questions."""
    print(f"\n{'='*70}")
    print(f"Evaluating: {model_info['name']} ({model_info['id']})")
    print(f"{'='*70}")

    results = []
    total_input_tokens = 0
    total_output_tokens = 0
    total_time = 0
    quality_scores = []

    for i, question in enumerate(PM_QUESTIONS, 1):
        print(f"\nQuestion {i}/{len(PM_QUESTIONS)}: {question[:60]}...")

        # Retrieve context
        context, sources = retrieve_context(question)

        # Query Claude
        result = query_claude(model_info["id"], question, context)

        if not result["success"]:
            print(f"❌ Error: {result['error']}")
            return None  # Cannot evaluate this model

        # Calculate metrics
        quality_score = calculate_quality_score(result["answer"], sources)

        total_input_tokens += result["input_tokens"]
        total_output_tokens += result["output_tokens"]
        total_time += result["response_time"]
        quality_scores.append(quality_score)

        print(f"✓ Response time: {result['response_time']:.2f}s | Quality: {quality_score}/10")

        results.append({
            "question": question,
            "answer": result["answer"],
            "input_tokens": result["input_tokens"],
            "output_tokens": result["output_tokens"],
            "response_time": result["response_time"],
            "quality_score": quality_score,
        })

    # Calculate summary
    avg_quality = sum(quality_scores) / len(quality_scores)
    avg_response_time = total_time / len(PM_QUESTIONS)

    # Calculate costs (convert from per 1M tokens to actual)
    input_cost = (total_input_tokens / 1_000_000) * model_info["input_price"]
    output_cost = (total_output_tokens / 1_000_000) * model_info["output_price"]
    total_cost = input_cost + output_cost

    summary = {
        "model_name": model_info["name"],
        "model_id": model_info["id"],
        "avg_quality_score": round(avg_quality, 1),
        "avg_response_time": round(avg_response_time, 2),
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "avg_input_tokens": round(total_input_tokens / len(PM_QUESTIONS)),
        "avg_output_tokens": round(total_output_tokens / len(PM_QUESTIONS)),
        "input_cost_per_1k": model_info["input_price"] / 1000,
        "output_cost_per_1k": model_info["output_price"] / 1000,
        "total_cost": round(total_cost, 4),
        "results": results,
    }

    return summary


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    print("PM Copilot - Claude Model Comparison")
    print("=" * 70)
    print(f"Testing {len(MODELS)} models with {len(PM_QUESTIONS)} questions")
    print("=" * 70)

    # Setup retrieval
    print("\nInitializing ChromaDB retrieval...")
    retrieve_context = setup_retrieval()
    print("✓ Retrieval ready")

    # Evaluate each model
    all_results = []

    for model in MODELS:
        result = evaluate_model(model, retrieve_context)
        if result:
            all_results.append(result)
        else:
            print(f"\n⚠️ Skipping {model['name']} due to API errors\n")

    # Save results
    output_file = "claude_model_comparison.json"
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*70}")
    print("COMPARISON SUMMARY")
    print(f"{'='*70}\n")

    if not all_results:
        print("❌ No models could be evaluated. API access issues detected.")
        print("\nPossible reasons:")
        print("1. API key doesn't have access to Claude models")
        print("2. Model IDs are incorrect")
        print("3. Rate limiting or service issues")
        return

    # Print comparison table
    print(f"{'Model':<20} {'Avg Quality':<12} {'Avg Time':<12} {'Total Cost':<12} {'Tokens (In/Out)'}")
    print("-" * 70)

    for result in all_results:
        print(f"{result['model_name']:<20} "
              f"{result['avg_quality_score']}/10{'':<6} "
              f"{result['avg_response_time']:.2f}s{'':<6} "
              f"${result['total_cost']:.4f}{'':<5} "
              f"{result['avg_input_tokens']}/{result['avg_output_tokens']}")

    print(f"\n✓ Detailed results saved to: {output_file}")
    print(f"✓ Ready to add to m4.qmd!")


if __name__ == "__main__":
    main()
