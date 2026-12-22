"""
Add Claude Opus 4.6 to model comparison
"""

import os
import anthropic
import time
import json
import re
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma

# API key: set with  export ANTHROPIC_API_KEY="..."
API_KEY = os.environ["ANTHROPIC_API_KEY"]

# Try both possible Opus model IDs
OPUS_MODEL_IDS = [
    "claude-opus-4-6",  # Simplified ID
    "claude-opus-4-6-20250514",  # Full ID with date
]

# Test questions (same as other evaluations)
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

def try_opus_model(retrieve_context):
    """Try to evaluate Opus 4.6 with different model IDs."""

    for model_id in OPUS_MODEL_IDS:
        print(f"\n{'='*70}")
        print(f"Trying: Claude Opus 4.6 ({model_id})")
        print(f"{'='*70}")

        # Test with first question to see if model ID works
        test_question = PM_QUESTIONS[0]
        context, sources = retrieve_context(test_question)

        test_result = query_claude(model_id, test_question, context)

        if not test_result["success"]:
            print(f"❌ Failed with {model_id}: {test_result['error']}")
            continue

        # Model ID works! Run full evaluation
        print(f"✓ Model ID {model_id} works! Running full evaluation...")

        results = []
        total_input_tokens = 0
        total_output_tokens = 0
        total_time = test_result["response_time"]
        quality_scores = [calculate_quality_score(test_result["answer"], sources)]

        results.append({
            "question": test_question,
            "answer": test_result["answer"],
            "input_tokens": test_result["input_tokens"],
            "output_tokens": test_result["output_tokens"],
            "response_time": test_result["response_time"],
            "quality_score": quality_scores[0],
        })

        total_input_tokens += test_result["input_tokens"]
        total_output_tokens += test_result["output_tokens"]

        print(f"Question 1/5 ✓ Response time: {test_result['response_time']:.2f}s | Quality: {quality_scores[0]}/10")

        # Run remaining questions
        for i, question in enumerate(PM_QUESTIONS[1:], 2):
            print(f"\nQuestion {i}/5: {question[:60]}...")

            context, sources = retrieve_context(question)
            result = query_claude(model_id, question, context)

            if not result["success"]:
                print(f"❌ Error on question {i}: {result['error']}")
                return None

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

        # Opus 4.6 pricing
        input_cost = (total_input_tokens / 1_000_000) * 15.00
        output_cost = (total_output_tokens / 1_000_000) * 75.00
        total_cost = input_cost + output_cost

        summary = {
            "model_name": "Claude Opus 4.6",
            "model_id": model_id,
            "avg_quality_score": round(avg_quality, 1),
            "avg_response_time": round(avg_response_time, 2),
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
            "avg_input_tokens": round(total_input_tokens / len(PM_QUESTIONS)),
            "avg_output_tokens": round(total_output_tokens / len(PM_QUESTIONS)),
            "input_cost_per_1k": 15.00 / 1000,
            "output_cost_per_1k": 75.00 / 1000,
            "total_cost": round(total_cost, 4),
            "results": results,
        }

        return summary

    # None of the model IDs worked
    print(f"\n❌ Could not access Claude Opus 4.6 with any model ID")
    print("Your API key may not have access to Opus models.")
    return None

def main():
    print("Adding Claude Opus 4.6 to Model Comparison")
    print("="*70)

    # Setup retrieval
    print("\nInitializing ChromaDB retrieval...")
    retrieve_context = setup_retrieval()
    print("✓ Retrieval ready")

    # Try to evaluate Opus
    opus_result = try_opus_model(retrieve_context)

    if not opus_result:
        print("\n⚠️ Unable to add Opus 4.6 to comparison")
        return

    # Load existing results
    with open("all_models_comparison.json", 'r') as f:
        existing_results = json.load(f)

    # Add Opus to the beginning (premium model)
    all_results = [opus_result] + existing_results

    # Save updated results
    with open("all_models_comparison_with_opus.json", 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*70}")
    print("UPDATED COMPARISON SUMMARY")
    print(f"{'='*70}\n")

    # Print comparison table
    print(f"{'Model':<25} {'Avg Quality':<12} {'Avg Time':<12} {'Total Cost':<15} {'Tokens (In/Out)'}")
    print("-" * 85)

    for result in all_results:
        cost_str = f"${result['total_cost']:.4f}" if result['total_cost'] > 0 else "$0.00 (local)"
        print(f"{result['model_name']:<25} "
              f"{result['avg_quality_score']}/10{'':<6} "
              f"{result['avg_response_time']:.2f}s{'':<6} "
              f"{cost_str:<15} "
              f"{result['avg_input_tokens']}/{result['avg_output_tokens']}")

    print(f"\n✓ Updated comparison saved to: all_models_comparison_with_opus.json")

if __name__ == "__main__":
    main()
