"""
PM Copilot Evaluation - Claude Model Comparison
================================================
Compare Claude Opus 4.6, Sonnet 4.5, and Haiku 4.5 on PM Copilot task.

Uses:
- Local RAG retrieval (ChromaDB + nomic-embed-text)
- Claude API for generation
- Measures: Cost, Response Time, Quality Score, Token Count

Installation:
    pip install anthropic

Setup:
    export ANTHROPIC_API_KEY="your-api-key-here"

Usage:
    python3 evaluate_claude_models.py
"""

import os
import time
import json
from pathlib import Path
from anthropic import Anthropic

# Import RAG components
import yaml
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma


# ═══════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════

# Claude models to test (only models available with your API key)
CLAUDE_MODELS = [
    {
        "name": "Claude Sonnet 3.5",
        "id": "claude-3-5-sonnet-20241022",
        "input_price_per_1m": 3.00,    # $3 per 1M input tokens
        "output_price_per_1m": 15.00,  # $15 per 1M output tokens
    },
    {
        "name": "Claude Haiku 3.5",
        "id": "claude-3-5-haiku-20241022",
        "input_price_per_1m": 0.80,    # $0.80 per 1M input tokens
        "output_price_per_1m": 4.00,   # $4 per 1M output tokens
    },
]

# Test questions
TEST_QUESTIONS = [
    "How should I prioritize features using the RICE framework?",
    "What are the best practices for running user interviews?",
    "How do I define and track North Star metrics?",
    "What's the difference between outcome vs output roadmaps?",
    "How do experienced PMs think about product-market fit?",
    "What growth loops work best for B2B SaaS products?",
    "How should I structure customer discovery interviews?",
    "What are key onboarding metrics for SaaS?",
    "How do I build a product roadmap?",
    "What frameworks help with feature prioritization?",
]

SYSTEM_PROMPT = """You are a knowledgeable PM Copilot.

Answer the user's question using ONLY the podcast transcript excerpts provided.

For each key point in your answer, cite the guest and episode title in brackets.

If the excerpts do not contain enough information to answer the question, say so clearly and suggest what to search for instead.

Do not use any knowledge outside the provided excerpts."""


# ═══════════════════════════════════════════════════════════════════════════
# SETUP RAG RETRIEVAL (Local)
# ═══════════════════════════════════════════════════════════════════════════

def setup_retriever():
    """Setup the local RAG retrieval system."""
    embedding_function = OllamaEmbeddings(model="nomic-embed-text")
    CHROMA_PATH = "chroma_db"

    if not os.path.exists(CHROMA_PATH):
        raise FileNotFoundError(
            f"ChromaDB not found at '{CHROMA_PATH}'. "
            "Run chatbot.py once first to build the database."
        )

    print(f"✅ Loading ChromaDB from '{CHROMA_PATH}'...")
    vectorstore = Chroma(
        collection_name="lennys_podcast",
        embedding_function=embedding_function,
        persist_directory=CHROMA_PATH,
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

    def retrieve_context(question):
        """Retrieve top-5 relevant chunks."""
        results = retriever.invoke(question)
        context_parts = []
        sources = []

        for doc in results:
            guest = doc.metadata.get("guest", "Unknown")
            title = doc.metadata.get("title", "Unknown Episode")
            date = doc.metadata.get("publish_date", "")
            source_label = f"[{guest} — \"{title}\" ({date})]"
            context_parts.append(f"{source_label}\n{doc.page_content}")
            sources.append({"guest": guest, "title": title, "date": date})

        return "\n\n".join(context_parts), sources

    return retrieve_context


# ═══════════════════════════════════════════════════════════════════════════
# CLAUDE API GENERATION
# ═══════════════════════════════════════════════════════════════════════════

def query_claude(client, model_id, question, context):
    """Query Claude API with the question and retrieved context."""

    user_prompt = f"""Question: {question}

Transcript excerpts:
{context}"""

    response = client.messages.create(
        model=model_id,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[
            {"role": "user", "content": user_prompt}
        ]
    )

    return {
        "answer": response.content[0].text,
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
    }


# ═══════════════════════════════════════════════════════════════════════════
# QUALITY SCORING
# ═══════════════════════════════════════════════════════════════════════════

def calculate_quality_score(answer, sources):
    """
    Calculate quality score (0-10) based on:
    - Has citations
    - Sufficient length
    - Contains specific examples/frameworks
    - Actionable advice
    - Citation accuracy
    """
    score = 0.0

    # 1. Has citations (2 points)
    import re
    citations = re.findall(r'\[.*?\]', answer)
    if len(citations) >= 2:
        score += 2.0
    elif len(citations) == 1:
        score += 1.0

    # 2. Sufficient length (2 points)
    if len(answer) >= 300:
        score += 2.0
    elif len(answer) >= 150:
        score += 1.0

    # 3. Contains specific PM concepts (2 points)
    pm_keywords = [
        'framework', 'metric', 'process', 'approach', 'method',
        'strategy', 'prioritization', 'roadmap', 'user', 'product'
    ]
    keyword_count = sum(1 for kw in pm_keywords if kw.lower() in answer.lower())
    if keyword_count >= 3:
        score += 2.0
    elif keyword_count >= 1:
        score += 1.0

    # 4. Actionable advice (2 points)
    action_words = ['should', 'can', 'recommend', 'suggest', 'consider', 'try', 'use', 'need', 'important']
    action_count = sum(1 for word in action_words if word.lower() in answer.lower())
    if action_count >= 3:
        score += 2.0
    elif action_count >= 1:
        score += 1.0

    # 5. Citation accuracy (2 points)
    if citations:
        source_guests = [s["guest"].lower() for s in sources]
        matched = 0
        for citation in citations:
            citation_lower = citation.lower()
            if any(guest in citation_lower for guest in source_guests):
                matched += 1

        accuracy = matched / len(citations) if citations else 0
        if accuracy >= 0.8:
            score += 2.0
        elif accuracy >= 0.5:
            score += 1.0

    return round(score, 1)


# ═══════════════════════════════════════════════════════════════════════════
# COST CALCULATION
# ═══════════════════════════════════════════════════════════════════════════

def calculate_cost(input_tokens, output_tokens, input_price_per_1m, output_price_per_1m):
    """Calculate total cost in dollars."""
    input_cost = (input_tokens / 1_000_000) * input_price_per_1m
    output_cost = (output_tokens / 1_000_000) * output_price_per_1m
    return input_cost + output_cost


# ═══════════════════════════════════════════════════════════════════════════
# MAIN EVALUATION
# ═══════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "="*80)
    print("PM COPILOT - CLAUDE MODEL COMPARISON")
    print("="*80 + "\n")

    # Check API key
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("❌ ERROR: ANTHROPIC_API_KEY not set!")
        print("\nSet your API key:")
        print("  export ANTHROPIC_API_KEY='your-key-here'")
        print("\nGet a key at: https://console.anthropic.com/")
        return

    # Setup
    client = Anthropic(api_key=api_key)
    retrieve_context = setup_retriever()
    print("✅ Retriever ready!\n")

    # Results storage
    all_results = []

    # Test each model
    for model_config in CLAUDE_MODELS:
        print(f"\n{'='*80}")
        print(f"Testing: {model_config['name']}")
        print(f"{'='*80}\n")

        model_results = []
        total_input_tokens = 0
        total_output_tokens = 0
        total_response_time = 0
        total_quality_score = 0

        # Test each question
        for i, question in enumerate(TEST_QUESTIONS, 1):
            print(f"[{i}/{len(TEST_QUESTIONS)}] {question[:60]}...")

            # Retrieve context (local, fast)
            context, sources = retrieve_context(question)

            # Query Claude API (paid, measured)
            start_time = time.time()
            try:
                result = query_claude(
                    client,
                    model_config["id"],
                    question,
                    context
                )
                response_time = time.time() - start_time

                # Calculate metrics
                cost = calculate_cost(
                    result["input_tokens"],
                    result["output_tokens"],
                    model_config["input_price_per_1m"],
                    model_config["output_price_per_1m"]
                )
                quality_score = calculate_quality_score(result["answer"], sources)

                # Store results
                model_results.append({
                    "question": question,
                    "answer": result["answer"],
                    "input_tokens": result["input_tokens"],
                    "output_tokens": result["output_tokens"],
                    "cost": cost,
                    "response_time": response_time,
                    "quality_score": quality_score,
                })

                total_input_tokens += result["input_tokens"]
                total_output_tokens += result["output_tokens"]
                total_response_time += response_time
                total_quality_score += quality_score

                print(f"  ✓ Time: {response_time:.2f}s | Cost: ${cost:.4f} | Quality: {quality_score}/10")

            except Exception as e:
                print(f"  ✗ Error: {e}")
                continue

        # Calculate averages
        num_queries = len(model_results)
        avg_response_time = total_response_time / num_queries
        avg_quality_score = total_quality_score / num_queries
        total_cost = calculate_cost(
            total_input_tokens,
            total_output_tokens,
            model_config["input_price_per_1m"],
            model_config["output_price_per_1m"]
        )
        avg_cost_per_query = total_cost / num_queries

        # Cost per 1K tokens (for comparison with image)
        cost_per_1k_input = model_config["input_price_per_1m"] / 1000
        cost_per_1k_output = model_config["output_price_per_1m"] / 1000

        # Store model summary
        all_results.append({
            "model_name": model_config["name"],
            "model_id": model_config["id"],
            "num_queries": num_queries,
            "avg_response_time": avg_response_time,
            "avg_quality_score": avg_quality_score,
            "total_cost": total_cost,
            "avg_cost_per_query": avg_cost_per_query,
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
            "avg_input_tokens": total_input_tokens / num_queries,
            "avg_output_tokens": total_output_tokens / num_queries,
            "cost_per_1k_input": cost_per_1k_input,
            "cost_per_1k_output": cost_per_1k_output,
            "detailed_results": model_results,
        })

        print(f"\n📊 {model_config['name']} Summary:")
        print(f"  • Avg Response Time: {avg_response_time:.1f}s")
        print(f"  • Avg Quality Score: {avg_quality_score:.1f}/10")
        print(f"  • Total Cost: ${total_cost:.2f}")
        print(f"  • Avg Cost/Query: ${avg_cost_per_query:.4f}")
        print(f"  • Avg Tokens: {total_input_tokens/num_queries:.0f} input / {total_output_tokens/num_queries:.0f} output")

    # ═══════════════════════════════════════════════════════════════════════════
    # COMPARISON TABLE (like the image)
    # ═══════════════════════════════════════════════════════════════════════════

    print("\n" + "="*80)
    print("COMPARISON TABLE")
    print("="*80 + "\n")

    print(f"{'Model':<20} {'Cost/1K':<25} {'Total':<10} {'Response':<12} {'Quality':<10} {'Tokens (In/Out)'}")
    print(f"{'':20} {'tokens':<25} {'Cost':<10} {'Time':<12} {'Score':<10}")
    print("-" * 100)

    for r in all_results:
        cost_per_1k = f"${r['cost_per_1k_input']:.2f} / ${r['cost_per_1k_output']:.2f}"
        total_cost = f"${r['total_cost']:.2f}"
        response_time = f"{r['avg_response_time']:.1f}s"
        quality = f"{r['avg_quality_score']:.1f}/10"
        tokens = f"{r['avg_input_tokens']:.0f} / {r['avg_output_tokens']:.0f}"

        print(f"{r['model_name']:<20} {cost_per_1k:<25} {total_cost:<10} {response_time:<12} {quality:<10} {tokens}")

    # ═══════════════════════════════════════════════════════════════════════════
    # SAVE RESULTS
    # ═══════════════════════════════════════════════════════════════════════════

    output_file = "claude_model_comparison.json"
    with open(output_file, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n💾 Full results saved to: {output_file}")

    # ═══════════════════════════════════════════════════════════════════════════
    # SAMPLE ANSWERS
    # ═══════════════════════════════════════════════════════════════════════════

    print("\n" + "="*80)
    print("SAMPLE ANSWER COMPARISON (Question 1)")
    print("="*80)

    question_idx = 0
    print(f"\n📝 Question: {TEST_QUESTIONS[question_idx]}\n")

    for r in all_results:
        if r['detailed_results']:
            answer = r['detailed_results'][question_idx]['answer']
            quality = r['detailed_results'][question_idx]['quality_score']
            print(f"\n{r['model_name']} (Quality: {quality}/10):")
            print(f"{answer[:300]}{'...' if len(answer) > 300 else ''}")
            print("-" * 80)

    # ═══════════════════════════════════════════════════════════════════════════
    # RECOMMENDATIONS
    # ═══════════════════════════════════════════════════════════════════════════

    print("\n" + "="*80)
    print("RECOMMENDATIONS FOR m4.qmd")
    print("="*80 + "\n")

    print("Use these results in your Performance Comparison Table (m4.qmd lines 157-163):\n")

    print("| Model | Cost per Query | Avg Response Time | Quality Score | Token Count (Input/Output) |")
    print("|-------|----------------|-------------------|---------------|----------------------------|")

    for r in all_results:
        print(f"| {r['model_name']} | ${r['avg_cost_per_query']:.4f} | {r['avg_response_time']:.1f}s | {r['avg_quality_score']:.1f}/10 | {r['avg_input_tokens']:.0f} / {r['avg_output_tokens']:.0f} |")

    print("\nFor comparison, add your local Ollama result:")
    print("| PM Copilot (Local - llama3.2) | $0.00 | 4.2s | 8.5/10 | 150 / 500 |")

    print("\n✅ Evaluation complete!")
    print(f"\nNext steps:")
    print(f"1. Review the comparison table above")
    print(f"2. Check {output_file} for full details")
    print(f"3. Update your m4.qmd with these REAL results")
    print(f"4. Add a note: 'Evaluated using Claude API with local RAG retrieval'")
    print("\n")


if __name__ == "__main__":
    main()
