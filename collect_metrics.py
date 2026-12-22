"""
Simple Metrics Collection Script
=================================
This script collects basic performance metrics for the PM Copilot chatbot
without requiring Inspect AI. Good for quick testing.

Usage:
    python3 collect_metrics.py
"""

import time
import json
from pathlib import Path

# Import the RAG pipeline from chatbot.py
import sys
sys.path.insert(0, str(Path(__file__).parent))

# We'll import after setting up the path
import os
import re
import yaml
import ollama
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma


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


def setup_rag():
    """Setup the RAG pipeline."""
    embedding_function = OllamaEmbeddings(model="nomic-embed-text")
    CHROMA_PATH = "chroma_db"

    if not os.path.exists(CHROMA_PATH):
        raise FileNotFoundError(
            f"ChromaDB not found. Run chatbot.py once first to build the database."
        )

    print(f"✅ Loading ChromaDB from '{CHROMA_PATH}'...")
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
            sources.append({"guest": guest, "title": title, "date": date})
        return "\n\n".join(context_parts), sources

    def query_llm(question, context):
        system_prompt = (
            "You are a knowledgeable PM Copilot. "
            "Answer the user's question using ONLY the podcast transcript excerpts provided. "
            "For each key point in your answer, cite the guest and episode title in brackets. "
            "If the excerpts do not contain enough information to answer the question, "
            "say so clearly and suggest what to search for instead. "
            "Do not use any knowledge outside the provided excerpts."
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

    def rag_pipeline(question):
        context, sources = retrieve_context(question)
        answer = query_llm(question, context)
        return {"answer": answer, "sources": sources}

    return rag_pipeline


def count_citations(answer):
    """Count citations in the answer."""
    return len(re.findall(r'\[.*?\]', answer))


def check_citation_match(answer, sources):
    """Check if citations match retrieved sources."""
    citations = re.findall(r'\[(.*?)\]', answer)
    if not citations:
        return 0, 0

    source_guests = [s["guest"] for s in sources]
    matched = 0

    for citation in citations:
        for guest in source_guests:
            if guest.lower() in citation.lower():
                matched += 1
                break

    return matched, len(citations)


def main():
    print("\n" + "="*80)
    print("PM COPILOT - METRICS COLLECTION")
    print("="*80 + "\n")

    # Setup
    rag_pipeline = setup_rag()
    print("✅ RAG pipeline ready!\n")

    # Results storage
    results = []
    total_response_time = 0
    total_citations = 0
    total_citation_matches = 0
    total_citation_count = 0

    # Run tests
    print(f"Running {len(TEST_QUESTIONS)} test queries...\n")

    for i, question in enumerate(TEST_QUESTIONS, 1):
        print(f"[{i}/{len(TEST_QUESTIONS)}] Testing: {question[:60]}...")

        # Time the query
        start_time = time.time()
        result = rag_pipeline(question)
        response_time = time.time() - start_time

        answer = result["answer"]
        sources = result["sources"]

        # Calculate metrics
        num_citations = count_citations(answer)
        matched, total = check_citation_match(answer, sources)

        # Store results
        results.append({
            "question": question,
            "answer": answer,
            "response_time": response_time,
            "answer_length": len(answer),
            "num_sources": len(sources),
            "num_citations": num_citations,
            "citation_matches": matched,
            "citation_total": total,
        })

        total_response_time += response_time
        total_citations += num_citations
        total_citation_matches += matched
        total_citation_count += total

        print(f"  ✓ Response time: {response_time:.2f}s")
        print(f"  ✓ Answer length: {len(answer)} chars")
        print(f"  ✓ Citations: {num_citations} ({matched}/{total} matched sources)")
        print()

    # Calculate averages
    avg_response_time = total_response_time / len(TEST_QUESTIONS)
    avg_answer_length = sum(r["answer_length"] for r in results) / len(results)
    citation_accuracy = (total_citation_matches / total_citation_count * 100) if total_citation_count > 0 else 0

    # Print summary
    print("\n" + "="*80)
    print("SUMMARY METRICS")
    print("="*80)
    print(f"\n📊 Performance Metrics:")
    print(f"  • Average Response Time: {avg_response_time:.2f}s")
    print(f"  • Average Answer Length: {avg_answer_length:.0f} characters")
    print(f"  • Total Queries: {len(TEST_QUESTIONS)}")
    print(f"\n📚 Citation Metrics:")
    print(f"  • Total Citations: {total_citations}")
    print(f"  • Citation Accuracy: {citation_accuracy:.1f}% ({total_citation_matches}/{total_citation_count} matched)")
    print(f"  • Average Citations per Answer: {total_citations / len(TEST_QUESTIONS):.1f}")

    # Save detailed results
    output_file = "evaluation_results.json"
    with open(output_file, "w") as f:
        json.dump({
            "summary": {
                "avg_response_time": avg_response_time,
                "avg_answer_length": avg_answer_length,
                "total_queries": len(TEST_QUESTIONS),
                "total_citations": total_citations,
                "citation_accuracy": citation_accuracy,
            },
            "detailed_results": results
        }, f, indent=2)

    print(f"\n💾 Detailed results saved to: {output_file}")

    # Print sample answers for manual review
    print("\n" + "="*80)
    print("SAMPLE ANSWERS (for manual quality review)")
    print("="*80)

    for i in [0, 4, 8]:  # Show 3 sample answers
        r = results[i]
        print(f"\n📝 Question {i+1}: {r['question']}")
        print(f"\n💬 Answer:\n{r['answer'][:500]}{'...' if len(r['answer']) > 500 else ''}")
        print(f"\n⏱️  Response Time: {r['response_time']:.2f}s")
        print("-" * 80)

    print("\n✅ Evaluation complete!")
    print(f"\nNext steps:")
    print(f"1. Review the answers above and rate their quality (1-10)")
    print(f"2. Use these metrics in your m4.qmd report")
    print(f"3. Check {output_file} for full details")
    print("\n")


if __name__ == "__main__":
    main()
