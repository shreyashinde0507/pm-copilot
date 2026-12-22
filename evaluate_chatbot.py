"""
PM Copilot Evaluation using Inspect AI
=======================================
This script evaluates the PM Copilot RAG chatbot using the Inspect AI framework.

Installation:
    pip install inspect-ai

Usage:
    inspect eval evaluate_chatbot.py --log-dir eval_logs

Prerequisites:
    - Ollama must be running (ollama serve)
    - ChromaDB must be built (run chatbot.py once first)
    - lennys-podcast-transcripts repo must be cloned
"""

import time
import os
import re
from pathlib import Path
from typing import Any

# Inspect AI imports
from inspect_ai import Task, task, eval
from inspect_ai.dataset import Sample, MemoryDataset
from inspect_ai.scorer import (
    Score,
    Target,
    scorer,
    accuracy,
    stderr,
    model_graded_fact,
)
from inspect_ai.solver import (
    Solver,
    TaskState,
    solver,
    Generate,
)
from inspect_ai.model import ChatMessageUser, get_model

# Import the RAG pipeline from your chatbot
import sys
sys.path.insert(0, str(Path(__file__).parent))

# Import components from chatbot.py
import yaml
import ollama
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma


# ═══════════════════════════════════════════════════════════════════════════
# SETUP: Load RAG Components
# ═══════════════════════════════════════════════════════════════════════════

def setup_rag_pipeline():
    """Initialize the RAG pipeline components (same as chatbot.py)."""

    # Load embeddings and vector store
    embedding_function = OllamaEmbeddings(model="nomic-embed-text")
    CHROMA_PATH = "chroma_db"

    if not os.path.exists(CHROMA_PATH):
        raise FileNotFoundError(
            f"ChromaDB not found at '{CHROMA_PATH}'. "
            "Run chatbot.py once to build the vector database first."
        )

    print(f"Loading ChromaDB from '{CHROMA_PATH}'...")
    vectorstore = Chroma(
        collection_name="lennys_podcast",
        embedding_function=embedding_function,
        persist_directory=CHROMA_PATH,
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

    def retrieve_context(question):
        """Retrieve top-k relevant chunks."""
        results = retriever.invoke(question)
        context_parts = []
        sources = []

        for doc in results:
            guest = doc.metadata.get("guest", "Unknown")
            title = doc.metadata.get("title", "Unknown Episode")
            date = doc.metadata.get("publish_date", "")
            source_label = f"[{guest} — \"{title}\" ({date})]"
            context_parts.append(f"{source_label}\n{doc.page_content}")
            sources.append({
                "guest": guest,
                "title": title,
                "date": date,
                "content": doc.page_content
            })

        return "\n\n".join(context_parts), sources

    def query_llm(question, context):
        """Query the local LLM via Ollama."""
        system_prompt = (
            "You are a knowledgeable PM Copilot. "
            "Answer the user's question using ONLY the podcast transcript excerpts provided. "
            "For each key point in your answer, cite the guest and episode title in brackets. "
            "If the excerpts do not contain enough information to answer the question, "
            "say so clearly and suggest what to search for instead. "
            "Do not use any knowledge outside the provided excerpts."
        )
        formatted_prompt = (
            f"Question: {question}\n\n"
            f"Transcript excerpts:\n{context}"
        )
        response = ollama.chat(
            model="llama3.2:latest",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": formatted_prompt},
            ]
        )
        response_content = response["message"]["content"]
        final_answer = re.sub(
            r"<think>.*?</think>", "", response_content, flags=re.DOTALL
        ).strip()
        return final_answer

    def rag_pipeline(question):
        """Full RAG pipeline: retrieve + generate."""
        context, sources = retrieve_context(question)
        answer = query_llm(question, context)
        return {
            "answer": answer,
            "sources": sources,
            "context": context
        }

    return rag_pipeline


# Initialize the RAG pipeline globally
rag_pipeline = setup_rag_pipeline()
print("✅ RAG pipeline loaded successfully!")


# ═══════════════════════════════════════════════════════════════════════════
# SOLVER: Custom RAG Solver
# ═══════════════════════════════════════════════════════════════════════════

@solver
def pm_copilot_solver():
    """Custom solver that uses the PM Copilot RAG pipeline."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        """Execute the RAG pipeline and store results."""

        # Get the user's question
        question = state.user_prompt.text

        # Measure response time
        start_time = time.time()
        result = rag_pipeline(question)
        response_time = time.time() - start_time

        # Store answer as model output
        state.output.completion = result["answer"]

        # Store metadata for scoring
        state.metadata["response_time"] = response_time
        state.metadata["sources"] = result["sources"]
        state.metadata["context"] = result["context"]
        state.metadata["answer_length"] = len(result["answer"])
        state.metadata["num_citations"] = len(re.findall(r'\[.*?\]', result["answer"]))

        return state

    return solve


# ═══════════════════════════════════════════════════════════════════════════
# SCORERS: Custom Evaluation Metrics
# ═══════════════════════════════════════════════════════════════════════════

@scorer(metrics=[accuracy(), stderr()])
def citation_accuracy():
    """Check if all citations in the answer match actual retrieved sources."""

    async def score(state: TaskState, target: Target) -> Score:
        answer = state.output.completion
        sources = state.metadata.get("sources", [])

        # Extract all citations from answer
        citations = re.findall(r'\[(.*?)\]', answer)

        if not citations:
            # No citations found
            return Score(
                value="C",
                explanation="No citations found in answer"
            )

        # Check if each citation matches a retrieved source
        source_guests = [s["guest"] for s in sources]
        source_titles = [s["title"] for s in sources]

        matched = 0
        for citation in citations:
            # Check if citation contains any guest name or episode title
            citation_matched = False
            for guest, title in zip(source_guests, source_titles):
                if guest.lower() in citation.lower() or any(
                    word.lower() in citation.lower()
                    for word in title.split()
                    if len(word) > 4
                ):
                    citation_matched = True
                    break

            if citation_matched:
                matched += 1

        accuracy_pct = (matched / len(citations)) * 100 if citations else 0

        if accuracy_pct == 100:
            grade = "C"  # Correct
        elif accuracy_pct >= 80:
            grade = "P"  # Partial
        else:
            grade = "I"  # Incorrect

        return Score(
            value=grade,
            explanation=f"Citation accuracy: {matched}/{len(citations)} citations matched sources ({accuracy_pct:.0f}%)"
        )

    return score


@scorer(metrics=[accuracy(), stderr()])
def grounding_check():
    """Verify that the answer only uses information from retrieved context."""

    async def score(state: TaskState, target: Target) -> Score:
        answer = state.output.completion
        context = state.metadata.get("context", "")

        # Check for common hallucination indicators
        hallucination_phrases = [
            "in general",
            "typically",
            "usually",
            "in my experience",
            "commonly",
            "it is known that",
            "research shows",
            "studies indicate",
        ]

        # Check if answer explicitly states insufficient information
        insufficient_info = any(phrase in answer.lower() for phrase in [
            "do not contain enough information",
            "excerpts do not",
            "not enough information",
            "cannot answer",
            "insufficient context"
        ])

        # Count hallucination indicators
        hallucination_count = sum(
            1 for phrase in hallucination_phrases
            if phrase in answer.lower()
        )

        # Check for citation presence
        has_citations = bool(re.search(r'\[.*?\]', answer))

        # Grading logic
        if insufficient_info:
            grade = "C"  # Correctly admits lack of info
            explanation = "Answer correctly indicates insufficient information in context"
        elif has_citations and hallucination_count == 0:
            grade = "C"  # Well-grounded answer
            explanation = "Answer appears well-grounded with citations and no hallucination indicators"
        elif has_citations and hallucination_count <= 2:
            grade = "P"  # Mostly grounded
            explanation = f"Answer has citations but {hallucination_count} potential generic statements"
        else:
            grade = "I"  # Likely hallucinated
            explanation = f"Answer lacks grounding: {hallucination_count} hallucination indicators, citations={has_citations}"

        return Score(
            value=grade,
            explanation=explanation
        )

    return score


@scorer(metrics=[accuracy(), stderr()])
def retrieval_quality():
    """Evaluate if retrieved chunks are relevant to the question."""

    async def score(state: TaskState, target: Target) -> Score:
        question = state.user_prompt.text
        sources = state.metadata.get("sources", [])

        if not sources:
            return Score(
                value="I",
                explanation="No sources retrieved"
            )

        # For each source, check if it contains question keywords
        question_keywords = set(
            word.lower()
            for word in re.findall(r'\b\w{4,}\b', question)
            if word.lower() not in ['what', 'how', 'should', 'best', 'about']
        )

        relevant_count = 0
        for source in sources:
            content_lower = source["content"].lower()
            # Check if at least 20% of keywords appear in chunk
            matches = sum(1 for kw in question_keywords if kw in content_lower)
            if matches >= len(question_keywords) * 0.2:
                relevant_count += 1

        relevance_pct = (relevant_count / len(sources)) * 100

        if relevance_pct >= 80:
            grade = "C"
        elif relevance_pct >= 60:
            grade = "P"
        else:
            grade = "I"

        return Score(
            value=grade,
            explanation=f"Retrieval quality: {relevant_count}/{len(sources)} chunks relevant ({relevance_pct:.0f}%)"
        )

    return score


@scorer(metrics=[accuracy(), stderr()])
def answer_quality():
    """Evaluate overall answer quality (completeness, clarity, actionability)."""

    async def score(state: TaskState, target: Target) -> Score:
        answer = state.output.completion
        question = state.user_prompt.text

        # Quality indicators
        has_citations = bool(re.search(r'\[.*?\]', answer))
        is_sufficient_length = len(answer) >= 150  # At least 150 chars
        has_specific_examples = any(word in answer.lower() for word in [
            'example', 'framework', 'metric', 'process', 'approach', 'method'
        ])
        has_actionable_advice = any(word in answer.lower() for word in [
            'should', 'can', 'recommend', 'suggest', 'consider', 'try', 'use'
        ])

        # Count quality points
        quality_score = sum([
            has_citations,
            is_sufficient_length,
            has_specific_examples,
            has_actionable_advice
        ])

        if quality_score >= 3:
            grade = "C"
            explanation = f"High quality answer ({quality_score}/4 quality indicators)"
        elif quality_score == 2:
            grade = "P"
            explanation = f"Moderate quality answer ({quality_score}/4 quality indicators)"
        else:
            grade = "I"
            explanation = f"Low quality answer ({quality_score}/4 quality indicators)"

        return Score(
            value=grade,
            explanation=explanation
        )

    return score


# ═══════════════════════════════════════════════════════════════════════════
# DATASET: Test Questions for PM Copilot
# ═══════════════════════════════════════════════════════════════════════════

PM_TEST_QUESTIONS = [
    {
        "question": "How should I prioritize features using the RICE framework?",
        "category": "prioritization",
        "expected_topics": ["reach", "impact", "confidence", "effort", "scoring"],
    },
    {
        "question": "What are the best practices for running user interviews?",
        "category": "user_research",
        "expected_topics": ["open-ended questions", "listening", "bias", "preparation"],
    },
    {
        "question": "How do I define and track North Star metrics?",
        "category": "metrics",
        "expected_topics": ["metric", "value", "leading indicator", "growth"],
    },
    {
        "question": "What's the difference between outcome vs output roadmaps?",
        "category": "roadmapping",
        "expected_topics": ["outcome", "output", "feature", "behavior", "result"],
    },
    {
        "question": "How do experienced PMs think about product-market fit?",
        "category": "product_strategy",
        "expected_topics": ["retention", "growth", "value", "customer", "market"],
    },
    {
        "question": "What growth loops work best for B2B SaaS products?",
        "category": "growth",
        "expected_topics": ["loop", "viral", "paid", "content", "sales"],
    },
    {
        "question": "How should I structure customer discovery interviews?",
        "category": "user_research",
        "expected_topics": ["problem", "customer", "questions", "discovery", "insights"],
    },
    {
        "question": "What are key onboarding metrics for SaaS?",
        "category": "metrics",
        "expected_topics": ["activation", "time to value", "aha moment", "retention"],
    },
    {
        "question": "How do I build a product roadmap?",
        "category": "roadmapping",
        "expected_topics": ["vision", "strategy", "themes", "timeline", "prioritization"],
    },
    {
        "question": "What frameworks help with feature prioritization?",
        "category": "prioritization",
        "expected_topics": ["RICE", "value", "effort", "impact", "framework"],
    },
]


def create_dataset():
    """Create an Inspect AI dataset from test questions."""
    samples = []

    for item in PM_TEST_QUESTIONS:
        samples.append(
            Sample(
                input=item["question"],
                target=item["category"],  # Use category as target for grouping
                metadata={
                    "category": item["category"],
                    "expected_topics": item["expected_topics"]
                }
            )
        )

    return MemoryDataset(samples)


# ═══════════════════════════════════════════════════════════════════════════
# TASK: Main Evaluation Task
# ═══════════════════════════════════════════════════════════════════════════

@task
def pm_copilot_evaluation():
    """
    Comprehensive evaluation of the PM Copilot RAG chatbot.

    Evaluates:
    - Citation accuracy (all citations match sources)
    - Grounding (answers only use retrieved context)
    - Retrieval quality (chunks relevant to question)
    - Answer quality (completeness, clarity, actionability)
    - Performance metrics (response time, answer length)
    """
    return Task(
        dataset=create_dataset(),
        solver=pm_copilot_solver(),
        scorer=[
            citation_accuracy(),
            grounding_check(),
            retrieval_quality(),
            answer_quality(),
        ],
    )


# ═══════════════════════════════════════════════════════════════════════════
# MAIN: Run Evaluation
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n" + "="*80)
    print("PM COPILOT EVALUATION using Inspect AI")
    print("="*80)
    print("\nTo run this evaluation:")
    print("  inspect eval evaluate_chatbot.py --log-dir eval_logs")
    print("\nTo view results:")
    print("  inspect view eval_logs")
    print("="*80 + "\n")
