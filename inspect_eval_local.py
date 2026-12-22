"""
Inspect AI Evaluation - PM Copilot Local System
================================================
Rigorous evaluation using UK AISI's Inspect AI framework.

Run with: inspect eval inspect_eval_local.py
"""

from inspect_ai import Task, task, eval
from inspect_ai.dataset import Sample, MemoryDataset
from inspect_ai.scorer import Score, Target, scorer, accuracy, stderr
from inspect_ai.solver import TaskState, solver, Generate
from inspect_ai.model import ChatMessageUser

import re
import time
from pathlib import Path

# Import RAG components
import yaml
import ollama
from langchain_core.documents import Document
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma


# ═══════════════════════════════════════════════════════════════════════════
# SETUP RAG PIPELINE
# ═══════════════════════════════════════════════════════════════════════════

def setup_rag():
    """Setup the local RAG retrieval system."""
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

    def query_llm(question, context):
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

    return retrieve_context, query_llm


retrieve_context, query_llm = setup_rag()


# ═══════════════════════════════════════════════════════════════════════════
# SOLVER: PM Copilot Solver
# ═══════════════════════════════════════════════════════════════════════════

@solver
def pm_copilot_solver():
    """Custom solver using PM Copilot RAG pipeline."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        question = state.user_prompt.text

        # Run RAG pipeline
        start_time = time.time()
        context, sources = retrieve_context(question)
        answer = query_llm(question, context)
        response_time = time.time() - start_time

        # Store results
        state.output.completion = answer
        state.metadata["response_time"] = response_time
        state.metadata["sources"] = sources
        state.metadata["answer_length"] = len(answer)
        state.metadata["citations"] = len(re.findall(r'\[.*?\]', answer))

        return state

    return solve


# ═══════════════════════════════════════════════════════════════════════════
# SCORERS: Evaluation Metrics
# ═══════════════════════════════════════════════════════════════════════════

@scorer(metrics=[accuracy(), stderr()])
def citation_quality():
    """Score based on citation presence and accuracy."""

    async def score(state: TaskState, target: Target) -> Score:
        answer = state.output.completion
        sources = state.metadata.get("sources", [])
        citations = re.findall(r'\[.*?\]', answer)

        if not citations:
            return Score(value="I", explanation="No citations found")

        # Check if citations match sources
        source_guests = [s["guest"].lower() for s in sources]
        matched = sum(1 for c in citations if any(g in c.lower() for g in source_guests))
        accuracy_pct = (matched / len(citations)) * 100

        if accuracy_pct >= 80:
            grade = "C"
        elif accuracy_pct >= 50:
            grade = "P"
        else:
            grade = "I"

        return Score(
            value=grade,
            explanation=f"{matched}/{len(citations)} citations matched sources ({accuracy_pct:.0f}%)"
        )

    return score


@scorer(metrics=[accuracy(), stderr()])
def answer_completeness():
    """Score based on answer length and substance."""

    async def score(state: TaskState, target: Target) -> Score:
        answer = state.output.completion
        length = len(answer)

        # Check for key PM concepts
        pm_keywords = ['framework', 'metric', 'process', 'approach', 'strategy', 'prioritization']
        has_pm_content = sum(1 for kw in pm_keywords if kw.lower() in answer.lower()) >= 2

        # Check for actionable advice
        action_words = ['should', 'can', 'recommend', 'suggest', 'consider']
        has_advice = any(word in answer.lower() for word in action_words)

        if length >= 800 and has_pm_content and has_advice:
            grade = "C"
            explanation = f"Complete answer ({length} chars, PM concepts, actionable)"
        elif length >= 400 and (has_pm_content or has_advice):
            grade = "P"
            explanation = f"Partial answer ({length} chars, some substance)"
        else:
            grade = "I"
            explanation = f"Incomplete ({length} chars, lacking depth)"

        return Score(value=grade, explanation=explanation)

    return score


@scorer(metrics=[accuracy(), stderr()])
def grounding():
    """Check if answer stays grounded in provided context."""

    async def score(state: TaskState, target: Target) -> Score:
        answer = state.output.completion

        # Positive indicators
        has_citations = bool(re.search(r'\[.*?\]', answer))
        admits_gaps = any(phrase in answer.lower() for phrase in [
            "do not contain enough information",
            "excerpts do not",
            "not enough information",
            "suggest searching for"
        ])

        # Negative indicators (hallucination signs)
        hallucination_phrases = [
            "in general", "typically", "usually",
            "it is known that", "research shows"
        ]
        hallucination_count = sum(1 for p in hallucination_phrases if p in answer.lower())

        if (has_citations and hallucination_count == 0) or admits_gaps:
            grade = "C"
            explanation = "Well-grounded with citations or admits knowledge gaps"
        elif has_citations and hallucination_count <= 1:
            grade = "P"
            explanation = f"Mostly grounded ({hallucination_count} generic phrases)"
        else:
            grade = "I"
            explanation = f"Poorly grounded ({hallucination_count} hallucination indicators)"

        return Score(value=grade, explanation=explanation)

    return score


# ═══════════════════════════════════════════════════════════════════════════
# DATASET: Test Questions
# ═══════════════════════════════════════════════════════════════════════════

PM_QUESTIONS = [
    {"question": "How should I prioritize features using the RICE framework?", "category": "prioritization"},
    {"question": "What are the best practices for running user interviews?", "category": "user_research"},
    {"question": "How do I define and track North Star metrics?", "category": "metrics"},
    {"question": "What's the difference between outcome vs output roadmaps?", "category": "roadmapping"},
    {"question": "How do experienced PMs think about product-market fit?", "category": "product_strategy"},
    {"question": "What growth loops work best for B2B SaaS products?", "category": "growth"},
    {"question": "How should I structure customer discovery interviews?", "category": "user_research"},
    {"question": "What are key onboarding metrics for SaaS?", "category": "metrics"},
    {"question": "How do I build a product roadmap?", "category": "roadmapping"},
    {"question": "What frameworks help with feature prioritization?", "category": "prioritization"},
]


def create_dataset():
    """Create Inspect dataset from PM questions."""
    samples = [
        Sample(input=q["question"], target=q["category"], metadata={"category": q["category"]})
        for q in PM_QUESTIONS
    ]
    return MemoryDataset(samples)


# ═══════════════════════════════════════════════════════════════════════════
# TASK: Main Evaluation
# ═══════════════════════════════════════════════════════════════════════════

@task
def pm_copilot_eval():
    """
    Inspect AI evaluation of PM Copilot local RAG system.

    Evaluates across three dimensions:
    - Citation Quality: Presence and accuracy of source citations
    - Answer Completeness: Length, PM concepts, actionable advice
    - Grounding: Adherence to provided context, admits knowledge gaps
    """
    return Task(
        dataset=create_dataset(),
        solver=pm_copilot_solver(),
        scorer=[
            citation_quality(),
            answer_completeness(),
            grounding(),
        ],
    )
