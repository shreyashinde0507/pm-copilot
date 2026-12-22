"""
PM Copilot Chatbot — Powered by Lenny's Podcast
================================================
Run this file directly to launch the chatbot:
    python3 chatbot.py

Make sure:
1. Ollama is running (it should already be running in the background)
2. The transcript repo is cloned in the same folder:
   git clone https://github.com/ChatPRD/lennys-podcast-transcripts.git
3. Required packages are installed:
   pip install langchain chromadb gradio ollama langchain_ollama langchain_chroma
   pip install -U langchain-community pyyaml
"""

import os
import re
import yaml
import ollama
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
import gradio as gr

# ── Step 1: Load transcripts ──────────────────────────────────────────────────

def parse_transcript(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()
    parts = content.split("---")
    if len(parts) >= 3:
        try:
            frontmatter = yaml.safe_load(parts[1])
        except yaml.YAMLError:
            frontmatter = {}
        transcript_text = "---".join(parts[2:]).strip()
    else:
        frontmatter = {}
        transcript_text = content.strip()
    return frontmatter, transcript_text


def load_all_transcripts(episodes_dir="lennys-podcast-transcripts/episodes"):
    documents = []
    episodes_path = Path(episodes_dir)
    for guest_folder in sorted(episodes_path.iterdir()):
        transcript_file = guest_folder / "transcript.md"
        if not transcript_file.exists():
            continue
        frontmatter, text = parse_transcript(transcript_file)
        if not text:
            continue
        metadata = {
            "guest":        frontmatter.get("guest", guest_folder.name),
            "title":        frontmatter.get("title", "Unknown Episode"),
            "publish_date": str(frontmatter.get("publish_date", "Unknown")),
            "youtube_url":  frontmatter.get("youtube_url", ""),
            "source":       str(transcript_file),
        }
        documents.append(Document(page_content=text, metadata=metadata))
    print(f"✅ Loaded {len(documents)} transcripts.")
    return documents


# ── Step 2: Chunk documents ───────────────────────────────────────────────────

print("Loading transcripts...")
documents = load_all_transcripts()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = text_splitter.split_documents(documents)
print(f"✅ Created {len(chunks)} chunks.")

# ── Step 3: Embeddings + ChromaDB (persist to disk) ───────────────────────────

embedding_function = OllamaEmbeddings(model="nomic-embed-text")
CHROMA_PATH = "chroma_db"


def generate_embedding(chunk):
    return embedding_function.embed_query(chunk.page_content)


if os.path.exists(CHROMA_PATH):
    print(f"✅ Loading existing ChromaDB from '{CHROMA_PATH}'...")
    vectorstore = Chroma(
        collection_name="lennys_podcast",
        embedding_function=embedding_function,
        persist_directory=CHROMA_PATH,
    )
    print("✅ ChromaDB loaded from disk.")
else:
    print("⏳ No existing DB found. Generating embeddings (this takes ~15 min first time)...")
    with ThreadPoolExecutor(max_workers=4) as executor:
        embeddings = list(executor.map(generate_embedding, chunks))
    print("✅ Embeddings generated. Storing in ChromaDB...")

    vectorstore = Chroma(
        collection_name="lennys_podcast",
        embedding_function=embedding_function,
        persist_directory=CHROMA_PATH,
    )
    collection = vectorstore._collection

    for idx, chunk in enumerate(chunks):
        collection.add(
            documents=[chunk.page_content],
            metadatas=[{
                "id":           idx,
                "guest":        chunk.metadata.get("guest", "Unknown"),
                "title":        chunk.metadata.get("title", "Unknown"),
                "publish_date": chunk.metadata.get("publish_date", "Unknown"),
                "youtube_url":  chunk.metadata.get("youtube_url", ""),
            }],
            embeddings=[embeddings[idx]],
            ids=[str(idx)],
        )
    print(f"✅ Embeddings saved to '{CHROMA_PATH}'.")

# ── Step 4: Retriever ─────────────────────────────────────────────────────────

retriever = vectorstore.as_retriever(search_kwargs={"k": 5})


def retrieve_context(question):
    results = retriever.invoke(question)
    context_parts = []
    for doc in results:
        guest = doc.metadata.get("guest", "Unknown")
        title = doc.metadata.get("title", "Unknown Episode")
        date  = doc.metadata.get("publish_date", "")
        source_label = f"[{guest} — \"{title}\" ({date})]"
        context_parts.append(f"{source_label}\n{doc.page_content}")
    return "\n\n".join(context_parts)


print("✅ Retriever ready.")

# ── Step 5: LLM via Ollama ────────────────────────────────────────────────────

def query_llm(question, context):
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
            {"role": "user",   "content": formatted_prompt},
        ]
    )
    response_content = response["message"]["content"]
    final_answer = re.sub(
        r"<think>.*?</think>", "", response_content, flags=re.DOTALL
    ).strip()
    return final_answer


# ── Step 6: RAG pipeline ──────────────────────────────────────────────────────

def rag_pipeline(question):
    print(f"\n🔍 Question: {question}")
    context = retrieve_context(question)
    print("✅ Context retrieved.")
    answer = query_llm(question, context)
    print("✅ Answer generated.")
    return answer


def ask_question(question):
    return rag_pipeline(question)


# ── Step 7: Launch Gradio ─────────────────────────────────────────────────────

custom_css = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

* { font-family: 'Inter', sans-serif !important; box-sizing: border-box; }

.gradio-container {
    background: #0a0a0a !important;
    max-width: 100% !important;
    padding: 8px 32px !important;
}
footer, .built-with { display: none !important; }

.gr-row { align-items: flex-start !important; }
.gr-group { background: transparent !important; border: none !important; padding: 0 !important; box-shadow: none !important; }

/* Textareas */
textarea {
    background: #141414 !important;
    border: 1px solid #242424 !important;
    border-radius: 8px !important;
    color: #ddd !important;
    font-size: 1em !important;
    padding: 12px !important;
    line-height: 1.7 !important;
}
textarea:focus { border-color: #f5a623 !important; outline: none !important; box-shadow: none !important; }
textarea::placeholder { color: #333 !important; }

/* Labels */
label span {
    color: #666 !important;
    font-size: 0.85em !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.06em !important;
}

/* Ask button */
.ask-btn, button.ask-btn {
    background: #f5a623 !important;
    border: none !important;
    border-radius: 8px !important;
    color: #000 !important;
    font-weight: 700 !important;
    font-size: 1em !important;
    width: 100% !important;
    padding: 10px !important;
    cursor: pointer !important;
    transition: background 0.15s !important;
}
.ask-btn:hover { background: #d4911e !important; }

/* Clear button */
.clear-btn, button.clear-btn {
    background: transparent !important;
    border: 1px solid #2a2a2a !important;
    border-radius: 8px !important;
    color: #555 !important;
    font-size: 0.92em !important;
    width: 100% !important;
    padding: 9px !important;
    cursor: pointer !important;
}
.clear-btn:hover { border-color: #666 !important; color: #aaa !important; }

/* Example cards */
.ex-card {
    background: #111 !important;
    border: 1px solid #1e1e1e !important;
    border-radius: 8px !important;
    padding: 10px 14px !important;
    color: #666 !important;
    font-size: 0.88em !important;
    line-height: 1.5 !important;
    cursor: pointer !important;
    transition: all 0.15s !important;
    display: inline-block !important;
    width: calc(33.3% - 10px) !important;
    margin: 4px !important;
}
.ex-card:hover { border-color: #f5a623 !important; color: #ccc !important; }
.ex-card::before { content: '"'; color: #f5a623; }
.ex-card::after  { content: '"'; color: #f5a623; }
"""

with gr.Blocks(css=custom_css, theme=gr.themes.Base()) as interface:

    # ── Navbar + Hero ──
    gr.HTML("""
    <div style="display:flex;justify-content:space-between;align-items:center;
                padding:10px 0 16px;border-bottom:1px solid #1a1a1a;margin-bottom:16px;">
        <div style="display:flex;align-items:center;gap:9px;">
            <div style="width:32px;height:32px;background:#f5a623;border-radius:7px;
                        display:flex;align-items:center;justify-content:center;font-size:1em;">🎙️</div>
            <span style="font-weight:700;color:#f0f0f0;font-size:1.1em;">PM Copilot</span>
        </div>
        <span style="color:#444;font-size:0.85em;border:1px solid #1e1e1e;
                     border-radius:20px;padding:5px 14px;">🎙️ Powered by Lenny's Podcast</span>
    </div>

    <div style="text-align:center;padding:8px 0 18px;">
        <div style="display:inline-block;background:#141414;border:1px solid #222;
                    border-radius:20px;padding:4px 14px;color:#f5a623;font-size:0.72em;
                    font-weight:700;letter-spacing:0.08em;text-transform:uppercase;margin-bottom:12px;">
            ✦ AI-Powered PM Knowledge
        </div>
        <h1 style="font-size:2.4em;font-weight:900;color:#fff;margin:0 0 8px;line-height:1.2;
                   background:none!important;-webkit-text-fill-color:#fff!important;animation:none!important;">
            Every PM answer, <span style="color:#f5a623;">one question away.</span>
        </h1>
        <p style="color:#555;font-size:0.92em;margin:0 0 16px;">
            269 episodes of Lenny's Podcast distilled into an AI that gives you expert product management advice instantly.
        </p>
        <div style="display:flex;flex-wrap:wrap;justify-content:center;gap:7px;">
            <span style="border:1px solid #222;border-radius:20px;padding:5px 16px;color:#666;font-size:0.82em;">Prioritization</span>
            <span style="border:1px solid #222;border-radius:20px;padding:5px 16px;color:#666;font-size:0.82em;">Growth Loops</span>
            <span style="border:1px solid #222;border-radius:20px;padding:5px 16px;color:#666;font-size:0.82em;">Product Sense</span>
            <span style="border:1px solid #222;border-radius:20px;padding:5px 16px;color:#666;font-size:0.82em;">User Research</span>
            <span style="border:1px solid #222;border-radius:20px;padding:5px 16px;color:#666;font-size:0.82em;">Roadmapping</span>
            <span style="border:1px solid #222;border-radius:20px;padding:5px 16px;color:#666;font-size:0.82em;">Metrics &amp; KPIs</span>
        </div>
    </div>
    """)

    # ── Side by side panels ──
    with gr.Row():

        with gr.Column(scale=1):
            gr.HTML("""
            <div style="background:#111;border:1px solid #1e1e1e;border-radius:12px;padding:16px 18px;">
                <div style="color:#aaa;font-size:0.88em;font-weight:600;margin-bottom:12px;">↗️ &nbsp;Your Question</div>
            """)
            question_input = gr.Textbox(
                lines=8,
                placeholder="Type your product management question here...",
                show_label=False,
                container=False,
            )
            gr.HTML("""
                <div style="border-top:1px solid #1e1e1e;margin-top:12px;padding-top:12px;">
                    <span style="color:#2e2e2e;font-size:0.78em;">Press ⌘ + Enter to send</span>
                </div>
            """)
            with gr.Row():
                clear_btn  = gr.Button("✕  Clear",          elem_classes=["clear-btn"])
                submit_btn = gr.Button("Ask PM Copilot →",  elem_classes=["ask-btn"])
            gr.HTML("</div>")

        with gr.Column(scale=1):
            gr.HTML("""
            <div style="background:#111;border:1px solid #1e1e1e;border-radius:12px;padding:16px 18px;">
                <div style="color:#aaa;font-size:0.88em;font-weight:600;margin-bottom:12px;">💬 &nbsp;Answer</div>
            """)
            answer_output = gr.Textbox(
                lines=11,
                placeholder="Your answer will appear here with citations to specific guests and episodes...",
                show_label=False,
                interactive=False,
                container=False,
            )
            gr.HTML("</div>")

    # ── Example questions ──
    gr.HTML("""
    <div style="margin-top:20px;">
        <div style="text-align:center;color:#333;font-size:0.72em;font-weight:700;
                    letter-spacing:0.1em;text-transform:uppercase;margin-bottom:10px;">Try Asking</div>
        <div style="display:flex;flex-wrap:wrap;justify-content:center;">
            <div class="ex-card" onclick="document.querySelector('textarea').value=this.innerText.slice(1,-1);document.querySelector('textarea').dispatchEvent(new Event('input',{bubbles:true}))">How should I prioritize features using the RICE framework?</div>
            <div class="ex-card" onclick="document.querySelector('textarea').value=this.innerText.slice(1,-1);document.querySelector('textarea').dispatchEvent(new Event('input',{bubbles:true}))">What are the best practices for running user interviews?</div>
            <div class="ex-card" onclick="document.querySelector('textarea').value=this.innerText.slice(1,-1);document.querySelector('textarea').dispatchEvent(new Event('input',{bubbles:true}))">How do I define and track North Star metrics?</div>
            <div class="ex-card" onclick="document.querySelector('textarea').value=this.innerText.slice(1,-1);document.querySelector('textarea').dispatchEvent(new Event('input',{bubbles:true}))">What's the difference between outcome vs output roadmaps?</div>
            <div class="ex-card" onclick="document.querySelector('textarea').value=this.innerText.slice(1,-1);document.querySelector('textarea').dispatchEvent(new Event('input',{bubbles:true}))">How do top PMs think about product-market fit?</div>
            <div class="ex-card" onclick="document.querySelector('textarea').value=this.innerText.slice(1,-1);document.querySelector('textarea').dispatchEvent(new Event('input',{bubbles:true}))">What growth loops work best for B2B SaaS products?</div>
        </div>
    </div>
    <div style="display:flex;justify-content:space-between;padding:16px 0 4px;
                border-top:1px solid #141414;margin-top:16px;color:#2a2a2a;font-size:0.75em;">
        <span>Built for product people.</span>
        <span>© 2026 PM Copilot</span>
    </div>
    """)

    # ── Wire up ──
    submit_btn.click(fn=ask_question, inputs=question_input, outputs=answer_output)
    clear_btn.click(fn=lambda: ("", ""), outputs=[question_input, answer_output])
    question_input.submit(fn=ask_question, inputs=question_input, outputs=answer_output)
interface.launch(debug=True)
