"""
Quick ChromaDB Builder
======================
Just builds the vector database without launching the UI.
Run once, takes ~15 minutes, then you're ready for evaluations.
"""

import os
import yaml
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma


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
            "guest": frontmatter.get("guest", guest_folder.name),
            "title": frontmatter.get("title", "Unknown Episode"),
            "publish_date": str(frontmatter.get("publish_date", "Unknown")),
            "youtube_url": frontmatter.get("youtube_url", ""),
            "source": str(transcript_file),
        }
        documents.append(Document(page_content=text, metadata=metadata))
    print(f"✅ Loaded {len(documents)} transcripts.")
    return documents


print("🚀 Building ChromaDB for PM Copilot...")
print("This will take ~15 minutes on first run.\n")

# Load transcripts
print("📚 Loading transcripts...")
documents = load_all_transcripts()

# Chunk documents
print("✂️  Chunking documents...")
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = text_splitter.split_documents(documents)
print(f"✅ Created {len(chunks)} chunks.\n")

# Setup embeddings
embedding_function = OllamaEmbeddings(model="nomic-embed-text")
CHROMA_PATH = "chroma_db"

if os.path.exists(CHROMA_PATH):
    print(f"✅ ChromaDB already exists at '{CHROMA_PATH}'!")
    print("No need to rebuild. Exiting.")
else:
    print("⏳ Generating embeddings (this takes ~15 min)...")
    print("   Using 4 parallel workers...\n")

    def generate_embedding(chunk):
        return embedding_function.embed_query(chunk.page_content)

    with ThreadPoolExecutor(max_workers=4) as executor:
        embeddings = list(executor.map(generate_embedding, chunks))

    print("✅ Embeddings generated!")
    print("💾 Storing in ChromaDB...\n")

    vectorstore = Chroma(
        collection_name="lennys_podcast",
        embedding_function=embedding_function,
        persist_directory=CHROMA_PATH,
    )
    collection = vectorstore._collection

    for idx, chunk in enumerate(chunks):
        if idx % 1000 == 0:
            print(f"   Progress: {idx}/{len(chunks)} chunks stored...")

        collection.add(
            documents=[chunk.page_content],
            metadatas=[{
                "id": idx,
                "guest": chunk.metadata.get("guest", "Unknown"),
                "title": chunk.metadata.get("title", "Unknown"),
                "publish_date": chunk.metadata.get("publish_date", "Unknown"),
                "youtube_url": chunk.metadata.get("youtube_url", ""),
            }],
            embeddings=[embeddings[idx]],
            ids=[str(idx)],
        )

    print(f"\n✅ ChromaDB built and saved to '{CHROMA_PATH}'!")
    print("\nYou can now run:")
    print("  python3 evaluate_claude_models.py")
