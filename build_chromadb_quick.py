"""
Quick ChromaDB Builder - Demo Version
======================================
Builds ChromaDB with just 20 transcripts for fast demo.
Takes ~2-3 minutes instead of 15+ minutes.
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


def load_sample_transcripts(episodes_dir="lennys-podcast-transcripts/episodes", max_episodes=20):
    """Load only first 20 transcripts for quick demo."""
    documents = []
    episodes_path = Path(episodes_dir)
    count = 0

    for guest_folder in sorted(episodes_path.iterdir()):
        if count >= max_episodes:
            break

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
        count += 1
        print(f"  Loaded {count}/{max_episodes}: {metadata['guest']}")

    print(f"\n✅ Loaded {len(documents)} transcripts for demo.\n")
    return documents


print("🚀 Building Quick Demo ChromaDB (20 transcripts)...")
print("This will take ~2-3 minutes.\n")

# Load sample transcripts
print("📚 Loading sample transcripts...")
documents = load_sample_transcripts(max_episodes=20)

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
    print("Deleting and rebuilding...")
    import shutil
    shutil.rmtree(CHROMA_PATH)

print("⏳ Generating embeddings (this takes ~2-3 min)...")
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

print(f"✅ ChromaDB built and saved to '{CHROMA_PATH}'!")
print(f"✅ Contains {len(chunks)} chunks from {len(documents)} episodes")
print("\nYou can now run:")
print("  python3 evaluate_claude_models.py")
