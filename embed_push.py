"""
Vietnamese Embedding + Push to Qdrant
Reads from chunked_data/, embeds with Vietnamese model, pushes to Qdrant.

Install:
    pip install sentence-transformers qdrant-client python-dotenv torch

Model used: bkai-foundation-models/vietnamese-bi-encoder
"""

import json
import os
import uuid
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
)

# ── Config ───────────────────────────────────────────────────────────────────

load_dotenv()

QDRANT_URL     = os.getenv("qdrant_url")
QDRANT_API_KEY = os.getenv("qdrant_api_key")

CHUNKED_FOLDER  = "chunked_data"
COLLECTION_NAME = "rehab_knowledge"   # ✅ Change collection name if needed

# ✅ Vietnamese embedding model
EMBED_MODEL = "bkai-foundation-models/vietnamese-bi-encoder"
BATCH_SIZE  = 32


# ── Load model ───────────────────────────────────────────────────────────────

def load_model():
    print(f"Loading model: {EMBED_MODEL}")
    model = SentenceTransformer(EMBED_MODEL)
    print(f"Embedding dim: {model.get_sentence_embedding_dimension()}\n")
    return model


# ── Qdrant setup ─────────────────────────────────────────────────────────────

def get_client():
    return QdrantClient(
        url=QDRANT_URL,
        api_key=QDRANT_API_KEY,
        timeout=60,
    )


def ensure_collection(client, dim):
    existing = [c.name for c in client.get_collections().collections]

    if COLLECTION_NAME not in existing:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=dim,
                distance=Distance.COSINE,
            ),
        )
        print(f"Created collection: '{COLLECTION_NAME}'")
    else:
        print(f"Collection '{COLLECTION_NAME}' already exists.")


# ── Embed + push one file ────────────────────────────────────────────────────

def embed_and_push(client, model, file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    chunks = data.get("chunks", [])
    if not chunks:
        print(f"  No chunks in {file_path}")
        return 0

    texts = [c["text"] for c in chunks]
    print(f"  Embedding {len(texts)} chunks...")

    # Embed in batches
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    # Build Qdrant points
    points = []
    for chunk, vector in zip(chunks, embeddings):
        points.append(
            PointStruct(
                id=str(uuid.uuid4()),
                vector=vector.tolist(),
                payload={
                    "chunk_id"      : chunk["chunk_id"],
                    "text"          : chunk["text"],
                    "source_url"    : chunk["source_url"],
                    "title"         : chunk["title"],
                    "description"   : chunk.get("description", ""),
                    "domain"        : chunk["domain"],
                    "date_published": chunk["date_published"],
                    "author"        : chunk["author"],
                    "char_count"    : chunk["char_count"],
                },
            )
        )

    # Upload to Qdrant in batches
    for i in range(0, len(points), BATCH_SIZE):
        batch = points[i : i + BATCH_SIZE]
        client.upsert(collection_name=COLLECTION_NAME, points=batch)

    return len(points)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    if not QDRANT_URL or not QDRANT_API_KEY:
        print("ERROR: Missing qdrant_url or qdrant_api_key in .env file")
        return

    chunked_files = [f for f in os.listdir(CHUNKED_FOLDER) if f.endswith(".json")]
    if not chunked_files:
        print(f"No JSON files in '{CHUNKED_FOLDER}/'. Run preprocessing.py first.")
        return

    print(f"Found {len(chunked_files)} file(s) in '{CHUNKED_FOLDER}/'\n")

    # Load model
    model  = load_model()
    dim    = model.get_sentence_embedding_dimension()

    # Connect to Qdrant
    print("Connecting to Qdrant...")
    client = get_client()
    ensure_collection(client, dim)
    print()

    total_pushed = 0
    for filename in chunked_files:
        file_path = os.path.join(CHUNKED_FOLDER, filename)
        print(f"File: {filename}")
        pushed = embed_and_push(client, model, file_path)
        total_pushed += pushed
        print(f"  Pushed {pushed} vectors\n")

    print(f"All done! Total vectors pushed: {total_pushed}")
    print(f"Collection: '{COLLECTION_NAME}' on {QDRANT_URL}")


if __name__ == "__main__":
    main()