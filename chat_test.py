"""
RAG Chat Test
Embeds a query, searches Qdrant top-k, prints results.

Install:
    pip install sentence-transformers qdrant-client python-dotenv
"""

import os
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

# ── Config ───────────────────────────────────────────────────────────────────

load_dotenv()

QDRANT_URL      = os.getenv("qdrant_url")
QDRANT_API_KEY  = os.getenv("qdrant_api_key")
COLLECTION_NAME = "rehab_knowledge"
EMBED_MODEL     = "bkai-foundation-models/vietnamese-bi-encoder"

TOP_K = 10

# ✅ Change your query here
query = "bài tập phục hồi chức năng sau tai biến cho tay"


# ── Search ───────────────────────────────────────────────────────────────────

def search(query, top_k=TOP_K):
    print(f"Loading model: {EMBED_MODEL}")
    model = SentenceTransformer(EMBED_MODEL)

    print(f"Encoding query...")
    query_vector = model.encode(query, normalize_embeddings=True).tolist()

    print(f"Connecting to Qdrant...")
    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=30)

    print(f"Searching top {top_k} results...\n")

    # qdrant-client >= 1.7 uses query_points instead of search
    try:
        response = client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            limit=top_k,
            with_payload=True,
        )
        return response.points
    except AttributeError:
        # fallback for older qdrant-client versions
        return client.search(
            collection_name=COLLECTION_NAME,
            query_vector=query_vector,
            limit=top_k,
            with_payload=True,
        )


def print_results(results):
    print("=" * 60)
    print(f"QUERY : {query}")
    print(f"TOP K : {TOP_K}")
    print("=" * 60)

    if not results:
        print("No results found.")
        return

    for i, r in enumerate(results, 1):
        p = r.payload
        print(f"\n[{i}] Score: {r.score:.4f}")
        print(f"    Title  : {p.get('title', '')}")
        print(f"    Source : {p.get('source_url', '')}")
        print(f"    Author : {p.get('author', '')}")
        print(f"    Date   : {p.get('date_published', '')}")
        print(f"    Text   : {p.get('text', '')[:200]}...")
        print("-" * 60)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    if not QDRANT_URL or not QDRANT_API_KEY:
        print("ERROR: Missing qdrant_url or qdrant_api_key in .env")
        return

    results = search(query, TOP_K)
    print_results(results)


if __name__ == "__main__":
    main()