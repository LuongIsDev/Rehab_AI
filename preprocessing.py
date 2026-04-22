"""
Professional Vietnamese Text Chunking for RAG
- Removes noise (contacts, addresses, hotlines, footers)
- Chunks by paragraph then sentences
- Smart overlap (only meaningful sentences)
- Filters short/noisy lines

Install:
    pip install underthesea
"""

import json
import os
import re
from datetime import datetime

INPUT_FOLDER  = "raw_data"
OUTPUT_FOLDER = "chunked_data"

MAX_CHUNK_CHARS   = 600
OVERLAP_SENTENCES = 1       # overlap only 1 real sentence


# ── Noise patterns to remove ─────────────────────────────────────────────────

NOISE_PATTERNS = [
    r"hotline[\s:]*[\d\s\-–]+",
    r"\d{3,4}[\s\.\-]\d{3,4}[\s\.\-]\d{3,4}",   # phone numbers
    r"(fanpage|website|facebook\.com|zalo)[^\n]*",
    r"(đặt lịch|thăm khám|liên hệ|đặt hẹn)[^\n]*",
    r"hệ thống bệnh viện[^\n]*",
    r"bệnh viện đa khoa tâm anh[^\n]*(hà nội|tp\.?hcm|quận)[^\n]*",
    r"(phường|quận|tp\.|đ/c)[^\n]*",
    r"(108|2b|316c|265)\s+(phố|phổ|phạm|cầu)[^\n]*",
    r"cskh@[^\s]+",
    r"copyright[^\n]*",
    r"\(\s*\d+\s*\)",                              # reference numbers like (1)
    r"nguồn tham khảo[^\n]*",
    r"bài viết liên quan[^\n]*",
    r"chia sẻ:[^\n]*",
    r"cập nhật lần cuối[^\n]*",
]


def remove_noise(text):
    for pattern in NOISE_PATTERNS:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE)
    # Remove lines that are too short (< 20 chars) after cleaning
    lines = text.split("\n")
    lines = [l for l in lines if len(l.strip()) >= 20]
    text = "\n".join(lines)
    # Clean up whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\*+", "", text)
    text = re.sub(r"#+\s*", "", text)
    return text.strip()


# ── Sentence splitter ─────────────────────────────────────────────────────────

def split_sentences(text):
    try:
        from underthesea import sent_tokenize
        sentences = sent_tokenize(text)
    except ImportError:
        raw = re.split(r'(?<=[.!?…])\s+', text)
        sentences = [s.strip() for s in raw if s.strip()]

    # Also split on double newlines (paragraph breaks)
    result = []
    for s in sentences:
        parts = [p.strip() for p in s.split("\n\n") if p.strip()]
        result.extend(parts)

    # Filter: remove very short sentences (likely noise)
    result = [s for s in result if len(s) >= 20]

    # Filter: remove sentences that look like section numbers only
    result = [s for s in result if not re.fullmatch(r"[\d\.\s]+", s)]

    return result


# ── Smart chunker ─────────────────────────────────────────────────────────────

def chunk_sentences(sentences, max_chars=MAX_CHUNK_CHARS, overlap=OVERLAP_SENTENCES):
    chunks = []
    current = []
    current_len = 0

    for sent in sentences:
        sent_len = len(sent)

        # If adding this sentence exceeds limit, save current chunk
        if current_len + sent_len > max_chars and current:
            chunk_text = " ".join(current)
            chunks.append(chunk_text)

            # Overlap: keep only last N meaningful sentences (skip very short ones)
            overlap_sents = [s for s in current if len(s) > 30][-overlap:] if overlap > 0 else []
            current = overlap_sents
            current_len = sum(len(s) for s in current)

        current.append(sent)
        current_len += sent_len

    if current:
        chunks.append(" ".join(current))

    # Final filter: remove chunks that are mostly noise
    chunks = [c for c in chunks if len(c.strip()) >= 50]

    return chunks


# ── Process one file ──────────────────────────────────────────────────────────

def process_file(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    metadata  = raw.get("metadata", {})
    full_text = raw.get("full_text", "")

    if not full_text:
        print(f"  Skipping {file_path} — no text.")
        return None

    # Step 1: Remove noise
    clean = remove_noise(full_text)

    # Step 2: Split into sentences
    sentences = split_sentences(clean)

    # Step 3: Chunk
    chunks = chunk_sentences(sentences)

    chunk_objects = []
    for i, chunk in enumerate(chunks):
        chunk_objects.append({
            "chunk_id"      : i + 1,
            "text"          : chunk,
            "char_count"    : len(chunk),
            "source_url"    : metadata.get("source_url", ""),
            "title"         : metadata.get("title", ""),
            "domain"        : metadata.get("domain", ""),
            "date_published": metadata.get("date_published", ""),
            "author"        : metadata.get("author", ""),
            "description"   : metadata.get("description", ""),
        })

    return {
        "metadata": {
            **metadata,
            "total_chunks"     : len(chunks),
            "total_sentences"  : len(sentences),
            "max_chunk_chars"  : MAX_CHUNK_CHARS,
            "overlap_sentences": OVERLAP_SENTENCES,
            "processed_at"     : datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        },
        "chunks": chunk_objects,
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    raw_files = [f for f in os.listdir(INPUT_FOLDER) if f.endswith(".json")]
    if not raw_files:
        print(f"No JSON files in '{INPUT_FOLDER}/'")
        return

    print(f"Found {len(raw_files)} file(s)\n")

    for filename in raw_files:
        in_path  = os.path.join(INPUT_FOLDER, filename)
        out_path = os.path.join(OUTPUT_FOLDER, filename)

        print(f"Processing: {filename}")
        result = process_file(in_path)
        if result is None:
            continue

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        n = result["metadata"]["total_chunks"]
        s = result["metadata"]["total_sentences"]
        print(f"  {s} sentences → {n} clean chunks → {out_path}\n")

        # Preview first 3 chunks
        print("  Preview:")
        for c in result["chunks"][:3]:
            preview = c["text"][:80].replace("\n", " ")
            print(f"    [{c['chunk_id']}] {preview}...")
        print()

    print("Done!")


if __name__ == "__main__":
    main()