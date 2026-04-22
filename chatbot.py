"""
RAG Chatbot API - FastAPI WebSocket with Memory
ws://localhost:8000/ws/chat

Install:
    pip install fastapi uvicorn sentence-transformers qdrant-client python-dotenv requests

Run:
    python chatbot.py

Flow:
    1. Client connects to ws://localhost:8000/ws/chat
    2. Client sends JSON: { "query": "...", "history": [...] }
    3. Server streams answer chunks back
    4. Server sends sources as JSON
    5. Server sends [DONE] to signal end
"""

import os
import json
import requests
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

# ── Load env ──────────────────────────────────────────────────────────────────

load_dotenv()

QDRANT_URL      = os.getenv("qdrant_url")
QDRANT_API_KEY  = os.getenv("qdrant_api_key")
COLLECTION_NAME = "rehab_knowledge"
EMBED_MODEL     = "bkai-foundation-models/vietnamese-bi-encoder"

API_KEY         = os.getenv("api_key")
API_URL         = os.getenv("api_url")
MODEL_NAME      = os.getenv("model_name")

TOP_K = 10

# ── FastAPI app ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="Rehab RAG Chatbot API",
    description="WebSocket API with memory (history) support.",
    version="3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load embedding model once at startup ──────────────────────────────────────

print(f"Loading embedding model: {EMBED_MODEL} ...")
embed_model = SentenceTransformer(EMBED_MODEL)
print("Embedding model ready.")


# ── Qdrant retrieve ───────────────────────────────────────────────────────────

def retrieve(query: str, top_k: int = TOP_K):
    query_vector = embed_model.encode(
        query, normalize_embeddings=True
    ).tolist()

    client = QdrantClient(
        url=QDRANT_URL,
        api_key=QDRANT_API_KEY,
        timeout=30,
    )

    try:
        response = client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            limit=top_k,
            with_payload=True,
        )
        points = response.points
    except AttributeError:
        points = client.search(
            collection_name=COLLECTION_NAME,
            query_vector=query_vector,
            limit=top_k,
            with_payload=True,
        )

    context_parts = []
    for i, p in enumerate(points, 1):
        text  = p.payload.get("text", "")
        title = p.payload.get("title", "")
        url   = p.payload.get("source_url", "")
        context_parts.append(
            f"[{i}] [{title}]\n{text}\nSource: {url}"
        )

    context = "\n\n".join(context_parts)
    return context, points


# ── Build messages with history ───────────────────────────────────────────────

def build_messages(query: str, context: str, history: list) -> list:
    """
    Build the messages array for the LLM API.
    history is a list of { "role": "user" | "bot", "content": "..." }
    """
    system_prompt = f"""Bạn là trợ lý y tế chuyên về phục hồi chức năng sau tai nạn.
Với mỗi câu trả lời của bạn, hãy thể hiện mình là người tư vấn chuyên nghiệp bằng cách chào hỏi, hỏi han và kết thúc cuộc trò chuyện một cách lịch sự, hỏi thêm về các vấn đề sức khỏe. 
Nhiệm vụ của bạn:
- Trả lời dựa trên thông tin được cung cấp bên dưới.
- Nếu tài liệu tham khảo không cung cấp đủ thông tin, vẫn cứ trả lời theo kiến thức của bạn
- Trả lời phải chi tiết, có phân tích cẩn thận như một chuyên viên tư vấn
- Nếu câu hỏi không liên quan đến chủ đề, hãy từ chối lịch sự.
- Với mỗi câu hỏi của người dùng , bạn cần hỏi lại người dùng những biểu hiện rõ ràng để phân tích trả lời cho chính xác trước khi trả lời.
- Trả lời bằng tiếng Việt, rõ ràng và dễ hiểu.

=== THÔNG TIN THAM KHẢO ===
{context}"""

    messages = [{"role": "system", "content": system_prompt}]

    # Add conversation history
    for turn in history:
        role = "assistant" if turn.get("role") == "bot" else "user"
        messages.append({"role": role, "content": turn.get("content", "")})

    # Add current query
    messages.append({"role": "user", "content": query})

    return messages


# ── LLM streaming call ────────────────────────────────────────────────────────

def stream_llm(messages: list):
    """
    Call LLM with stream=True and yield text chunks.
    """
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}",
    }
    data = {
        "model": MODEL_NAME,
        "messages": messages,
        "max_tokens": 3500,
        "temperature": 0.5,
        "stream": True,
    }

    with requests.post(API_URL, headers=headers, json=data, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line:
                continue
            line = line.decode("utf-8")
            if line.startswith("data: "):
                line = line[6:]
            if line.strip() == "[DONE]":
                break
            try:
                chunk = json.loads(line)
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = (choices[0].get("delta") or {}).get("content", "")
                if delta:
                    yield delta
            except (json.JSONDecodeError, KeyError):
                continue


# ── HTTP endpoints ────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"message": "Rehab RAG Chatbot WebSocket API is running."}


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME, "collection": COLLECTION_NAME}


# ── WebSocket endpoint ────────────────────────────────────────────────────────

@app.websocket("/ws/chat")
async def websocket_chat(websocket: WebSocket):
    """
    WebSocket endpoint with memory support.

    Client sends JSON:
    {
        "query": "Tôi bị đau vai nên tập gì?",
        "history": [
            {"role": "user", "content": "..."},
            {"role": "bot",  "content": "..."}
        ]
    }

    Server sends back:
        {"type": "chunk",   "text": "..."}      <- streamed answer
        {"type": "sources", "sources": [...]}   <- source list
        {"type": "done"}                        <- end signal
        {"type": "error",   "message": "..."}   <- on error
    """
    await websocket.accept()

    try:
        while True:
            # 1. Receive JSON from client
            raw = await websocket.receive_text()

            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "message": "Invalid JSON. Send: {query, history}"
                }))
                continue

            query   = payload.get("query", "").strip()
            history = payload.get("history", [])   # list of {role, content}

            if not query:
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "message": "Query cannot be empty."
                }))
                continue

            # 2. Retrieve context from Qdrant
            try:
                context, points = retrieve(query)
            except Exception as e:
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "message": f"Qdrant error: {e}"
                }))
                continue

            # 3. Build messages with history and stream LLM answer
            messages = build_messages(query, context, history)
            try:
                for chunk in stream_llm(messages):
                    await websocket.send_text(json.dumps({
                        "type": "chunk",
                        "text": chunk
                    }))

                # 4. Send deduplicated sources
                seen = set()
                sources = []
                for p in points:
                    url = p.payload.get("source_url", "")
                    if url and url not in seen:
                        seen.add(url)
                        sources.append({
                            "url": url,
                            "title": p.payload.get("title", ""),
                            "score": round(p.score, 4),
                        })

                await websocket.send_text(json.dumps({
                    "type": "sources",
                    "sources": sources
                }))
            except Exception as e:
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "message": f"LLM error: {e}"
                }))
            finally:
                # 5. Always signal end of response so clients can stop "typing"
                await websocket.send_text(json.dumps({"type": "done"}))

    except WebSocketDisconnect:
        print("Client disconnected.")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run("chatbot:app", host="0.0.0.0", port=8000, reload=True)