import os, re, json, time, hashlib
from pathlib import Path
from workflow import build_graph
from dotenv import dotenv_values
from collections import defaultdict

import requests
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi
import sys

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
BASE = "https://openrouter.ai/api/v1"
EMBED = os.getenv("EMBED_MODEL", "openai/text-embedding-3-small")
CHAT = os.getenv("CHAT_MODEL")
KEY = os.getenv("OPENROUTER_API_KEY")
COLLECTION = "acme_2027"

def post(endpoint, payload):
    r = requests.post(
        BASE + endpoint,
        headers={"Authorization": f"Bearer {KEY}"},
        json=payload, timeout=30
    )
    r.raise_for_status()
    return r.json()

def embed(texts):
    result = post("/embeddings", {"model": EMBED, "input": texts})
    return [d["embedding"] for d in
            sorted(result["data"], key=lambda d: d["index"])]

def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())

splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    encoding_name="cl100k_base", chunk_size=350, chunk_overlap=50
)
APPROVED = {
    "R01_match", "R02_eligibility", "R03_elections",
    "R04_retirement_faq", "B01_health", "B02_enrollment",
    "B03_other_benefits", "B04_support"
}
chunks = []
for p in sorted((ROOT / "corpus").glob("*.md")):
    if p.stem not in APPROVED:
        continue
    raw = p.read_text(encoding="utf-8").strip()
    if "Acme Benefits | 2027 |" not in raw or "| v1" not in raw:
        raise ValueError(f"Invalid metadata: {p}")
    for i, text in enumerate(splitter.split_text(raw)):
        chunks.append({
            "id": f"{p.stem}#{i+1}", "source": p.name,
            "text": text, "year": 2027,
            "domain": "retirement" if p.stem.startswith("R") else "benefits"
        })
if len({c["source"] for c in chunks}) != len(APPROVED):
    raise ValueError("Check that all eight source files exist.")

fingerprint = hashlib.sha256(
    json.dumps([EMBED, chunks], sort_keys=True).encode()
).hexdigest()[:16]
bm25 = BM25Okapi([tokens(c["text"]) for c in chunks])
if "--check" in sys.argv:
    print(f"{len(chunks)} chunks from {len(APPROVED)} policies")
    for query in ("maximum employer match", "enrollment"):
        print(query, "->", bm25.get_top_n(tokens(query), chunks, n=1)[0]["source"])
    raise SystemExit
if not KEY:
    raise SystemExit("Set OPENROUTER_API_KEY in .env or run python rag.py --check")
client = QdrantClient(path=str(ROOT / "qdrant_data"))
cache = ROOT / "chunks.json"
old = json.loads(cache.read_text()) if cache.exists() else {}
if old.get("fingerprint") != fingerprint or not client.collection_exists(COLLECTION):
    vectors = embed([c["text"] for c in chunks])
    if len(vectors) != len(chunks) or not all(vectors):
        raise ValueError("Incomplete embedding response")
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        COLLECTION, vectors_config=models.VectorParams(
            size=len(vectors[0]), distance=models.Distance.COSINE
        )
    )
    client.upsert(COLLECTION, points=[
        models.PointStruct(id=i, vector=v, payload=c)
        for i, (v, c) in enumerate(zip(vectors, chunks))
    ])
    cache.write_text(json.dumps({"fingerprint": fingerprint}))

def dense_scores(question):
    """Find the eight nearest policy vectors."""
    vector = embed([question])[0]
    hits = client.query_points(
        COLLECTION, query=vector, limit=8, with_payload=False
    ).points
    # During indexing, each Qdrant point ID was its position in chunks.
    return {int(hit.id): float(hit.score) for hit in hits}


def dense_search(question):
    return list(dense_scores(question))


def sparse_scores(question):
    """Rank only chunks that share at least one word with the question."""
    words = tokens(question)
    scores = bm25.get_scores(words)
    query_terms = set(words)
    matches = [
        i for i, chunk in enumerate(chunks)
        if query_terms.intersection(tokens(chunk["text"]))
    ]
    order = sorted(matches, key=lambda i: (-scores[i], i))[:8]
    return {i: float(scores[i]) for i in order}


def sparse_search(question):
    return list(sparse_scores(question))


RRF_K = 60


def fusion_scores(dense, sparse):
    """Reciprocal rank fusion uses positions, not raw similarity scores."""
    totals = defaultdict(float)
    for ranking in (dense, sparse):
        for rank, i in enumerate(ranking, start=1):
            totals[i] += 1 / (RRF_K + rank)
    return totals


def fuse(dense, sparse):
    totals = fusion_scores(dense, sparse)
    return sorted(totals, key=lambda i: (-totals[i], i))


def trace_retrieval(question, k=5):
    """Capture one search so the UI can replay it without another API call."""
    started = time.perf_counter()
    dense = dense_scores(question)
    embedded = time.perf_counter()
    sparse = sparse_scores(question)
    totals = fusion_scores(dense, sparse)
    order = sorted(totals, key=lambda i: (-totals[i], i))
    dense_rank = {i: rank for rank, i in enumerate(dense, 1)}
    sparse_rank = {i: rank for rank, i in enumerate(sparse, 1)}
    rows = [
        dict(chunks[i], chunk=chunks[i], rank=rank, cosine=dense.get(i), bm25=sparse.get(i),
             dense=dense_rank.get(i), sparse=sparse_rank.get(i), rrf=totals[i])
        for rank, i in enumerate(order, 1)
    ]
    return dict(question=question, rows=rows, selected=rows[:max(k, 0)],
                terms=tokens(question), model=EMBED, index=fingerprint, constant=RRF_K,
                dense_ms=round(1000 * (embedded - started)),
                total_ms=round(1000 * (time.perf_counter() - started)))


def retrieve(question, mode="hybrid", k=5):
    """Return up to k policy chunks in the requested search mode."""
    if mode not in ("dense", "sparse", "hybrid"):
        raise ValueError("Choose dense, sparse or hybrid")
    if k <= 0 or not tokens(question):
        return []
    if mode == "dense":
        order = dense_search(question)
    elif mode == "sparse":
        order = sparse_search(question)
    else:
        return [row["chunk"]
                for row in trace_retrieval(question, k)["selected"]]
    return [chunks[i] for i in order[:k]]


def chat_model():
    # Read each time so a saved model change works in an open Streamlit session.
    return (dotenv_values(ROOT / ".env").get("CHAT_MODEL") or CHAT or "").strip()


app = build_graph(trace_retrieval, post, chat_model)


def chat():
    while True:
        try:
            question = input("\nAsk (or quit): ").strip()
        except EOFError:
            break
        if question.lower() == "quit":
            break
        if not tokens(question):
            continue
        start = time.perf_counter()
        try:
            result = app.invoke({"question": question})
        except requests.RequestException:
            print("Embedding service unavailable. Please retry.")
            continue
        print(result["answer"])
        if not result["valid"]:
            print(result["reason"])
        print("Retrieved:", [c["id"] for c in result["context"]])
        print("Seconds:", round(time.perf_counter() - start, 2))


if __name__ == "__main__":
    try:
        print(f"Index {fingerprint}: {len(chunks)} chunks")
        if "--demo" not in sys.argv:
            chat()
            raise SystemExit
        questions = [
            "What is the QLE deadline?",
            "How much free money does my employer put into retirement?",
            "When am I eligible to contribute?",
        ]
        for question in questions:
            print(f"\n{question}")
            # Reuse both rankings so each question is embedded only once.
            dense = dense_search(question)
            sparse = sparse_search(question)
            hybrid = fuse(dense, sparse)
            for mode, order in (("dense", dense), ("sparse", sparse), ("hybrid", hybrid)):
                print(f"{mode:6}", [chunks[i]["id"] for i in order[:5]])
    finally:
        client.close()
