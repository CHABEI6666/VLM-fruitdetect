"""Milvus Dense + BM25 Sparse 混合检索 + Reranker"""
import os, json, requests, re
from dotenv import load_dotenv
from openai import OpenAI
from pymilvus import MilvusClient
from rank_bm25 import BM25Okapi

load_dotenv()

DB_FILE = "rag/mv6.db"
ITEMS_FILE = "rag/knowledge_items.json"
COLLECTION = "fruit_knowledge"
TOP_K_RECALL = 10
TOP_K_RERANK = 3

client = OpenAI(
    api_key=os.getenv("SILICONFLOW_API_KEY"),
    base_url=os.getenv("SILICONFLOW_BASE_URL"),
)

milvus = MilvusClient(DB_FILE)
milvus.load_collection(COLLECTION)

# ---- BM25 索引（按 fruit 分组）----
_items = json.load(open(ITEMS_FILE, encoding="utf-8"))
_bm25 = {}  # fruit → (idx_map, BM25Okapi)
for it in _items:
    f = it["fruit"]
    if f not in _bm25:
        _bm25[f] = {"docs": [], "texts": []}
    _bm25[f]["docs"].append(it)
    _bm25[f]["texts"].append(it["text"])

# 中文分词：简单用单字+2-gram
def _tokenize(text: str) -> list[str]:
    text = re.sub(r"[^\u4e00-\u9fff\w]", " ", text.lower())
    tokens = []
    chars = list(text.replace(" ", ""))
    for i, c in enumerate(chars):
        tokens.append(c)  # 单字
        if i < len(chars) - 1:
            tokens.append(chars[i] + chars[i+1])  # 2-gram
    return tokens

for f in _bm25:
    tokenized = [_tokenize(t) for t in _bm25[f]["texts"]]
    _bm25[f]["bm25"] = BM25Okapi(tokenized)

def _bm25_search(query: str, fruit: str, limit: int) -> list[dict]:
    """BM25 稀疏检索"""
    if fruit not in _bm25:
        return []
    q_tokens = _tokenize(query)
    scores = _bm25[fruit]["bm25"].get_scores(q_tokens)
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
    return [_bm25[fruit]["docs"][i] for i, _ in ranked[:limit]]


def embed(text: str) -> list[float]:
    return client.embeddings.create(
        model="BAAI/bge-large-zh-v1.5", input=[text]
    ).data[0].embedding


def rerank(query: str, docs: list[str]) -> list[float]:
    api_key = os.getenv("SILICONFLOW_API_KEY")
    base_url = os.getenv("SILICONFLOW_BASE_URL")
    resp = requests.post(
        base_url.replace("/v1", "") + "/v1/rerank",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "BAAI/bge-reranker-v2-m3", "query": query, "documents": docs},
    )
    results = resp.json()["results"]
    scores = [0.0] * len(docs)
    for r in results:
        scores[r["index"]] = r["relevance_score"]
    return scores


def search(query: str, fruit: str = None, top_k: int = TOP_K_RERANK) -> list[dict]:
    """混合检索：Dense(Milvus) + Sparse(BM25) → RRF → Reranker"""
    filter_expr = f'fruit == "{fruit}"' if fruit else None

    # 路1: Dense 向量检索
    q_emb = embed(query)
    dense_results = milvus.search(
        collection_name=COLLECTION,
        data=[q_emb], limit=TOP_K_RECALL, filter=filter_expr,
        output_fields=["doc_id", "fruit", "variety", "stage", "text", "images"],
    )
    dense_hits = {h["entity"]["doc_id"]: h for h in dense_results[0]}

    # 路2: Sparse BM25 关键词检索
    sparse_docs = _bm25_search(query, fruit, TOP_K_RECALL)
    sparse_hits = {d.get("doc_id", d["id"]): d for d in sparse_docs}

    # RRF 融合
    k = 60
    rrf = {}
    for rank, (doc_id, _) in enumerate(dense_hits.items()):
        rrf[doc_id] = rrf.get(doc_id, 0) + 1 / (k + rank + 1)
    for rank, (doc_id, _) in enumerate(sparse_hits.items()):
        rrf[doc_id] = rrf.get(doc_id, 0) + 1 / (k + rank + 1)

    merged = sorted(rrf.items(), key=lambda x: x[1], reverse=True)
    candidates = []
    for doc_id, _ in merged[:TOP_K_RECALL]:
        if doc_id in dense_hits:
            candidates.append(dense_hits[doc_id]["entity"])
        elif doc_id in sparse_hits:
            ent = sparse_hits[doc_id]
            # BM25返回的是dict，Milvus返回的entity也是dict，统一格式
            candidates.append(ent if "entity" not in ent else ent["entity"])
    # 去重
    seen = set()
    unique = []
    for c in candidates:
        did = c.get("doc_id", c.get("id", ""))
        if did not in seen:
            seen.add(did)
            unique.append(c)
    candidates = unique

    if not candidates:
        return []

    docs_text = [c["text"] for c in candidates]
    scores = rerank(query, docs_text)

    ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    top = []
    for ent, score in ranked[:top_k]:
        top.append({
            "doc_id": ent["doc_id"],
            "fruit": ent["fruit"],
            "variety": ent["variety"],
            "stage": ent["stage"],
            "text": ent["text"],
            "images": json.loads(ent["images"]) if ent.get("images") else [],
            "score": round(score, 4),
        })
    return top
