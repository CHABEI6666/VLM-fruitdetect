"""Milvus 知识库索引构建（官方推荐写法）"""
import os
import json
import time
import requests
from dotenv import load_dotenv
from pymilvus import MilvusClient, DataType

load_dotenv()

API_KEY = os.getenv("SILICONFLOW_API_KEY")
EMBED_URL = "https://api.siliconflow.cn/v1/embeddings"
ITEMS_FILE = "rag/knowledge_items.json"
DB_FILE = "rag/mv6.db"
COLLECTION = "fruit_knowledge"

# ===================== 1. 连接 =====================
# Milvus Lite: 本地文件数据库，无需服务端
milvus = MilvusClient(uri=DB_FILE)

if milvus.has_collection(COLLECTION):
    milvus.drop_collection(COLLECTION)

# ===================== 2. 定义 Schema =====================
# create_schema: 创建表结构定义
#   auto_id=False  → 我们手动指定主键 ID
#   enable_dynamic_field=True → 允许插入 Schema 里没定义的字段（灵活扩展）
schema = milvus.create_schema(auto_id=False, enable_dynamic_field=True)

# add_field: 往 Schema 里加字段
#   DataType.INT64   → 64 位整数
#   DataType.VARCHAR → 变长字符串，需指定 max_length
#   DataType.FLOAT_VECTOR → 浮点向量，需指定 dim（维度）
schema.add_field("id", DataType.INT64, is_primary=True)
schema.add_field("doc_id", DataType.VARCHAR, max_length=128)
schema.add_field("fruit", DataType.VARCHAR, max_length=32)
schema.add_field("variety", DataType.VARCHAR, max_length=64)
schema.add_field("stage", DataType.VARCHAR, max_length=32)
schema.add_field("text", DataType.VARCHAR, max_length=4000)
schema.add_field("images", DataType.VARCHAR, max_length=512)
schema.add_field("vector", DataType.FLOAT_VECTOR, dim=1024)

# ===================== 3. 创建索引 =====================
# prepare_index_params: 官方推荐方式，比手动拼 IndexParams 简洁
# add_index: 给指定字段加索引
#   AUTOINDEX → Milvus 自动选最优索引类型（HNSW/IVF等）
#   COSINE    → 余弦相似度，适合文本语义匹配
index_params = milvus.prepare_index_params()
index_params.add_index(field_name="vector", index_type="AUTOINDEX", metric_type="COSINE")

# 创建 Collection（表 + 索引 一步到位）
milvus.create_collection(collection_name=COLLECTION, schema=schema, index_params=index_params)
print(f"Collection '{COLLECTION}' 创建完成")

# ===================== 4. 嵌入函数 =====================
def batch_embed(texts: list[str]) -> list[list[float]]:
    """调 SiliconFlow API 生成 1024 维文本向量，带重试"""
    for attempt in range(3):
        resp = requests.post(
            EMBED_URL,
            headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
            json={"model": "BAAI/bge-large-zh-v1.5", "input": texts},
            timeout=30,
        )
        if resp.status_code == 200 and resp.json().get("data"):
            return [d["embedding"] for d in resp.json()["data"]]
        time.sleep(3)
    raise RuntimeError("Embedding 失败")

# ===================== 5. 读取知识 → 向量化 → 写入 =====================
with open(ITEMS_FILE, encoding="utf-8") as f:
    items = json.load(f)
print(f"知识条目: {len(items)} 条")

embeddings = []
ok_ids = []
for i, item in enumerate(items):
    try:
        emb = batch_embed([item["text"]])[0]
        embeddings.append(emb)
        ok_ids.append(i)
    except Exception:
        pass  # 跳过失败的（API 限流）
    if i > 0 and i % 3 == 0:
        time.sleep(3)
        print(f"  进度: {i+1}/{len(items)}")

items = [items[k] for k in ok_ids]
print(f"向量化: {len(embeddings)}/{len(items)} 条")

# 组装数据，批量写入
data = [{
    "id": i,
    "vector": emb,
    "doc_id": item["id"],
    "fruit": item["fruit"],
    "variety": item.get("variety", ""),
    "stage": item.get("stage", ""),
    "text": item["text"][:4000],
    "images": json.dumps(item.get("images", []), ensure_ascii=False),
} for i, (item, emb) in enumerate(zip(items, embeddings))]

milvus.insert(collection_name=COLLECTION, data=data)
print(f"写入 {len(data)} 条")

# ===================== 6. 加载 + 验证 =====================
# load_collection: 把数据加载到内存，之后才能 search/query
milvus.load_collection(COLLECTION)

q = "苹果 洛川 适熟可摘"
q_emb = batch_embed([q])[0]
results = milvus.search(
    collection_name=COLLECTION,
    data=[q_emb],
    limit=3,
    output_fields=["doc_id", "fruit", "variety", "stage", "text"],
)
print(f"\n检索测试: '{q}'")
for hit in results[0]:
    ent = hit["entity"]
    print(f"  score={hit['distance']:.3f} | {ent['fruit']} / {ent['variety']} / {ent['stage']}")

print(f"\n索引完成: {DB_FILE}")
