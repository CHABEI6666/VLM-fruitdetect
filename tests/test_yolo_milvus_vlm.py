"""YOLO → Milvus → Reranker → VLM 完整流水线"""
import os
import json
import base64
import cv2
from dotenv import load_dotenv
from ultralytics import YOLO
from openai import OpenAI

# 加载 retriever 的 search 函数
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "rag"))
from retriever import search as rag_search

load_dotenv()

# ===================== 配置 =====================
MODEL_PATH = r"C:\Users\dyvbr\Desktop\基于VLM的水果分拣项目\runs\detect\train-3\weights\best.pt"
IMAGE_PATH = r"C:\Users\dyvbr\Desktop\基于VLM的水果分拣项目\data\fruit-detection-dataset\fruit-detection-dataset\images\val\mixed_10.jpg"
KNOWLEDGE_IMAGES = r"C:\Users\dyvbr\Desktop\基于VLM的水果分拣项目\rag\knowledge"
OUTPUT_DIR = "test_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

CLASS_NAMES = ['apple', 'avacado', 'banana', 'guava', 'kiwi', 'mango', 'orange', 'peach', 'pineapple']

client = OpenAI(
    api_key=os.getenv("SILICONFLOW_API_KEY"),
    base_url=os.getenv("SILICONFLOW_BASE_URL"),
)

# ===================== 第一步：YOLO 检测 =====================
model = YOLO(MODEL_PATH)
results = model(IMAGE_PATH, conf=0.4, iou=0.5)[0]
img = cv2.imread(IMAGE_PATH)
h, w = img.shape[:2]

detections = []
for box in results.boxes:
    cls_id = int(box.cls[0])
    conf = float(box.conf[0])
    x1, y1, x2, y2 = box.xyxy[0].tolist()
    x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2))
    detections.append({"class": CLASS_NAMES[cls_id], "conf": conf, "box": (x1, y1, x2, y2)})

print(f"YOLO 检测到 {len(detections)} 个水果:\n")
for i, d in enumerate(detections):
    print(f"  [{i}] {d['class']} (conf={d['conf']:.2f})")

# 画框
annotated = img.copy()
for d in detections:
    x1, y1, x2, y2 = d['box']
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(annotated, f"{d['class']} {d['conf']:.2f}", (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
cv2.imwrite(os.path.join(OUTPUT_DIR, "yolo_detection.jpg"), annotated)

# ===================== 第二步：Milvus + Reranker → VLM =====================
print(f"\n{'='*50}")
print("Milvus → Reranker → VLM 精细判断:")

for i, d in enumerate(detections):
    x1, y1, x2, y2 = d['box']
    crop = img[y1:y2, x1:x2]
    crop_path = os.path.join(OUTPUT_DIR, f"crop_{i}_{d['class']}.jpg")
    cv2.imwrite(crop_path, crop)

    # 2a. Milvus + Reranker 检索专业知识（不限阶段，取 top-3 覆盖未熟/适熟/过熟）
    fruit_class = d['class']
    knowledge_hits = rag_search(f"{fruit_class} 成熟度", fruit=fruit_class, top_k=3)

    if knowledge_hits:
        # 合并 top-3 的知识文本
        know_parts = []
        all_ref_images = []
        for hit in knowledge_hits:
            know_parts.append(f"【{hit['variety']} / {hit['stage']}】\n{hit['text'][:500]}")
            all_ref_images.extend(hit.get("images", []))
        know_text = "\n\n---\n\n".join(know_parts)
        ref_images = list(set(all_ref_images))  # 去重
        variety = knowledge_hits[0]["variety"]
    else:
        know_text = f"暂无{fruit_class}的专业知识"
        variety, stage, ref_images = "", "", []

    print(f"\n  [{i}] {d['class']} (conf={d['conf']:.2f})")
    print(f"      RAG → {variety} + {len(knowledge_hits)-1} 条")

    # 2b. 编码裁图 + 参考图，送给 VLM
    _, buf = cv2.imencode(".jpg", crop)
    crop_b64 = base64.b64encode(buf).decode("utf-8")

    # 准备 prompt 内容：裁图 + 参考图 + 知识 + 指令
    content_parts = [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{crop_b64}"}},
    ]

    # 添加参考图（如果存在）
    for ref_path in ref_images:
        abs_path = os.path.join(KNOWLEDGE_IMAGES, "..", ref_path)  # rag/knowledge/../images/...
        abs_path = os.path.normpath(abs_path)
        if os.path.exists(abs_path):
            ref_img = cv2.imread(abs_path)
            _, ref_buf = cv2.imencode(".jpg", ref_img)
            ref_b64 = base64.b64encode(ref_buf).decode("utf-8")
            content_parts.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{ref_b64}"},
            })

    # 知识文本 + 指令
    prompt_text = f"""你是一个水果品质检测专家。YOLO检测到这个水果是「{d['class']}」。

以下是知识库提供的该水果不同品种、不同成熟阶段的判断标准：

---
{know_text}
---

请对比裁图中的水果外观特征与知识库标准，用中文判断：
1. 品种：最可能是哪个品种
2. 成熟度：未熟 / 适熟可摘 / 过熟（三选一）
3. 建议：是否可以采摘（只针对适熟的说"可以摘"）

简洁回答，每项一行。"""

    content_parts.append({"type": "text", "text": prompt_text})

    response = client.chat.completions.create(
        model="Qwen/Qwen3-VL-8B-Instruct",
        messages=[{"role": "user", "content": content_parts}],
        stream=False,
    )

    result = response.choices[0].message.content
    print(f"      VLM → {result}")

print(f"\n标注图: {OUTPUT_DIR}/yolo_detection.jpg")
print(f"裁剪图: {OUTPUT_DIR}/crop_*.jpg")
