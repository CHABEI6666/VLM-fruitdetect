"""RAG + VLM 分析模块"""
import os, sys, re, base64, time, cv2, json
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "rag"))

vlm = OpenAI(
    api_key=os.getenv("SILICONFLOW_API_KEY"),
    base_url=os.getenv("SILICONFLOW_BASE_URL"),
)


def _vlm_call(messages, max_retries=3):
    for attempt in range(max_retries):
        try:
            resp = vlm.chat.completions.create(
                model="Qwen/Qwen3-VL-8B-Instruct", messages=messages, stream=False,
            )
            return resp.choices[0].message.content.strip()
        except Exception:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                raise


def _load_rules(category: str) -> str:
    """读取该水果的通用法则 + 品种区分"""
    md_path = os.path.join(os.path.dirname(__file__), "rag", "knowledge", f"{category}.md")
    if not os.path.exists(md_path):
        return ""
    with open(md_path, encoding="utf-8") as f:
        content = f.read()
    parts = []
    for section in ["品种快速区分", "通用成熟度判断法则"]:
        m = re.search(rf"## {section}\n(.*?)(?=\n## |\Z)", content, re.DOTALL)
        if m:
            parts.append(m.group(1).strip())
    return "\n".join(parts)


def analyze(crop_bgr) -> dict:
    from rag.retriever import search as rag_search

    _, buf = cv2.imencode(".jpg", crop_bgr)
    crop_b64 = base64.b64encode(buf).decode("utf-8")

    # ---- VLM#1：识别大类 + 外观 ----
    raw = _vlm_call([{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{crop_b64}"}},
        {"type": "text", "text": "识别图中水果，只输出两行：\n第一行：水果英文名（如apple、banana）\n第二行：简要外观（每个水果的果皮或果肉颜色，也可以分析果型与果柄以及果核，20字内）"},
    ]}])
    lines1 = [l.strip().lower() for l in raw.split("\n") if l.strip()]
    category = lines1[0] if lines1 else "unknown"
    appearance = lines1[1] if len(lines1) > 1 else ""
    print(f"[VLM#1] {category} | {appearance}")

    # ---- RAG 检索（只用外观，规则留给VLM#2）----
    rules = _load_rules(category)
    query = f"{category} 成熟度 {appearance}"
    hits = rag_search(query, fruit=category, top_k=3)
    print(f"[RAG] query='{query}'")
    for h in (hits or []):
        print(f"  → {h['variety']} / {h['stage']} (score={h['score']})")

    know_parts = []
    for h in (hits or []):
        know_parts.append(f"【{h['variety']} / {h['stage']}】{h['text'][:350]}")
    know_text = "\n\n".join(know_parts) if know_parts else "无知识库数据"

    top_varieties = list(dict.fromkeys(
        h["variety"] for h in (hits or []) if h["variety"]
    ))[:3]

    # ---- VLM#2：精细判断（规则+知识一起给）----
    prompt2 = f"""你是水果质检专家。图中是{category}。

{rules}

成熟度标准：
{know_text}

请严格按以下三行输出（不要编号、不要多余文字）：
第1行：成熟度（只写三个词之一：未熟、适熟可摘、过熟）
第2行：品质（只写：好果、坏果、或 瑕疵果+简述）
第3行：分拣建议（一句话）"""

    result = _vlm_call([{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{crop_b64}"}},
        {"type": "text", "text": prompt2},
    ]}])

    lines = [l.strip() for l in result.split("\n") if l.strip()]
    return {
        "category": category,
        "maturity": lines[0] if len(lines) > 0 else "-",
        "quality": lines[1] if len(lines) > 1 else "-",
        "advice": lines[2] if len(lines) > 2 else "-",
        "varieties": top_varieties,
    }
