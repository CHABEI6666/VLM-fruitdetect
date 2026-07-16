"""解析 knowledge/*.md → 知识条目列表"""
import os
import re
import json

KNOWLEDGE_DIR = "rag/knowledge"
OUTPUT = "rag/knowledge_items.json"

STAGE_PATTERNS = {
    "未熟": re.compile(r"(?:^|\n)(?:.*?未熟期|.*?\*\*未熟\*\*)"),
    "适熟": re.compile(r"(?:^|\n)(?:.*?适熟可摘期|.*?\*\*适熟可摘\*\*)"),
    "过熟": re.compile(r"(?:^|\n)(?:.*?过熟期(?!.*严重)|.*?\*\*过熟\*\*)"),
}

items = []

for fname in sorted(os.listdir(KNOWLEDGE_DIR)):
    if not fname.endswith(".md"):
        continue
    fruit = fname.replace(".md", "")

    with open(os.path.join(KNOWLEDGE_DIR, fname), encoding="utf-8") as f:
        content = f.read()

    # 按 ## 品种切分
    varieties = re.split(r"\n## ", content)
    for var_block in varieties:
        if not var_block.startswith("# "):  # 跳过第一段（标题）
            var_block = "## " + var_block

        # 提取品种名
        var_match = re.match(r"## (.+)", var_block)
        if not var_match or var_match.group(1).startswith("图片"):
            continue
        variety = var_match.group(1).strip()

        # 提取图片路径
        images = re.findall(r"!\[.*?\]\((images/.+?)\)", var_block)

        # 识别成熟阶段：按「未熟」「适熟」「过熟」关键词分块
        # 先找到所有阶段标记的位置
        stage_positions = []
        for stage_name, pattern in STAGE_PATTERNS.items():
            for m in pattern.finditer(var_block):

                start = m.start()
                # 向前找到行首
                line_start = var_block.rfind("\n", 0, start) + 1
                stage_positions.append((line_start, stage_name))

        stage_positions.sort()

        # 按阶段位置切分
        for i, (pos, stage) in enumerate(stage_positions):
            # 找到下一阶段的开始位置
            next_pos = stage_positions[i + 1][0] if i + 1 < len(stage_positions) else len(var_block)
            text = var_block[pos:next_pos].strip()

            # 去掉阶段标题行本身（仅当描述跨多行时）
            text_lines = text.split("\n")
            if len(text_lines) > 3:
                text = "\n".join(text_lines[1:]).strip()

            if len(text) < 20:
                continue

            items.append({
                "id": f"{fruit}_{variety}_{stage}",
                "fruit": fruit,
                "variety": variety,
                "stage": stage,
                "text": text,
                "images": images if images else [],
            })

# 输出
with open(OUTPUT, "w", encoding="utf-8") as f:
    json.dump(items, f, ensure_ascii=False, indent=2)

print(f"切出 {len(items)} 条知识:")
for item in items:
    img_info = f" [图: {len(item['images'])}张]" if item['images'] else ""
    print(f"  {item['id']}{img_info}")
    print(f"    → {item['text'][:80]}...")
print(f"\n输出: {OUTPUT}")
