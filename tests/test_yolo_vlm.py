"""YOLO + VLM 联合测试：YOLO检测 → 裁剪 → VLM精细判断"""
import os
import base64
import cv2
from dotenv import load_dotenv
from ultralytics import YOLO
from openai import OpenAI

load_dotenv()

# ===================== 配置 =====================
MODEL_PATH = r"C:\Users\dyvbr\Desktop\基于VLM的水果分拣项目\runs\detect\train-3\weights\best.pt"
IMAGE_PATH = r"C:\Users\dyvbr\Desktop\基于VLM的水果分拣项目\data\fruit-detection-dataset\fruit-detection-dataset\images\val\mixed_2.jpg"
OUTPUT_DIR = "test_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 类别名
CLASS_NAMES = ['apple', 'avacado', 'banana', 'guava', 'kiwi', 'mango', 'orange', 'peach', 'pineapple']

# ===================== 第一步：YOLO 检测 =====================
model = YOLO(MODEL_PATH)
results = model(IMAGE_PATH, conf=0.4, iou=0.5)[0]  # conf阈值 + NMS
img = cv2.imread(IMAGE_PATH)
h, w = img.shape[:2]

detections = []
for box in results.boxes:
    cls_id = int(box.cls[0])  #类别
    conf = float(box.conf[0])  #置信度
    x1, y1, x2, y2 = box.xyxy[0].tolist()
    x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2))   #框
    detections.append({
        "class": CLASS_NAMES[cls_id],
        "conf": conf,
        "box": (x1, y1, x2, y2),
    })

print(f"YOLO 检测到 {len(detections)} 个水果:\n")
for i, d in enumerate(detections):
    print(f"  [{i}] {d['class']} (置信度: {d['conf']:.2f}) @ {d['box']}")

# 画框保存
annotated = img.copy()
for d in detections:
    x1, y1, x2, y2 = d['box']
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(annotated, f"{d['class']} {d['conf']:.2f}", (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
cv2.imwrite(os.path.join(OUTPUT_DIR, "yolo_detection.jpg"), annotated)

# ===================== 第二步：VLM 精细判断 =====================
client = OpenAI(
    api_key=os.getenv("SILICONFLOW_API_KEY"),
    base_url=os.getenv("SILICONFLOW_BASE_URL"),
)

print(f"\n{'='*50}")
print("VLM 精细判断:")

for i, d in enumerate(detections):
    x1, y1, x2, y2 = d['box']
    crop = img[y1:y2, x1:x2]
    crop_path = os.path.join(OUTPUT_DIR, f"crop_{i}_{d['class']}.jpg")
    cv2.imwrite(crop_path, crop)

    # 编码为 base64
    _, buf = cv2.imencode(".jpg", crop)
    crop_b64 = base64.b64encode(buf).decode("utf-8")

    prompt = f"""这是一个水果，YOLO初步识别为「{d['class']}」。
请用中文回答，判断以下三项：
1. 成熟度：未熟 / 适熟可摘 / 过熟
2. 品质：表面有无瑕疵、碰伤、变色
3. 建议：是否可以采摘（只针对适熟的说"可以摘"）

请用简洁的一句话回答，不要展开。"""

    response = client.chat.completions.create(
        model="Qwen/Qwen3-VL-8B-Instruct",
        messages=[{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{crop_b64}"}},
                {"type": "text", "text": prompt},
            ],
        }],
        stream=False,
    )

    result = response.choices[0].message.content
    print(f"\n  [{i}] {d['class']} (conf={d['conf']:.2f})")
    print(f"      → {result}")

print(f"\n标注图: {OUTPUT_DIR}/yolo_detection.jpg")
print(f"裁剪图: {OUTPUT_DIR}/crop_*.jpg")
