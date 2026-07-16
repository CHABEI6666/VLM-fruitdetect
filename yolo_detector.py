"""YOLO 检测模块"""
import cv2
import numpy as np
from ultralytics import YOLO

MODEL_PATH = r"C:\Users\dyvbr\Desktop\基于VLM的水果分拣项目\runs\detect\train-3\weights\best.pt"
CLASS_NAMES = ['apple', 'avocado', 'banana', 'guava', 'kiwi', 'mango', 'orange', 'peach', 'pineapple']

yolo = YOLO(MODEL_PATH)


def detect(image_input):
    """
    输入：图片路径(str) 或 Gradio 上传的 RGB numpy 数组
    返回：(原始BGR图, 标注BGR图, 检测列表)
    """
    if isinstance(image_input, str):
        img_bgr = cv2.imread(image_input)
        if img_bgr is None:
            raise Exception("图片读取失败")
    elif isinstance(image_input, np.ndarray):
        img_bgr = cv2.cvtColor(image_input, cv2.COLOR_RGB2BGR)
    else:
        raise TypeError("仅支持路径或 numpy 数组")

    h, w = img_bgr.shape[:2]
    results = yolo(img_bgr, conf=0.4, iou=0.5)[0]

    detections = []
    for box in results.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        detections.append({
            "class": CLASS_NAMES[cls_id],
            "conf": conf,
            "box": (max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2))),
        })

    draw_bgr = img_bgr.copy()
    for d in detections:
        x1, y1, x2, y2 = d["box"]
        label = f"{d['class']} {d['conf']:.2f}"
        cv2.rectangle(draw_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(draw_bgr, label, (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    return img_bgr, draw_bgr, detections
