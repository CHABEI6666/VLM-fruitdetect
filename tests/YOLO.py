from ultralytics import YOLO
import cv2

MODEL_PATH = r"C:\Users\dyvbr\Desktop\基于VLM的水果分拣项目\runs\detect\train-3\weights\best.pt"
CLASS_NAMES = ['apple', 'avocado', 'banana', 'guava', 'kiwi', 'mango', 'orange', 'peach', 'pineapple']
yolo = YOLO(MODEL_PATH)


def yolo_detect(image_path):
    # 读取图片
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError("图片读取失败，请检查路径是否正确")
    h, w = img.shape[:2]
    # 推理传入图像数组，不用重复读文件
    results = yolo(img, conf=0.4, iou=0.5)[0]

    detections = []
    for box in results.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        # 边界限制
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(w, int(x2)), min(h, int(y2))
        detections.append({
            "class": CLASS_NAMES[cls_id],
            "conf": conf,
            "box": (x1, y1, x2, y2),
        })

    print(f"YOLO 检测到 {len(detections)} 个水果:\n")
    for i, d in enumerate(detections):
        print(f"  [{i}] {d['class']} (置信度: {d['conf']:.2f}) @ {d['box']}")

    # 在原图上绘制检测框
    draw_img = img.copy()
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        text = f"{det['class']} {det['conf']:.2f}"
        cv2.rectangle(draw_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(draw_img, text, (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # 返回绘制好的图像 + 原始检测结果
    return draw_img, results


if __name__ == "__main__":
    img_path = r"C:\Users\dyvbr\Desktop\基于VLM的水果分拣项目\data\fruit-detection-dataset\fruit-detection-dataset\images\val\mixed_16.jpg"
    draw_image, data = yolo_detect(img_path)
    # 正确窗口展示函数
    cv2.imshow("Fruit Detect Result", draw_image)
    cv2.waitKey(0)
    # 释放所有窗口
    cv2.destroyAllWindows()