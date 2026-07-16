"""YOLOv8 水果检测训练脚本
参照人脸识别项目的训练方式，适配 dataset_fruit 数据集
"""
from ultralytics import YOLO

# ===================== 配置 =====================
DATA  = r"C:\Users\dyvbr\Desktop\基于VLM的水果分拣项目\data\data.yaml"                  # 数据集配置

# ===================== 训练 =====================
if __name__ == "__main__":
    model = YOLO("yolov8n.pt")

    print(f"数据集: {DATA}")
    print(f"开始训练...\n")

    results = model.train(
        data=DATA,
        epochs=300,
        imgsz=640 ,
        batch=16 ,
        device=0,
        lr0=0.005,
        # ---- 数据增强----
        mosaic=0.7,
        mixup=0.3,
        # ---- 其他 ----
        workers=0,
        single_cls=False,          # 多类检测
        patience=30,              # 50 轮不涨就早停
        save=True,
        plots=True,               # 生成训练曲线图
    )

    # 训练完自动验证
    print("\n训练完成，开始验证...")
    metrics = model.val()
    print(f"\n  mAP50:    {metrics.box.map50:.4f}")
    print(f"  mAP50-95: {metrics.box.map:.4f}")
    print(f"\n模型保存在: {model.trainer.save_dir / 'weights' / 'best.pt'}")
