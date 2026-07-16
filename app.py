"""水果成熟度检测 — Gradio 界面"""
import cv2
import gradio as gr
from yolo_detector import detect as yolo_detect
from analyzer import analyze


def detect_and_analyze(image_rgb):
    """Gradio 回调：上传图片 → 检测 → 分析 → 结果"""
    origin_bgr, draw_bgr, detections = yolo_detect(image_rgb)

    if not detections:
        return image_rgb, "未检测到水果", [], []

    table_rows = []
    gallery_items = []
    summary_lines = []

    for i, d in enumerate(detections):
        x1, y1, x2, y2 = d["box"]
        crop_bgr = origin_bgr[y1:y2, x1:x2]
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)

        result = analyze(crop_bgr)

        table_rows.append([
            f"#{i+1}", result["category"], f"{d['conf']:.2f}",
            result["maturity"], result["quality"], result["advice"]
        ])
        quality = result.get("quality", "")
        top_var = "、".join(result.get("varieties", [])) if "好果" in quality or "好" in quality[:2] else "-"
        gallery_items.append((crop_rgb, f"#{i+1} {result['category']}: {result['maturity']} [{top_var}]"))
        summary_lines.append(
            f"#{i+1} {result['category']} → 成熟度:{result['maturity']} | 品质:{result['quality']} | 建议:{result['advice']}"
            + (f" | 可能品种:{top_var}" if top_var != "-" else "")
        )

    output_rgb = cv2.cvtColor(draw_bgr, cv2.COLOR_BGR2RGB)
    return output_rgb, "\n".join(summary_lines), gallery_items, table_rows


# ===================== Gradio 界面 =====================
with gr.Blocks(title="水果成熟度检测") as demo:
    gr.Markdown("# 🍎 水果成熟度检测系统")
    gr.Markdown("YOLO 检测 → Milvus 知识检索 → VLM 专家判断")

    with gr.Row():
        with gr.Column(scale=1):
            input_img = gr.Image(label="上传水果图片", type="numpy")
            btn = gr.Button("开始检测", variant="primary")
        with gr.Column(scale=1):
            output_img = gr.Image(label="检测标注结果")
            summary = gr.Textbox(label="汇总分析", lines=6)

    with gr.Row():
        gallery = gr.Gallery(label="单果分析", columns=4, height=200)

    table = gr.Dataframe(
        headers=["序号", "类别", "置信度", "成熟度", "品质", "建议"],
        label="详细数据",
    )

    btn.click(
        fn=detect_and_analyze,
        inputs=[input_img],
        outputs=[output_img, summary, gallery, table],
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=8888, share=False)
