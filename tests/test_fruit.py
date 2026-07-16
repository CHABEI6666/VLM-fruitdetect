import os
import base64
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.getenv("SILICONFLOW_API_KEY"),
    base_url=os.getenv("SILICONFLOW_BASE_URL"),
)

# 读取图片并转 base64
image_path = r"C:\Users\dyvbr\Desktop\基于VLM的水果分拣项目\rag\去除图片文字.png"
with open(image_path, "rb") as f:
    image_b64 = base64.b64encode(f.read()).decode("utf-8")

response = client.chat.completions.create(
    model="Qwen/Qwen3-VL-8B-Instruct",
    messages=[
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                },
                {
                    "type": "text",
                    "text": "这张图片里有什么水果？请用中文回答，列出所有你能识别的水果名称与种类，只要输出水果与种类名字与种类。如果图片中有多个，请按从左往右，从上到下的顺序逐个列出。",
                },
            ],
        }
    ],
    stream=False,
)

print(response.choices[0].message.content)
