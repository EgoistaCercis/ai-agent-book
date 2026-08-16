from openai import OpenAI
import time

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",   # 任意非空字符串，Ollama 不校验
)

messages = [{"role": "system", "content": "你是一个智能助手，回答用户问题"},
            {"role": "user", "content": "介绍深圳"}
            ]

start = time.perf_counter()

resp = client.chat.completions.create(
    model="qwen3:0.6b", messages=messages, stream=True
)

ttft = None

for chunk in resp:
    delta = chunk.choices[0].delta
    # 流式输出的第一个chunk可能为空
    text = (
            getattr(delta, "content", None)
            or getattr(delta, "reasoning_content", None)
            or getattr(delta, "reasoning", None)
        )
    if text:
        if ttft is None:
            ttft = time.perf_counter() - start

# 墙钟
total = time.perf_counter() - start

print(f"ttft:{ttft :.4f}, total:{total :.4f}")
