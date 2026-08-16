from openai import OpenAI
import time
import statistics
import copy

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",   # 任意非空字符串，Ollama 不校验
)

def stream_once(messages):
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

    return ttft

def main():
    filler = "这是用于填充稳定前缀的一段文本，保持完全不变。"
    system = "# 稳定操作手册\n" + filler * 200   # 约数千 token

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": "只回复：READY"},
    ]

    # 深拷贝防止污染
    messages1 = copy.deepcopy(messages)

    hits = []
    no_hits = []

    for i in range(7):
        # 第一次发送前缀写入kv-cache
        stream_once(messages)
        # 获取命中的ttft
        ttft1 = stream_once(messages)
        hits.append(ttft1)

        # 破坏前缀，计算ttft
        messages1[0]['content'] = f"M{i:07d}" + messages[0]['content'][8:]
        ttft2 = stream_once(messages1)
        no_hits.append(ttft2)
        print(f"第{i+1}轮，命中的ttft:{ttft1 :.4f}.未命中的ttft:{ttft2 :.4f}")
    print(f"平均命中ttft:{statistics.fmean(hits) :.4f},平均未命中ttft:{statistics.fmean(no_hits) :.4f}")

if __name__ == "__main__":
    main()