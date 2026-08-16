from kv_cache_ import client
import concurrent.futures
import statistics
import time


concurrent_nums = [1, 2, 4, 8]

messages = [{"role": "system", "content": "你是一个智能助手，回答用户问题"},
            {"role": "user", "content": "介绍深圳"}
            ]

def stream_once(messages):
    start = time.perf_counter()

    resp = client.chat.completions.create(
        model="qwen3:0.6b", messages=messages, stream=True, stream_options={"include_usage": True},
    )

    ttft = None
    usage_tokens = 0

    for chunk in resp:
        # print(chunk)
        if chunk.usage:
            usage_tokens = chunk.usage.completion_tokens

        if not chunk.choices:
            continue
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

    total = time.perf_counter() - start
    decode_tps = usage_tokens / (total - ttft)
    return {'ttft': ttft, 'completion_tokens': usage_tokens, 'decode_tps': decode_tps}

stream_once(messages)  # 1) warmup(预热)，排除冷启动
rounds = 5             # 2) 每档重复多轮

for concurrent_num in concurrent_nums:
    ttft_samples = []
    agg_tps_list = []
    for _ in range(rounds):
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrent_num) as executor:
            batch_start = time.perf_counter()
            tasks = [executor.submit(stream_once, messages) for _ in range(concurrent_num)]
            results = [f.result() for f in tasks]
            batch_wall = time.perf_counter() - batch_start

            ttft_samples.extend(r['ttft'] for r in results)
            total_tokens = sum(r['completion_tokens'] for r in results)
            agg_tps_list.append(total_tokens / batch_wall)   # ← 真正的聚合吞吐

    print(f"{concurrent_num}线程, 中位TTFT:{statistics.median(ttft_samples):.4f}s, "
          f"聚合吞吐:{statistics.median(agg_tps_list):.1f}tok/s")