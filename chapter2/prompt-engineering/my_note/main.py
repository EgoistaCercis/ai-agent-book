from openai import OpenAI

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
MODEL = "qwen3:4b"

# 测试集：只取 2 条，答案可自动判分
EXAMPLES = [
    {"q": "一个苹果2元，小明买了3个，一共多少元？", "a": "6"},
    {"q": "把'猫追老鼠'改成被动语态", "a": "老鼠被猫追"},
]

def build_prompt(q, variant):
    if variant == "zero-shot":
        return f"回答问题，只输出答案：\n{q}"
    if variant == "few-shot":
        return (
            "示例1：\n问题：一个苹果3元，买了2个，一共多少元？\n答案：6\n\n"
            "示例2：\n问题：把'狗咬人'改成被动语态\n答案：人被狗咬\n\n"
            f"现在回答，只输出答案：\n{q}"
        )
    if variant == "cot":
        return f"回答问题，先写出推理过程，最后给出答案：\n{q}"
    if variant == "role":
        return f"你是一名经验丰富的小学老师。回答问题，只输出答案：\n{q}"

def run(variant):
    for e in EXAMPLES:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": build_prompt(e["q"], variant)}],
            temperature=0,
        )
        out = resp.choices[0].message.content.strip()
        ok = (e["a"] in out)          # 简易判分：答案出现在输出里
        print(f"  [{'✓' if ok else '✗'}] {e['q']} -> {out!r}")

for v in ["zero-shot", "few-shot", "cot", "role"]:
    print("=" * 30, v)
    run(v)