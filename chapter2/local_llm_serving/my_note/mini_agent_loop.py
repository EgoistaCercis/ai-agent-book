from openai import OpenAI
import json
import time

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",   # 任意非空字符串，Ollama 不校验
)

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "获取某个城市某个时间的天气",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市，比如：北京"},
                    "time": {"type": "string", "description": "时间，比如：2026-01-01-14:00"},
                },
                "required": ["city", "time"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "获取当前时间",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

def get_weather(city, time=None):
    return f"{city}在{time}的天气是晴朗！"

def get_current_time():
    return "2026-08-15-14:00"

def execute_tool(name, args):
    if name == 'get_weather':
        return get_weather(**args)
    elif name == 'get_current_time':
        return get_current_time()
    return None

messages = [{"role": "system", "content": "你是一个助手，使用工具在需要时获取实时信息"},
            {"role": "user", "content": "深圳当前时间天气怎样"}
            ]

stream = True

def process_stream(resp, messages):
    model_response = ""
    thinking_shown = False
    content_shown = False
    assistant_tool_calls = []   # 按 index 累积 assistant 的 tool_calls

    for chunk in resp:
        delta = chunk.choices[0].delta

        reasoning = getattr(delta, 'reasoning', None) or getattr(delta, 'reasoning_content', None)
        content = getattr(delta, 'content', '')
        tool_calls = getattr(delta, 'tool_calls', None)

        if reasoning:
            if not thinking_shown:
                print("模型思考：", end='', flush=True)
                thinking_shown = True
            print(reasoning, end='', flush=True)
            time.sleep(0.1)

        if content:
            if not content_shown:
                print("模型回复：", end='', flush=True)
                content_shown = True
            print(content, end='', flush=True)
            model_response += content
            time.sleep(0.1)

        if tool_calls:
            for tc in tool_calls:
                idx = tc.index
                while len(assistant_tool_calls) <= idx:
                    assistant_tool_calls.append({
                        "id": "", "type": "function",
                        "function": {"name": "", "arguments": ""},
                    })
                acc = assistant_tool_calls[idx]
                if tc.id:
                    acc["id"] = tc.id
                if getattr(tc, 'type', None):
                    acc["type"] = tc.type
                if tc.function.name:
                    acc["function"]["name"] = tc.function.name
                if tc.function.arguments:
                    acc["function"]["arguments"] += tc.function.arguments  # 跨 chunk 拼接

    if assistant_tool_calls:
        # 先把 assistant 的 tool_calls 消息放回去
        messages.append({
            "role": "assistant",
            "content": model_response or None,
            "tool_calls": assistant_tool_calls,
        })
        # 再追加 tool 结果
        for tc in assistant_tool_calls:
            name = tc["function"]["name"]
            args = json.loads(tc["function"]["arguments"])
            tool_res = execute_tool(name, args)
            print(f"工具执行结果：{tool_res}")
            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": tool_res,
            })
        return False   # 继续循环，让模型基于工具结果生成最终答案

    if model_response:
        messages.append({"role": "assistant", "content": model_response})
        return True
    return False


max_iterations = 10
for _ in range(max_iterations):
    resp = client.chat.completions.create(
        model="qwen3:0.6b", messages=messages, tools=tools, stream=stream
    )

    if stream:
        done = process_stream(resp, messages)
        if done:
            break
    else:
        msg = resp.choices[0].message
        messages.append(msg)          # 原样追加 assistant 消息（含 tool_calls）
        if not msg.tool_calls:
            print(f"模型回答：{msg.content}")
            break
        for tool_call in msg.tool_calls:
            name = tool_call.function.name
            args = json.loads(tool_call.function.arguments)
            tool_res = execute_tool(name, args)
            print(f"模型执行{name}，args:{args}")
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,   # ← 补上 tool_call_id
                "content": tool_res,
            })

