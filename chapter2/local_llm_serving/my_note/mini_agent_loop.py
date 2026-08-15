from openai import OpenAI
import json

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

# messages = [{"role": "user", "content": "深圳当前的天气怎样"}]

# # 模型名要和 ollama list 里的一致，例如 qwen2.5:7b、llama3.1
# resp = client.chat.completions.create(
#     model="qwen3:0.6b",
#     messages=[{"role": "user", "content": "深圳当前的天气怎样"}],
#     tools=tools
# )
messages = [{"role": "system", "content": "你是一个助手，使用工具在需要时获取实时信息"},
            {"role": "user", "content": "深圳当前时间天气怎样"}
            ]

while True:
    resp = client.chat.completions.create(
    model="qwen3:0.6b",
    messages=messages,
    tools=tools
    )

    if not resp.choices[0].message.tool_calls:
        # print(f"原始回复：{resp}")
        print(f"模型回答：{resp.choices[0].message.content}")
        break

    if resp.choices[0].message.tool_calls:
        # 执行工具
        for tool_call in resp.choices[0].message.tool_calls:
            if tool_call.function.name == 'get_current_time':
                print(f"模型执行get_current_time")
                messages.append({
                    "role": "tool",
                    "content": get_current_time()
                })
            elif tool_call.function.name == 'get_weather':
                args = json.loads(tool_call.function.arguments)
                weather = get_weather(*args)
                print(f"模型执行get_weather，args:{args}")
                messages.append({
                    "role": "tool",
                    "content": weather
                })
