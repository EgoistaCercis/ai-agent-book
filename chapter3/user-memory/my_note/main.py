"""
本节Agent实验的最小实现：上下文压缩策略对比
"""

import json

from openai import OpenAI
from typing import List
import os
import logging
from models import AgentConfig, ToolCall
from memory_agent import MemoryAgent

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(name)s - %(message)s")
logger = logging.getLogger(__name__)


class ConversationAgent:
    def __init__(self, config:AgentConfig):
        self.config = config
        self.client = OpenAI(
            api_key=config.api_key,
            base_url=config.base_url
        )
        self.messages = []
        self._init_system_prompt()
        self.total_tokens = 0
        self.history_toolcall: List[ToolCall] = []
        self.memory_agent = MemoryAgent(config=self.config, conversation=self.messages)

    def _init_system_prompt(self):
        system_prompt = """You are a helpful and personalized assistant. 
        You have access to information about the user from previous conversations, which helps you provide personalized and contextual responses.

You MUST analyze the context, user's questions and memories in detail, and provide a comprehensive and detailed response.
"""
        self.messages.append({
            'role': 'system',
            'content': system_prompt
        })

    def _tools(self):
        return [
            {
                "type": "function",
                "function": {
                    "name": "search_web",
                    "description": "Search the web for information. Returns multiple search results with content from each webpage.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "The search query"
                            },
                            "num_results": {
                                "type": "integer",
                                "description": "Number of results to return (default: 5)",
                                "default": 5
                            }
                        },
                        "required": ["query"]
                    }
                }
            }
        ]

    @staticmethod
    def estimate_tokens(text: str) -> int:
        """快速估算文本 token 数，误差约 ±10-20%"""
        if not isinstance(text, str):
            text = str(text)
        cjk_count = sum(1 for ch in text if '\u4e00' <= ch <= '\u9fff')
        other_count = len(text) - cjk_count
        return cjk_count + other_count // 4

    @staticmethod
    def format_dark_gray(content):
        return f"\033[90m{content}\033[0m"
    
    def run(self, query, max_iterations: int = 10):
        iteration = 0
        memory = self.memory_agent.load_memory(memory_type='note_memories')
        if memory:
            query = query + memory
        self.messages.append({
            'role': 'user',
            'content': query
        })
        while iteration < max_iterations:
            iteration += 1
            resp = self.client.chat.completions.create(
                messages=self.messages,
                model=self.config.model,
            )
            message = resp.choices[0].message
            # if iteration == 1:
                # logger.info(message)

            if not message.tool_calls and message.content:
                str_ = self.format_dark_gray(message.content)
                logger.info(f'\n🤖 Assistant: {str_}\n')
                break
            
        # 更新memory
        self.memory_agent.run()


if __name__ == "__main__":
    # client = OpenAI(
    #     api_key=os.getenv('DASHSCOPE_API_KEY'),
    #     base_url=os.getenv('DASHSCOPE_BASE_URL=')
    # )
    # messages = [{
    #     'role': 'user',
    #     'content': '你好'
    # }]
    # resp = client.chat.completions.create(
    #     model='qwen3.6-flash',
    #     messages=messages
    # )
    # print(resp)

    config = AgentConfig(
        api_key='ollama',
        base_url=os.getenv('OLLAMA_BASE_URL'),
        model='qwen3:4b',
        context_window=512        
    )
    intro_messages = [
        "Hi! I'm Alex, a software developer who loves Python and machine learning.",
        "I'm currently working on a recommendation system project using PyTorch.",
        "I prefer dark themes in my IDE and always use type hints in my Python code."
    ]
    recall_messages = [
        "What do you remember about my work and preferences?",
        "Actually, I recently switched from PyTorch to JAX for better performance.",
        "Can you recommend tools for my recommendation system based on what you know about me?"
    ]
    agent = ConversationAgent(config=config)
    
    for i, msg in enumerate(intro_messages):
        print(f"\033[31m对话round：{i}\033[0m")
        print(f"👤 User: {msg}")
        agent.run(query=msg)
    print('='*50)
    for i, msg in enumerate(recall_messages):
        print(f"\033[31m测试round：{i}\033[0m")
        print(f"👤 User: {msg}")
        agent.run(query=msg)
    # print(os.getenv('OLLAMA_BASE_URL'))