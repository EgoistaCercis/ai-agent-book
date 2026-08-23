"""
上下文压缩agent
"""

import json

from openai import OpenAI
from dataclasses import dataclass
import os
import logging
from models import AgentConfig, CompressionContent


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(name)s - %(message)s")
logger = logging.getLogger(__name__)


class CompressionAgent:
    def __init__(self, config: AgentConfig):
        self.client = OpenAI(
            api_key=config.api_key,
            base_url=config.base_url
        )
        self.config = config
        self.system_pompt = "你是一位能提供简洁摘要的乐于助人的助手。"

    def compress(self, compression_strategy: str, content: CompressionContent, auto: bool=False, prompt_token: int = 0, context_window: int =0):
        if auto and prompt_token > context_window * 0.8:
            logger.info("执行自适应压缩")
            # 自适应压缩（如果prompt_token大于上下文窗口的80%）
            res = self._execute_compression(compression_strategy, content)
        elif not auto:
            res = self._execute_compression(compression_strategy, content)
        elif auto and prompt_token <= context_window * 0.8:
            res = self._execute_compression('no_compression', content)

        return res

    def _execute_compression(self, compression_strategy: str, content: CompressionContent):
        if compression_strategy == 'no_compression':
            return self._no_compression(content)
        elif compression_strategy == 'non_context_aware_individual_summary':
            return self._non_context_aware_individual_summary(content)
        elif compression_strategy == 'non_context_aware_combined_summary':
            return self._non_context_aware_combined_summary(content)
        elif compression_strategy == 'context_aware_summary':
            return self._context_aware_summary(content)
        
    def _no_compression(self, content: CompressionContent):
        """不压缩"""
        return 0, content.tool_result['content'] if content.tool_result else ''

    def _non_context_aware_individual_summary(self, content: CompressionContent):
        """每个搜索结果单独压缩"""
        query = content.query
        tool_result = content.tool_result
        summary = ''
        print(type(tool_result))
        original_len = len(tool_result['content'])
        prompt = f"""
            请参考查询内容：{query}, 把下面的搜索到的网页内容压缩到2-3句话：
            Title:{tool_result['title']},
            URL:{tool_result['url']},
            content:{tool_result['content']}
            """

        messages = [{
            'role': 'system',
            'content': self.system_pompt
        }]
        messages.append({
            'role': 'user',
            'content': prompt
        })
        resp = self.client.chat.completions.create(
            messages=messages,
            model=self.config.model
        )

        summary = resp.choices[0].message.content
        compression_rate = round(len(summary) / original_len, 2)
        return compression_rate, summary

    def _non_context_aware_combined_summary(self):
        """搜索结果连接起来一起压缩"""
        pass

    def _context_aware_summary(self, content: CompressionContent):
        """将当前的查询意图和已积累的信息纳入压缩的决策过程"""
        query = content.query
        tool_result = content.tool_result
        current_context = content.current_context
        summary = ''
        print(type(tool_result))
        original_len = len(tool_result['content'])
        prompt = f"""
            请参考查询内容：{query}, 以及最近的上下文：{current_context}，把下面的搜索到的网页内容压缩到2-3句话：
            Title:{tool_result['title']},
            URL:{tool_result['url']},
            content:{tool_result['content']}
            """

        messages = [{
            'role': 'system',
            'content': self.system_pompt
        }]
        messages.append({
            'role': 'user',
            'content': prompt
        })
        resp = self.client.chat.completions.create(
            messages=messages,
            model=self.config.model
        )

        summary = resp.choices[0].message.content
        compression_rate = round(len(summary) / original_len, 2)
        return compression_rate, summary
