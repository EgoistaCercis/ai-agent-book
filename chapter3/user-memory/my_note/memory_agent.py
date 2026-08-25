"""
记忆Agent
"""

import json
import uuid
from openai import OpenAI
import os
import logging
from models import AgentConfig


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(name)s - %(message)s")
logger = logging.getLogger(__name__)


class MemoryAgent:
    def __init__(self, config: AgentConfig, conversation):
        self.client = OpenAI(
            api_key=config.api_key,
            base_url=config.base_url
        )
        self.config = config
        self.conversation = conversation
        self.messages = []
        # 锚定到脚本所在目录，避免相对路径随进程 CWD 变化而读错/写错文件
        self.memory_file_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            'memory.json'
        )

    def _init_system_prompt(self):
        base_prompt = """You are an intelligent assistant with persistent memory across conversations. 
You have access to various tools to manage user memories and search conversation history. If you want to add, update, or delete multiple memories, you should use multiple tool calls at once. After you have finished updating memories, you should output STOP without any other text.

The full history of the latest conversation is automatically loaded in the context below.

## Key Behaviors:
1. All user memories are automatically loaded and shown in the "USER MEMORIES" section below
2. Proactively update memories when learning new information about the user
3. Reference relevant memories when responding
4. Maintain consistency with previously stored information
5. Be personalized based on what you know about the user

"""
        if True:
            memory_instructions = """## Memory Management:
- All user memories are pre-loaded in the context below
- Use `add_memory` to store new important information about the user
- Use `update_memory` to modify existing memories
- Use `delete_memory` to remove outdated or incorrect memories

Keep memories as simple facts or preferences."""

        self.messages.append({
            'role': 'system',
            'content': base_prompt + memory_instructions + """

Current Memory Context will be provided with each message."""
        })

    def load_memory(self, memory_type):
        with open(self.memory_file_path, 'r', encoding='utf-8') as f:
            memories = json.load(f)
        if not memories:
            return ""
        if memory_type == 'note_memories':
            memory_dict =  memories['note_memories']
            
        memory_str = """=== USER MEMORIES ===\n""" 
        for k, v in memory_dict.items():
            memory_str += f"Memory ID: {k}\nContent: {v['content']}\nTags: {', '.join(v['tags'])}\n\n"
        
        return memory_str
    
    @staticmethod
    def format_dark_gray(content):
        return f"\033[90m{content}\033[0m"
    
    def _tools(self):
        return [
                {
                    "type": "function",
                    "function": {
                        "name": "add_memory",
                        "description": "Add a new memory about the user",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "content": {
                                    "type": "string",
                                    "description": "The memory content to store"
                                },
                                "tags": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": "Optional tags for categorizing the memory"
                                }
                            },
                            "required": ["content"]
                        }
                    }
                },
                {
                    "type": "function",
                    "function": {
                        "name": "update_memory",
                        "description": "Update an existing memory",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "memory_id": {
                                    "type": "string",
                                    "description": "ID of the memory to update"
                                },
                                "content": {
                                    "type": "string",
                                    "description": "New content for the memory"
                                },
                                "tags": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": "Optional new tags"
                                }
                            },
                            "required": ["memory_id", "content"]
                        }
                    }
                },
                {
                    "type": "function",
                    "function": {
                        "name": "delete_memory",
                        "description": "Delete a memory",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "memory_id": {
                                    "type": "string",
                                    "description": "ID of the memory to delete"
                                }
                            },
                            "required": ["memory_id"]
                        }
                    }
                }
            ]

    def _add_memory(self, content, tags=[]):
        memory_id = str(uuid.uuid4())
        with open(self.memory_file_path, 'r', encoding='utf-8') as f:
            memory = json.load(f)

        if not memory:
            memory = {
                'note_memories':{
                    memory_id:{
                        'content':content,
                        'tags':tags
                        }
                    }}
        else:
            memory['note_memories'][memory_id] = {
                'content': content,
                'tags': tags
            }
            
        with open(self.memory_file_path, 'w', encoding='utf-8') as f:
            json.dump(memory, f)
        logger.info(f"memory：{memory_id}添加成功")
        return f"memory：{memory_id}添加成功"

    def _update_memory(self, memory_id, content, tags=[]):
        with open(self.memory_file_path, 'r', encoding='utf-8') as f:
            memory = json.load(f)
        
        memory['note_memories'][memory_id]['content'] = content
        if tags:
            memory['note_memories'][memory_id]['tags'] = tags
        
        with open(self.memory_file_path, 'w', encoding='utf-8') as f:
            json.dump(memory, f)
        logger.info(f"memory：{memory_id}更新成功")
        return f"memory：{memory_id}更新成功"

    def _delete_memory(self, memory_id):
        with open(self.memory_file_path, 'r', encoding='utf-8') as f:
            memory = json.load(f)
            
        del memory['note_memories'][memory_id]
        
        with open(self.memory_file_path, 'w', encoding='utf-8') as f:
            json.dump(memory, f)
        logger.info(f"memory：{memory_id}删除成功")
        return f"memory：{memory_id}删除成功"

    def _execute_tool(self, name, args):
        if name == "add_memory":
            return self._add_memory(**args)
        elif name == "update_memory":
            self._update_memory(**args)
        elif name == "delete_memory":
            self._delete_memory(**args)
        return ''

    def _format_conversation(self):
        conversation_str = "\n".join([
                        f"{msg['role'].upper()}: {msg['content']}"
                        for msg in self.conversation
                    ])
        task = f"""Analyze this recent conversation and update my memory accordingly. 
        Extract any important facts, preferences, or information that should be remembered.
        
        Recent Conversation:
        {conversation_str}
        
        Please review this conversation and:
        1. Add any new important information as memories
        2. Update existing memories if there's new or changed information
        3. Delete any memories that are no longer accurate
        
        Focus on extracting factual information that would be useful for future conversations."""
        return task
    
    def run(self, max_iterations: int = 10):
        iteration = 0
        self.messages.append({
            'role': 'user',
            'content': self._format_conversation() + self.load_memory(memory_type='note_memories')
        })
        while iteration < max_iterations:
            iteration += 1
            resp = self.client.chat.completions.create(
                messages=self.messages,
                model=self.config.model,
                tools=self._tools(),
            )
            message = resp.choices[0].message
            # if iteration == 1:
                # logger.info(message)

            if not message.tool_calls and message.content:
                str_ = self.format_dark_gray(message.content)
                logger.info(f'\n🤖 Assistant: {str_}\n')
                break

            # if self.total_tokens > self.config.context_window:
            #     logger.info("超出模型输入上下文")
            #     break

            message_dict = {
                'role': 'assistant',
                'content': message.content
            }

            has_tool_call = False
            if hasattr(message, 'tool_calls') and message.tool_calls:
                has_tool_call = True
                message_dict['tool_calls'] = [
                    {
                        'id': tc.id,
                        'type': 'function',
                        'function': {
                            'name': tc.function.name,
                            'arguments': tc.function.arguments
                        }
                    }
                    for tc in message.tool_calls
                ]

            self.messages.append(message_dict)

            if has_tool_call:
                for tool_call in message.tool_calls:                    
                    tool_name = tool_call.function.name
                    tool_args = json.loads(tool_call.function.arguments)
                    str_ = f"name:{tool_name}, args:{tool_args}"
                    logger.info(f"模型调用工具：{self.format_dark_gray(str_)}")
                    
                    tool_res = self._execute_tool(tool_name, tool_args)

                    self.messages.append({
                        'role': 'tool',
                        'tool_call_id': tool_call.id,
                        'content': tool_res
                    })