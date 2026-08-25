from dataclasses import dataclass, field
from typing import Optional, Dict, List
from datetime import datetime

@dataclass
class AgentConfig:
    api_key: str
    base_url: str
    model: str
    context_window: int = 4096


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: Dict[str, any]
    result: Optional[any]
    compressed_result: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class CompressionContent:
    """传入压缩agent的content类"""
    query: str
    tool_result: Optional[any]
    current_context: str