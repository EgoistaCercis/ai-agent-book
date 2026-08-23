"""
本节Agent实验的最小实现：上下文压缩策略对比
"""

import json

from openai import OpenAI
from typing import List
import os
import logging
from models import AgentConfig, ToolCall, CompressionContent
from compression_agent import CompressionAgent

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(name)s - %(message)s")
logger = logging.getLogger(__name__)


class SearchAgent:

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
        self.compression_agent = CompressionAgent(config=AgentConfig(
            api_key=self.config.api_key,
            base_url=self.config.base_url,
            model=self.config.model
        ))
        # 是否自动压缩
        self.auto = True

    def _init_system_prompt(self):
        system_prompt = """
        你是一名研究助理，负责查找有关OpenAI联合创始人的信息。

        你的任务是：
        1. 分别搜索每位联合创始人，以查找他们当前的隶属关系。
        3. 编制一份包含每位联合创始人的最新状态的综合报告。

        重要说明：
        - 你每次只能搜索一位联合创始人；
        - 创始人包括：sam altman、elon musk、ilya sutskever;
        - 请全面且系统地进行搜索，逐一核实每位人员；
        - 关注当前的隶属关系，而非过去担任的职位；
        - 包含公司名称、职位以及任何近期变动信息；
        - 若某人已离职，请注明其去向；
        - 收集完所有信息后，提供最终答案并列出完整名单。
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

    def _web_search_tool(self, query: str):
        res = []
        mock_data = {
            "sam altman": [
                {
                    'title': 'Sam Altman - CEO of OpenAI',
                    'url': 'https://example.com/sam-altman',
                    'snippet': 'Sam Altman is the CEO of OpenAI...',
                    'content': 'Sam Altman is currently the CEO of OpenAI, a position he has held since the organizations early days, guiding it to become a global leader in artificial intelligence research and deployment. His leadership was tested during a dramatic corporate upheaval in November 2023, when the board abruptly ousted him, only to reinstate him days later following intense pressure and threats of mass resignation from the companys employees and investors. Before his pivotal role at OpenAI, Altman was the president of the prestigious startup accelerator Y Combinator, where he funded and mentored hundreds of successful companies, including Airbnb, Dropbox, and Stripe. He is widely recognized not just for his operational success, but for his visionary essays on the future of technology, economics, and the potential societal impacts of AGI. His return to OpenAI marked a significant restructuring of the company, including the addition of new board members and a renewed focus on safety protocols. Altman has consistently emphasized the importance of balancing rapid innovation with responsible AI development, a philosophy that has shaped OpenAIs approach to releasing powerful models like GPT-4 and DALL-E. Beyond his professional achievements, he is known for his philanthropic efforts, particularly in areas related to technology policy and global economic development. The November 2023 crisis at OpenAI became one of the most closely watched corporate dramas in Silicon Valley history, raising fundamental questions about the governance of AI companies and the tension between safety-focused research and commercial deployment. During his brief absence, the company faced the very real prospect of losing its most talented researchers, many of whom had publicly pledged to follow Altman to a new venture if he was not reinstated. Major investors, including Microsoft, which had committed billions of dollars to OpenAIs development, also expressed strong support for his return, underscoring his irreplaceable role in the companys strategic direction. Altman has long been a vocal advocate for the idea that artificial general intelligence could be the most transformative technology in human history, and he has called for increased government oversight and international cooperation to ensure that the benefits of AGI are broadly shared. His essays on economic models such as universal basic income and the future of work in an age of automation have sparked widespread debate among policymakers, economists, and technologists. Under his leadership, OpenAI has transitioned from a purely research-oriented nonprofit into a hybrid organization with a capped-profit subsidiary, a structure designed to attract the massive capital investment needed to train increasingly large and capable AI models while still maintaining a commitment to safety and public benefit. Altman continues to navigate the complex intersection of technology, business, and public policy, positioning himself as one of the most influential voices shaping the future of artificial intelligence.'
                }
            ],
            "elon musk": [
                {
                    'title': 'Elon Musk launches xAI',
                    'url': 'https://example.com/elon-musk-ai',
                    'snippet': 'Elon Musk founded xAI in 2023...',
                    'content': 'Elon Musk, a polarizing figure in the tech industry, officially entered the generative AI race in 2023 by founding xAI, a new venture explicitly aimed at understanding the true nature of the universe. This move marked a significant return to the AI sector for Musk, who was originally a co-founder of OpenAI in 2015 but stepped down from its board in 2018, citing potential conflicts of interest with Tesla\'s own development of autonomous driving and AI technologies. Since then, he has been vocal about the need for a "maximum truth-seeking AI" to counterbalance what he perceives as politically correct competitors. Beyond his AI ambitions, Musk continues to manage a sprawling empire that includes Tesla, the electric vehicle manufacturer; SpaceX, the aerospace company aiming for Mars colonization; and X (formerly Twitter), the social media platform he acquired in a controversial multi-billion dollar deal. His entry into the AI space with xAI has intensified competition in the industry, with the company quickly assembling a team of top researchers and engineers. Musk has stated that xAI will focus on developing AI systems that are transparent, interpretable, and aligned with human values, though critics have raised concerns about the potential risks of such ambitious projects. The launch of xAI represents a significant shift in Musks strategic focus, as he seeks to leverage his expertise in engineering and innovation to tackle some of the most pressing challenges in artificial intelligence. Musks relationship with OpenAI has been fraught with tension since his departure from the board. He has publicly criticized the organization for straying from its original mission as an open-source, nonprofit research lab, accusing it of becoming a subsidiary of Microsoft and prioritizing profit over safety. These criticisms formed part of the motivation behind xAI, which Musk has described as an attempt to create an alternative to what he sees as a closed and increasingly centralized AI ecosystem. The company recruited aggressively from leading AI labs and top universities, drawing talent with the promise of working on a project with a clear philosophical mission rather than a purely commercial one. At the same time, Musks ownership of X (formerly Twitter) provided xAI with a unique advantage: access to one of the largest real-time datasets of human conversation and opinion in the world, which could be used to train conversational AI models. The intersection of Musks various ventures has raised questions about potential synergies and conflicts of interest, particularly given Teslas heavy reliance on AI for its autonomous driving technology and SpaceXs use of advanced computational systems for mission planning. Industry observers have noted that Musks entry into the generative AI space adds another layer of complexity to an already intensely competitive landscape dominated by OpenAI, Google DeepMind, Anthropic, and Meta. Whether xAI can carve out a distinctive position remains an open question, but its launch has undeniably added momentum to the broader race to build increasingly capable and safe artificial intelligence systems.'
                }
            ],
            "ilya sutskever": [
                {
                    'title': 'Ilya Sutskever launches Safe Superintelligence',
                    'url': 'https://example.com/ilya-sutskever',
                    'snippet': 'Ilya Sutskever left OpenAI to start SSI...',
                    'content': 'Ilya Sutskever, widely regarded as one of the godfathers of the modern deep learning revolution, made headlines in May 2024 by announcing his departure from OpenAI after nearly a decade of groundbreaking work as its Chief Scientist. His exit followed a period of internal turmoil regarding the pace of AI development versus safety protocols. Rather than retiring, Sutskever immediately co-founded Safe Superintelligence Inc. (SSI) alongside seasoned entrepreneurs Daniel Gross and Daniel Levy. The new company has a singular, ambitious mission: to build safe Artificial General Intelligence (AGI) without the distractions of product cycles or management overhead. Sutskever has long argued that ensuring the safety of superintelligent systems is the most critical technical challenge of our time, a philosophy that now serves as the bedrock for his new independent venture. His departure from OpenAI was seen as a significant loss for the company, given his instrumental role in developing many of its core technologies, including the GPT series of language models. Sutskevers decision to focus exclusively on safety research reflects a growing concern within the AI community about the potential risks associated with advanced AI systems. The founding of SSI has attracted considerable attention from investors and researchers alike, who are eager to see how this new approach to AI development will unfold. With its lean structure and focused mission, SSI aims to make meaningful progress toward creating AI systems that are not only powerful but also trustworthy and beneficial to humanity. Sutskevers career in AI spans more than two decades, beginning with his foundational work on deep neural networks during his time as a graduate student at the University of Toronto under the supervision of Geoffrey Hinton, one of the pioneers of deep learning. His contributions to the field include co-authoring some of the most influential papers in modern machine learning, and his insights into scaling laws, the observation that larger models trained on more data consistently produce better results, helped shape OpenAIs strategy of building ever-larger language models. The decision to leave OpenAI was widely interpreted as a signal that even those closest to the development of cutting-edge AI systems were becoming increasingly concerned about the pace at which capabilities were advancing relative to the development of safety measures. SSI announced that it would operate with a deliberately small team and a singular focus, eschewing the product launches, public demonstrations, and media cycles that characterize many AI companies. This approach drew comparisons to early research labs that prioritized deep technical work over commercial considerations. The company quickly secured significant funding, reflecting the high regard in which Sutskever and his co-founders are held within the AI research community. Industry analysts have noted that SSIs formation represents a broader trend of top AI researchers leaving major organizations to pursue safety-focused work independently, a development that could reshape the landscape of AI research in the coming years. The question of how to ensure that superintelligent AI systems remain aligned with human values and intentions is one that has occupied philosophers, computer scientists, and policymakers for years, and Sutskevers decision to dedicate his career to solving this problem has been widely praised as both courageous and necessary.'
                }
            ]
        }
        query_lower = query.lower()
        for k, v in mock_data.items():
            if k in query_lower:
                res.append(v[0])

        return res[0]

    @staticmethod
    def estimate_tokens(text: str) -> int:
        """快速估算文本 token 数，误差约 ±10-20%"""
        if not isinstance(text, str):
            text = str(text)
        cjk_count = sum(1 for ch in text if '\u4e00' <= ch <= '\u9fff')
        other_count = len(text) - cjk_count
        return cjk_count + other_count // 4
    
    def _budget_check(self, content):
        """检查工具调用结果是否超出模型上下文"""
        content_tokens = 0
        if isinstance(content, dict):
            content_tokens += self.estimate_tokens(str(content))
        elif isinstance(content, str):
            content_tokens += self.estimate_tokens(content)

        if self.total_tokens > self.config.context_window:
            logger.error(f"模型输入token数超出模型上下文")
            return None        
        elif self.total_tokens + content_tokens > self.config.context_window:
            # 没有考虑content为dict的情况
            return content[:self.config.context_window-self.total_tokens-content_tokens]
        return content

    @staticmethod
    def format_dark_gray(content):
        return f"\033[90m{content}\033[0m"
    
    def run(self, max_iterations: int = 10):
        iteration = 0
        query = '请调查并查找所有 OpenAI 创始人的所属机构。'
        self.messages.append({
            'role': 'user',
            'content': query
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
            if hasattr(resp, 'usage') and resp.usage:
                completion_tokens = resp.usage.completion_tokens
                prompt_tokens = resp.usage.prompt_tokens
                total_tokens = resp.usage.total_tokens

                # prompt_tokens是指在本次请求中，模型处理的输入文本所消耗的tokens数量。
                self.total_tokens = prompt_tokens
                logger.info(f"iteration:{iteration}花费：思考tokens：{completion_tokens}, 模型输入tokens:{prompt_tokens},总tokens:{total_tokens}")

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

            # 
            # message_dict_check = self._budget_check(message_dict)
            # if message_dict_check:
            #     self.messages.append(message_dict_check)

            self.messages.append(message_dict)

            if has_tool_call:
                for tool_call in message.tool_calls:
                    tool_name = tool_call.function.name
                    tool_args = json.loads(tool_call.function.arguments)

                    if tool_name == 'search_web':
                        tool_res = self._web_search_tool(tool_args['query'])
                        str_ = f"name:{tool_name}, args:{tool_args}"
                        logger.info(f"模型调用工具：{self.format_dark_gray(str_)}, 返回结果token数估计：{self.estimate_tokens(tool_res)}")

                        # tool_res = json.dumps(tool_res)

                        current_context = self._get_current_context()
                        compression_content = CompressionContent(
                            query=query,
                            tool_result=tool_res,
                            current_context=current_context
                        )

                        if self.auto:
                            compression_rate, summary = self.compression_agent.compress(compression_strategy='context_aware_summary',
                                                        content=compression_content,
                                                        auto=True,
                                                        prompt_token=self.total_tokens,
                                                        context_window=self.config.context_window
                                                        )
                        else:
                            # 记录工具调用记录
                            compression_rate, summary = self.compression_agent.compress(compression_strategy='context_aware_summary',
                                                            content=compression_content
                                                            )

                        logger.info(f'压缩比例：{self.format_dark_gray(compression_rate)}')

                        self.history_toolcall.append(ToolCall(
                            id = tool_call.id,
                            name=tool_name,
                            arguments=tool_args,
                            result=tool_res,
                            compressed_result=summary
                        ))
                        self.messages.append({
                            'role': 'tool',
                            'tool_call_id': tool_call.id,
                            'content': summary
                        })

    def _get_current_context(self):
        if not self.history_toolcall:
            return ''

                # Get last few tool calls for context
        recent_calls = self.history_toolcall[-3:]
        context_parts = []
        
        for call in recent_calls:
            context_parts.append(f"Previous search: {call.arguments.get('query', 'N/A')}")
        
        return " | ".join(context_parts)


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
    agent = SearchAgent(config=config)
    agent.run()
    # print(os.getenv('OLLAMA_BASE_URL'))