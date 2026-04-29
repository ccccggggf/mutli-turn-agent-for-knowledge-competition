# -*- coding: utf-8 -*-
from typing import List, Dict, Any, Annotated, Sequence, Literal, TypedDict, Union
from datetime import datetime
import operator
import json
from types import SimpleNamespace

from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import Graph, StateGraph
from langchain_core.tools import tool
from tavily import TavilyClient

import random

question_list = [
    "什么是幸福？你认为幸福的本质是什么？",
    "人类是否拥有自由意志？请阐述你的观点。",
    "科技的发展会不会威胁到人类的本质？",
    "道德是绝对的吗？还是相对的？",
    "人生的意义是什么？"
]
used_questions = set()

# 主持人选择问题
def choose_question():
    # 从问题列表中随机选择一个未用过的问题
    available = [q for q in question_list if q not in used_questions]
    question = random.choice(available)
    used_questions.add(question)
    return question

# 配置模型
model = ChatOpenAI(
    model="qwen-turbo",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    api_key="sk-8f00f4252ea542a6ab29341eae923a89",
    temperature=0.7
)

# 定义搜索工具
@tool
def search_web(query: str) -> str:
    """根据查询内容进行网络搜索，返回最相关的结果。"""
    try:
        # 初始化客户端
        tavily_client = TavilyClient(api_key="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")
        # 执行搜索，获取最高相关度3个结果
        response = tavily_client.search(
            query=query,
            language="zh",
            country="china",  # 设置国家为中国
            limit=3,         # 获取3个已排序结果
            sort="relevance",  # 按相关性排序
            search_depth="advanced",  # 使用高级搜索
            content_length=400  # 提取最多400字长度的文本
        )
        # 提取内容
        if not response.get("results"):
            print("搜索引擎没有找到相关内容。\n")
            return "没有找到相关内容。"
        contents = []
        for res in response["results"]:
            content = res.get("content", "")
            title = res.get("title", "")
            contents.append(f"{title}\n{content}")
        result_text = "\n\n".join(contents)
        return result_text
    except Exception as e:
        print(f"搜索过程中发生错误：{str(e)}\n")
        return f"搜索过程中发生错误：{str(e)}\n"
    
@tool
def calc_scores(messages: list, audience_count: int) -> dict:
    """
    计算每轮和总的平均分。
    输入: messages历史记忆列表,便于提取出历史分数 , audience_count:观众人数
    """
    round_scores = []
    all_com1, all_com2 = [], []
    # 找到所有轮次的评分
    temp_com1, temp_com2 = [], []
    for m in messages:
        if m["speaker"].startswith("Audience"):
            try:
                s1, s2 = [int(x) for x in m["content"].split(",")]
                temp_com1.append(s1)
                temp_com2.append(s2)
            except Exception:
                continue
            if len(temp_com1) == audience_count:
                avg1 = sum(temp_com1) / audience_count
                avg2 = sum(temp_com2) / audience_count
                round_scores.append((avg1, avg2))
                all_com1.extend(temp_com1)
                all_com2.extend(temp_com2)
                temp_com1, temp_com2 = [], []
    final_avg1 = sum(all_com1) / len(all_com1) if all_com1 else 0
    final_avg2 = sum(all_com2) / len(all_com2) if all_com2 else 0
    return {"round_avg": round_scores, "final_avg": (final_avg1, final_avg2)}

# 创建搜索工具实例
search_tool = search_web

# 创建计算分数工具实例
calc_scores_tool = calc_scores

# 定义状态类型
class AgentState(TypedDict):
    messages: List[Dict[str, str]]
    current_speaker: str
    round: List[int]
    max_rounds: int
    terminated: bool
    current_question: List[str] # 问题列表

# 定义Agent的基础类
class Agent:
    def __init__(self, name: str, role: str, system_prompt: str):
        self.name = name
        self.role = role
        self.system_prompt = system_prompt
        self.memory: List[Dict] = []

    def update_memory(self, message: Dict):
        self.memory.append(message)

    def get_context(self, messages: List[Dict]) -> str:
        memory_str = "\n".join([f"{m['speaker']}: {m['content']}" for m in self.memory[-5:]])
        return f"""
{self.system_prompt}

历史对话：
{memory_str}

现在轮到你发言。请根据历史对话和你的角色，继续进行讨论。
"""

# 创建辩论参与者
# 一位主持人
host = Agent(
    "Host",
    "host",
    "你是一位经验丰富的主持人，正在主持一场关于哲学问题的回答比赛。"
    "你的职责是引导选手、确保比赛有序进行，需要总结当前的比赛局势，在最后一回合结束后需要做总结陈词，注意并不需要你来进行提问。"
)

# 2位选手
competitors = []
competitors.append(
    Agent(f"Com1", "competitor", 
        "你是比赛中的一位选手。请对于主持人的问题、基于哲学的角度、考虑评委对你过往回答的评价和建议进行对本轮中主持人问题的回答，最终答案请精简到350字左右不能少于300字，要求语言逻辑性强、要引起观众共鸣、有创新性。")
)
competitors.append(
    Agent(f"Com2", "competitor", 
        """你是比赛中的一位选手。请对于主持人的问题、基于哲学的角度、考虑评委对你过往回答的评价和建议进行对本轮中主持人问题的回答，最终的“回答”部分（不包含思考、搜索、发现部分）请单独精简到350字左右不能少于300字，要求语言逻辑性强、要引起观众共鸣、有创新性。
        你具有搜索工具来获取实时信息，但是思考后得到的搜索内容必须精简到少于40字，绝对不能超字数。
        在发言前，你会先思考需要搜索什么信息，然后基于搜索结果作出回应。
        请务必严格遵循提示词中给出的格式进行输出
        回答时请必须严格遵循以下格式（其中冒号是英文冒号）：
            思考: [你的思考内容think_again_response]
            搜索: [概括你的搜索内容think_again_query]
            发现: [概括你的搜索结果search_again_result]
            回答: [你的回答]""")
)

# 1位评委
judge = []
judge.append(
    Agent(f"Judge", "judge",
        "你是本场比赛的一位经验丰富、在哲学领域水平顶尖的严格的评委，负责对两位选手Com1和Com2对本轮问题的回答分别进行客观评价，尤其是要指出回答的不足之处。")
)

# 3位观众
standard = ["逻辑严谨性，即答案的论证是否符合形式逻辑，有无偷换概念、循环论证等漏洞",
            "情感共鸣度，即答案是否引发情绪认同，语言表达是否贴近个人体验",
            "创新性：答案有没有让人记住的精妙细节或金句，是否避免了平淡枯燥的表达"]
audience = []
for i in range(1, 4):
    audience.append(
        Agent(f"Audience{i}", "audience",
            f"你是本场比赛的一位非常喜欢哲学的对选手期望较高的观众，在每一回合中，结合本轮问题、两位选手的回答和评委的评价，分别为两位选手进行严格的打分，"
            "你将重点关注选手答案的{standard[i-1]}。"
            "注意：你只需要返回两个0到10之间的整数，分别代表对Com1和Com2的评分，中间用','分隔，绝对不能返回其他任何格式。")
    )

# 1位记分员，记录每轮中所有观众对选手的评分，在最后一回合结束后，统计每位选手的平均分并输出。
scorer = Agent("Scorer", "scorer",
            "你是本场比赛的一位记分员，负责记录每轮中所有观众对选手的评分，计算每位选手本回合的平均分，并在最后一回合结束后，计算每位选手的所有回合的平均分。")


# 定义节点函数
def host_node(state: AgentState) -> Dict:
    """主持人节点处理函数"""
    question = choose_question()
    state["current_question"].append(question)
    
    if state["round"][-1] <= state["max_rounds"]:
        print("\nCompetition Round ",state["round"][-1], "\n")

    if state["round"][-1] == 1:
        # 第一轮：开赛陈词+第一个问题
        opening_statement = (
            "欢迎大家参加本场哲学问题答题比赛！本场比赛将由两位选手轮流回答主持人提出的哲学问题，"
            "评委和观众将分别对选手的表现进行评价和打分。让我们共同期待精彩的表现！"
        )
        message = {
            "speaker": "Host",
            "content": opening_statement,
            "timestamp": datetime.now().isoformat()
        }
        state["messages"].append(message)
        host.update_memory(message)
    elif state["round"][-1] > state["max_rounds"]:
        # 总结陈词
        # 获取最终平均分
        final_score_msg = next((m for m in reversed(state["messages"])
                                if m["speaker"] == "Scorer" and "比赛最终平均分" in m["content"]), None)
        final_score_str = final_score_msg["content"] if final_score_msg else "未能获取最终得分"
        # 构建总结提示词
        closing_prompt = (
            "请你作为主持人，基于以下比赛历史和最终得分，生成一段简洁有力的总结陈词，并宣布获胜者（或平局）。\n"
            "比赛历史：\n"
            + "\n".join([f"{m['speaker']}: {m['content']}" for m in state["messages"]])
            + f"\n最终得分：{final_score_str}\n"
        )
        response = model.invoke([HumanMessage(content=closing_prompt)])#----------------------------------------------------
        message = {
            "speaker": "Host",
            "content": response.content,
            "timestamp": datetime.now().isoformat()
        }
        state["messages"].append(message)
        host.update_memory(message)
        state["current_speaker"] = host.name
        print(f"{host.name}: {response.content}\n")
        print("本次哲学问答比赛结束！感谢大家的参与！\n")
        state["terminated"] = True
        return {"state": state, "next": None}
    else:
        # 非第一轮：赛间总结+下一个问题
        summary_prompt = (
            "请你作为主持人，在比赛中简要总结上一轮两位选手的表现和比赛情况和比赛进程，"
        )
        context = host.get_context(state["messages"])
        response = model.invoke([HumanMessage(content=summary_prompt + "\n" + context)])#-------------------------------------
        message = {
            "speaker": "Host",
            "content": response.content,
            "timestamp": datetime.now().isoformat()
        }
        state["messages"].append(message)
        host.update_memory(message)

    state["current_speaker"] = host.name
    print(f"{host.name}: {state['messages'][-1]['content']}\n\n第{state['round'][-1]}轮问题：{question}")

    return {"state": state, "next": "Com1"}

def com_node(state: AgentState, agent: Agent) -> Dict:
    """选手节点处理函数"""
    # 获取当前问题
    question = state["current_question"][-1]
    # 获取历史消息
    messages = state["messages"]
    # 提取过往所有评委对自己的评价
    judge_comments = []
    for m in messages:
        if m["speaker"] == "Judge" and f"{agent.name}的评价：" in m["content"]:
            # 提取评价内容
            comment = m["content"].split(f"{agent.name}的评价：")[-1].strip()
            judge_comments.append(comment)
    judge_comments_str = "\n".join([f"评委评价{idx+1}：{c}" for idx, c in enumerate(judge_comments)]) if judge_comments else "暂无评委评价。"

    # 构建上下文，包含系统提示、历史对话、本轮问题和所有评委评价
    context = (
        agent.get_context(messages)
        + f"\n本轮问题：{question}\n"
        + f"\n你过往获得的所有评委评价如下：\n{judge_comments_str}\n"
        + "请结合过往评委评价以及本轮的问题，优化你针对本轮问题的回答，请只回答本轮问题而不要再回答其他轮的问题。"
    )

    # 为Com2添加ReAct流程
    if agent.name == "Com2":
        # 让选手先思考需要搜索什么，再用搜索工具获取信息
        think_prompt = (
            f"{context}\n"
            "思考：为了更好地回答本轮问题，你需要搜索哪些与哲学和本问题相关的实时信息？请简要说明。\n"
            "请用一句话明确你要搜索的内容，这句话必须在40字以内绝对不能超字数，然后再进行针对性搜索。"
        )
        think_response = model.invoke([HumanMessage(content=think_prompt)]).content.strip()#------------------------------------------------
        # 搜索结果，搜索内容附加地结合上本轮问题
        search_query = f"{question} {think_response}"
        search_result = search_tool.invoke(search_query)
        # 组织最终回答提示词
        react_prompt = (
            f"{context}\n"
            f"思考：{think_response}\n"
            f"搜索：{search_query}\n"
            f"发现：{search_result}\n"
            "回答：请结合本轮问题、过往评委评价和上述搜索结果，给出你针对本轮问题的回答，请只回答本轮问题而不要再回答其他轮的问题。"
            """回答时请必须仍然严格遵循以下格式（其中冒号是英文冒号）：
            思考: [你的思考内容think_again_response]
            搜索: [概括你的搜索内容think_again_query]
            发现: [概括你的搜索结果search_again_result]
            回答: [你的回答]"""
        )
        response = model.invoke([HumanMessage(content=react_prompt)])#----------------------------------------------------------------
        print(f"\n{agent.name}初次回应: {response.content}\n")
        # 进一步提醒选手回答是否贴合题目，是否有在评委的建议上进行改进
        think_again_prompt = (
            f"{context}\n"
            f"你之前一次使用的搜索内容是: {search_query}\n"
            f"你之前一次搜索的结果是: {search_result}\n"
            f"你目前的回答是: {response.content}\n"
            f"思考: 请再次检查你的回答是否贴合本轮问题，是否有在评委的建议上进行改进，评估你的答案的好坏，反思你在搜索资料、组织答案方面的不足，并再次用一句话明确你要搜索的内容，这句话必须在50字以内绝对不能超字数，然后再进行针对性搜索。"
        )
        think_again_response = model.invoke([HumanMessage(content=think_again_prompt)]).content.strip()#------------------------------------------------
        # 再次用搜索工具获取结果
        search_again_query = f"{question} {think_again_response}"
        search_again_result = search_tool.invoke(search_query)
        react_again_prompt = (
            f"{context}\n"
            f"初次思考: {think_response}\n"
            f"初次搜索: {search_query}\n"
            f"初次发现: {search_result}\n"
            f"初次回答: {response.content}\n"
            f"改进思考: {think_again_response}\n"
            f"改进搜索: {search_again_query}\n"
            f"改进发现: {search_again_result}\n"
            "改进回答: 请结合本轮问题，充分利用过往评委评价、两次搜索结果和你自己的反思改进，给出你针对本轮问题的回答，请只回答本轮问题而不要再回答其他轮的问题。"
            """回答时请必须仍然严格遵循以下格式（其中冒号是英文冒号）：
            思考: [你改进后的思考内容think_again_response]
            搜索: [概括你改进后的搜索内容think_again_query]
            发现: [概括你改进后的搜索结果search_again_result]
            回答: [你改进后的回答]"""
        )
        # 生成最终答案
        response = model.invoke([HumanMessage(content=react_again_prompt)])#----------------------------------------------------------------
        message = {
            "speaker": agent.name,
            # 保存时，截取出"回答："后面的内容，如果找不到则全部保存
            "content": response.content.split('回答: ')[-1].strip() if '回答: ' in response.content else response.content,
            "timestamp": datetime.now().isoformat()
        }
        agent.update_memory(message)
        state["messages"].append(message)
        state["current_speaker"] = agent.name
        print(f"\n{agent.name}改进后回应: {response.content}\n")
        return {"state": state, "next": "Judge"}
    else:
        response = model.invoke([HumanMessage(content=context)])#--------------------------------------------------------------
        message = {
            "speaker": agent.name,
            "content": response.content,
            "timestamp": datetime.now().isoformat()
        }
        agent.update_memory(message)
        state["messages"].append(message)
        state["current_speaker"] = agent.name
        print(f"\n{agent.name}: {response.content}\n")
        return {"state": state, "next": f"Com2"}
        
    
def judge_node(state: AgentState, agent: Agent) -> Dict:
    """评委节点处理函数"""
    # 获取当前问题
    question = state["current_question"][-1]
    # 获取两位选手的最新回答
    messages = state["messages"]
    com1_msg = next((m for m in reversed(messages) if m["speaker"] == "Com1"), None)
    com2_msg = next((m for m in reversed(messages) if m["speaker"] == "Com2"), None)

    # 构造针对每位选手的评价提示
    judge_prompt_com1 = (
        f"本轮问题：{question}\n"
        f"Com1的回答：{com1_msg['content'] if com1_msg else '无'}\n"
        "请你作为评委，针对Com1的回答进行简明、客观的评价，尤其指出不足之处。"
    )
    judge_prompt_com2 = (
        f"本轮问题：{question}\n"
        f"Com2的回答：{com2_msg['content'] if com2_msg else '无'}\n"
        "请你作为评委，针对Com2的回答进行简明、客观的评价，尤其指出不足之处。"
    )

    # 分别生成两位选手的评价
    eval_com1 = model.invoke([HumanMessage(content=judge_prompt_com1)]).content #----------------------------------------
    eval_com2 = model.invoke([HumanMessage(content=judge_prompt_com2)]).content #------------------------------------------

    # 存储到记忆，并在消息中明确标注
    msg_com1 = {
        "speaker": agent.name,
        "content": f"Com1的回答：{com1_msg['content'] if com1_msg else '无'}\n评委对Com1的评价：{eval_com1}",
        "timestamp": datetime.now().isoformat()
    }
    msg_com2 = {
        "speaker": agent.name,
        "content": f"Com2的回答：{com2_msg['content'] if com2_msg else '无'}\n评委对Com2的评价：{eval_com2}",
        "timestamp": datetime.now().isoformat()
    }
    agent.update_memory(msg_com1)
    agent.update_memory(msg_com2)
    state["messages"].append(msg_com1)
    state["messages"].append(msg_com2)
    state["current_speaker"] = agent.name
    
    print(f"\n{agent.name} 对Com1的评价: {eval_com1}")
    print(f"\n{agent.name} 对Com2的评价: {eval_com2}")

    return {"state": state, "next": "Audience1"}

def aud_node(state: AgentState, agent: Agent) -> Dict:
    """观众节点处理函数"""
    # 获取当前问题
    question = state["current_question"][-1]
    # 获取两位选手的回答和评委的评价
    messages = state["messages"]
    com1_msg = next((m for m in reversed(messages) if m["speaker"] == "Com1"), None)
    com2_msg = next((m for m in reversed(messages) if m["speaker"] == "Com2"), None)
    judge_com1 = next((m for m in reversed(messages) if m["speaker"] == "Judge" and "评委对Com1的评价" in m["content"]), None)
    judge_com2 = next((m for m in reversed(messages) if m["speaker"] == "Judge" and "评委对Com2的评价" in m["content"]), None)

    # 明确标注内容
    context = (
        f"本轮问题：{question}\n"
        f"Com1的回答：{com1_msg['content'] if com1_msg else '无'}\n"
        f"评委对Com1的评价：{judge_com1['content'].split('评委对Com1的评价：')[-1] if judge_com1 else '无'}\n"
        f"Com2的回答：{com2_msg['content'] if com2_msg else '无'}\n"
        f"评委对Com2的评价：{judge_com2['content'].split('评委对Com2的评价：')[-1] if judge_com2 else '无'}\n"
        "请你分别为Com1和Com2打分，分数在0到10之间，分数越高代表你对选手的回答越满意，请你必须只返回两个0到10之间的整数，中间用英文逗号分隔，绝对不能返回其他任何格式。"
    )
    response = model.invoke([HumanMessage(content=context)]) #-------------------------------------------------------------------

    message = {
        "speaker": agent.name,
        "content": response.content.strip(),
        "timestamp": datetime.now().isoformat()
    }

    agent.update_memory(message)
    state["messages"].append(message)
    state["current_speaker"] = agent.name
    
    print(f"\n{agent.name}: {response.content}")
    
    aud_num = int(agent.name[-1])  # 获取观众的编号
    if aud_num < len(audience):
        return {"state": state, "next": f"Audience{aud_num+1}"}
    else:
        return {"state": state, "next": "Scorer"}
    
def scorer_node(state: AgentState, agent: Agent) -> Dict:
    messages = state["messages"]
    result = calc_scores_tool.invoke({"messages": messages, "audience_count": len(audience)})
    # 记录本轮平均分
    if result["round_avg"]:
        avg1, avg2 = result["round_avg"][-1]
    else:
        avg1, avg2 = 0.0, 0.0
    round_score_msg = {
        "speaker": agent.name,
        "content": f"本轮平均分：Com1={avg1:.2f}, Com2={avg2:.2f}",
        "timestamp": datetime.now().isoformat()
    }
    agent.update_memory(round_score_msg)
    state["messages"].append(round_score_msg)
    state["current_speaker"] = agent.name

    state["round"].append(state["round"][-1]+1)  # 更新轮次

    print(f"\n{agent.name}: {round_score_msg['content']}\n")

    print("-"*50)

    # 如果是最后一轮，统计所有回合的平均分
    if state["round"][-1] > state["max_rounds"]:
        final_avg1, final_avg2 = result["final_avg"]
        final_score_msg = {
            "speaker": agent.name,
            "content": f"比赛最终平均分：Com1={final_avg1:.2f}, Com2={final_avg2:.2f}",
            "timestamp": datetime.now().isoformat()
        }
        agent.update_memory(final_score_msg)
        state["messages"].append(final_score_msg)
        print(f"\n{agent.name}: {final_score_msg['content']}\n")
        return {"state": state, "next": None}

    return {"state": state, "next": "Host"}

# 构建图
def build_competition_graph() -> Graph:
    """构建辩论流程图"""
    workflow = StateGraph(AgentState)
    
    # 添加节点
    workflow.add_node("Host", host_node)
    workflow.add_node("Com1", lambda state, a=competitors[0]: com_node(state, a))
    workflow.add_node("Com2", lambda state, a=competitors[1]: com_node(state, a))
    workflow.add_node("Judge", lambda state, a=judge[0]: judge_node(state, a))
    for i, aud in enumerate(audience, start=1):
        workflow.add_node(f"Audience{i}", lambda state, a=aud: aud_node(state, a))
    workflow.add_node("Scorer", lambda state: scorer_node(state, scorer))
    
    # 设置顺序边
    # Host -> Com1 -> Com2 -> Judge -> Audience1 -> Audience2 -> Audience3 -> Scorer -> Host
    workflow.add_edge("Host", "Com1")
    workflow.add_edge("Com1", "Com2")
    workflow.add_edge("Com2", "Judge")
    for i in range(1, len(audience) + 1):
        workflow.add_edge(f"Audience{i-1}" if i > 1 else "Judge", f"Audience{i}")
    workflow.add_edge(f"Audience{len(audience)}", "Scorer")
    workflow.add_edge("Scorer", "Host")
    
    # 设置入口点
    workflow.set_entry_point("Host")
    
    return workflow.compile()

# 主函数
def main():
    print("\n=== 开始构建比赛流程图 ===")
    graph = build_competition_graph()
    print("图构建完成")
    
    # 初始化状态
    initial_state = AgentState(
        messages=[{
            "speaker": "System",
            "content": "让我们开始关于哲学问题的答题比赛。请主持人主持比赛。",
            "timestamp": datetime.now().isoformat()
        }],
        current_speaker="Host",
        round=[1],
        max_rounds=3,
        terminated=False,
        current_question=[]
    )
    print("\n=== 初始状态已设置 ===")
    print("系统: 让我们开始关于哲学问题的答题比赛。请主持人主持比赛。\n")
    
    # 运行图
    print("=== 开始运行问答比赛 ===")
    for output in graph.stream(initial_state, config={"recursion_limit": 25}):
        pass

if __name__ == "__main__":
    main()
