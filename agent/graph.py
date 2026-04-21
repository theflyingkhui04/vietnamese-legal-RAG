from typing import TypedDict, List, Dict, Optional, Any
import sys
import os

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from langchain_community.llms.ollama import Ollama
from langchain_core.prompts import PromptTemplate

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rag.retriever import HybridRetriever
from core.config import OLLAMA_BASE_URL, GENERATION_MODEL

llm = Ollama(base_url=OLLAMA_BASE_URL.replace("/api", ""), model=GENERATION_MODEL, temperature=0.0)

class GraphState(TypedDict):
    query: str
    clarification_question: Optional[str]
    documents: List[Dict[str, Any]]
    answer: str
    evaluation_feedback: Optional[str]

def check_ambiguity(state: GraphState):
    """
    LLM đánh giá xem câu hỏi có bị mập mờ hay thiếu ngữ cảnh pháp lý không.
    Trả về clarification_question nếu có.
    """
    query = state["query"]
    prompt = f"""Bạn là một chuyên gia pháp lý. Đọc câu hỏi sau đây của người dùng. 
Nếu câu hỏi quá ngắn, mơ hồ và không thể trả lời một cách chính xác (thiếu ngữ cảnh mốc thời gian, đối tượng), hãy phản hồi bằng "YES: [Câu hỏi làm rõ]".
Nếu câu hỏi tương đối rõ ràng, hãy phản hồi "NO".
Câu hỏi: {query}
Phản hồi:"""
    
    response = llm.invoke(prompt)
    if response.strip().upper().startswith("YES"):
        q = response.replace("YES:", "").strip()
        if not q:
            q = "Câu hỏi của bạn chưa đủ rõ ràng, vui lòng cung cấp thêm thông tin (ví dụ: mốc thời gian, đối tượng áp dụng)."
        return {"clarification_question": q}
    return {"clarification_question": None}

def retrieve(state: GraphState):
    """
    Tìm kiếm Hybrid và Reranking.
    """
    retriever = HybridRetriever()
    query = state["query"]
    docs = retriever.query(query)
    return {"documents": docs}

def generate(state: GraphState):
    """
    Sinh câu trả lời.
    """
    query = state["query"]
    docs = state["documents"]
    
    context = ""
    for idx, d in enumerate(docs):
        meta = d["metadata"]
        law_id = meta.get("law_id", "")
        article = meta.get("original_article", "")
        content = d["content"]
        source_str = f"{law_id} - {article}" if law_id else ""
        context += f"Tài liệu {idx+1} [{source_str}]:\n{content}\n\n"
        
    prompt = f"""Dựa vào các tài liệu tham khảo pháp lý sau đây, hãy trả lời câu hỏi của người dùng.
Nếu không có thông tin trong tài liệu, hãy nói rằng bạn không tìm thấy cơ sở pháp lý, đừng tự bịa.
Ngữ cảnh:
{context}

Câu hỏi: {query}
Trả lời:"""

    ans = llm.invoke(prompt)
    return {"answer": ans}

def routing(state: GraphState):
    """
    Quyết định chuyển tiếp.
    """
    if state.get("clarification_question"):
        return "human_clarify"
    return "retrieve"

# Define graph
workflow = StateGraph(GraphState)

workflow.add_node("check_ambiguity", check_ambiguity)
workflow.add_node("retrieve", retrieve)
workflow.add_node("generate", generate)

# Define transitions
workflow.add_edge(START, "check_ambiguity")
workflow.add_conditional_edges("check_ambiguity", routing, {
    "human_clarify": END, # Chỉnh sửa: trong app streamlit, nếu ở END và có clarification_question, app sẽ hỏi người dùng. Khi chạy tiếp, luồng sẽ ghép câu trả lời vào `query` và chạy từ check_ambiguity.
    "retrieve": "retrieve"
})
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", END)

memory = MemorySaver()
app_graph = workflow.compile(checkpointer=memory)
