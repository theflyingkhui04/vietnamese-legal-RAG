import streamlit as st
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from agent.graph import app_graph

st.set_page_config(page_title="Vietnam Legal RAG", layout="wide")

st.title("⚖️ Chatbot Pháp Luật Việt Nam Baseline")

if "messages" not in st.session_state:
    st.session_state.messages = []

if "thread_id" not in st.session_state:
    st.session_state.thread_id = "session_1"

if "clarification_pending" not in st.session_state:
    st.session_state.clarification_pending = False
    
if "last_query" not in st.session_state:
    st.session_state.last_query = ""

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if "docs" in msg and msg["docs"]:
            with st.expander("📄 Dữ liệu tham khảo & Rerank Scores"):
                for idx, d in enumerate(msg["docs"]):
                    st.markdown(f"**Chunk {idx+1} [Score: {d.get('rerank_score', 0):.4f} - Hybrid: {d.get('hybrid_score', 0):.4f}]**")
                    meta = d.get("metadata", {})
                    st.caption(f"{meta.get('article_code', 'Unknown')} - {meta.get('law_id', '')}")
                    st.write(d["content"])
                    st.divider()

user_input = st.chat_input("Nhập câu hỏi pháp lý của bạn ở đây...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)
        
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    
    if st.session_state.clarification_pending:
        refined_query = f"Ngữ cảnh ban đầu: {st.session_state.last_query}\nThông tin bổ sung mới: {user_input}"
        state_input = {"query": refined_query, "clarification_question": None}
        st.session_state.clarification_pending = False
    else:
        st.session_state.last_query = user_input
        state_input = {"query": user_input}

    with st.spinner("Hệ thống RAG đang xử lý..."):
        result = app_graph.invoke(state_input, config)
        
        clarify_q = result.get("clarification_question")
        if clarify_q:
            st.session_state.clarification_pending = True
            st.session_state.messages.append({"role": "assistant", "content": clarify_q})
            with st.chat_message("assistant"):
                st.write(clarify_q)
                st.info("💡 Human-in-the-loop: Hãy nhập thêm ngữ cảnh để tôi có thể hiểu rõ câu hỏi của bạn.")
        else:
            ans = result.get("answer", "")
            docs = result.get("documents", [])
            st.session_state.messages.append({"role": "assistant", "content": ans, "docs": docs})
            
            with st.chat_message("assistant"):
                st.write(ans)
                if docs:
                    with st.expander("📄 Dữ liệu tham khảo & Rerank Scores"):
                        for idx, d in enumerate(docs):
                            st.markdown(f"**Chunk {idx+1} [Rerank: {d.get('rerank_score', 0):.4f} - Hybrid DB: {d.get('hybrid_score', 0):.4f}]**")
                            meta = d.get("metadata", {})
                            st.caption(f"{meta.get('article_code', 'Unknown')} - {meta.get('law_id', '')}")
                            st.write(d["content"])
                            st.divider()
                
                st.markdown("---")
                st.markdown("### 📝 Human-in-the-loop Đánh giá cuối")
                col1, col2, col3 = st.columns(3)
                with col1:
                    if st.button("👍 Rất tốt / Chính xác", key=f"good_{len(st.session_state.messages)}"):
                        st.toast("Đã ghi nhận log: Rất tốt")
                with col2:
                    if st.button("😐 Có ích / Cần thêm chi tiết", key=f"ok_{len(st.session_state.messages)}"):
                        st.toast("Đã ghi nhận log: Tạm được")
                with col3:
                    if st.button("👎 Sai luật / Trả lời ảo", key=f"bad_{len(st.session_state.messages)}"):
                        st.toast("Đã ghi nhận log: Phản hồi kém")
