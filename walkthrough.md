# Tổng quan Baseline Chatbot RAG Pháp lý

Tôi đã hoàn thành việc xây dựng toàn bộ mã nguồn của hệ thống như bản kế hoạch đã thống nhất. Các tệp được tổ chức theo chuẩn clean-code và phân tách module rõ ràng để bạn có thể scale và test một cách thuận tiện.

## 1. Cấu trúc và Kiến trúc triển khai

- **`core/config.py`**: Định nghĩa cấu hình liên kết với server Ollama của bạn (`192.168.80.54:11434`), loại model sử dụng và các trọng số cho Hybrid Search (Dense: 0.7, Sparse: 0.3).
- **`rag/indexing.py` & `rag/retriever.py`**: Backend thao tác với **Qdrant**. Hỗ trợ lập chỉ mục (index) và tìm kiếm `all_chunks.json`. Reranker được tuỳ biến gọi thông qua fallback Prompt sang API `/api/generate` từ `qllama/bge-reranker-large` trên Ollama.
- **`agent/graph.py`**: StateGraph cấu hình luồng **LangGraph**, tích hợp Human-in-The-Loop tự động kiểm tra câu hỏi dài hay ngắn ("Check_Ambiguity"). Nếu quá mập mờ, hệ thống sẽ trigger event hỏi lại người dùng.
- **`app.py`**: Giao diện chính bằng **Streamlit** (hỗ trợ lưu session). View được tuỳ biến cho phép thả cửa sổ (expander) để xem các Chunk kết quả cùng Rerank score, kết hợp với các nút Đánh Giá (thumbs up/down) phản ánh bước đánh giá cuối đoạn.
- **`evaluator/eval_metrics.py`**: Bộ metric local có sẵn hàm xử lý `ndcg@k`, `mrr@k`, `precision@k`.

---

## 2. Các bước khởi chạy dự án Local

> [!IMPORTANT]
> Trước khi chạy hệ thống, hãy đảm bảo rằng server Ollama của bạn đã khởi động mô hình:
> - `qwen2.5:32b-instruct` (Mặc định cho Text generation)
> - `bge-large:latest` (Mặc định cho Dense vector)
> - `qllama/bge-reranker-large:latest` (Mặc định cho Reranking)

### Bước 1: Khởi tạo thư viện và DB Qdrant
Lần đầu bạn cần cài module trong `requirements.txt` và khởi động container Qdrant lưu trữ Vector:
```bash
pip install -r requirements.txt
docker-compose up -d
```

### Bước 2: Index Data
Tiếp đó, thực thi script indexing để thiết lập 2 loại Vector (Dense + Sparse/BM25) vào CSDL:
```bash
python rag/indexing.py
```
> [!NOTE]
> Quá trình này sẽ sử dụng Ollama cho embedding và tải FastEmbed's BM25 model về folder .cache. Chú ý tốc độ phụ thuộc số lượng trong file `all_chunks.json`.

### Bước 3: Chạy Streamlit Interface
Cuối cùng, chạy tệp main để tương tác với Bot:
```bash
streamlit run app.py
```

---

## 3. Quá trình Verification (Kiểm thử)
Như thiết kế ban đầu, khi bạn thử đặt câu hỏi: *"Anh ơi, vụ hợp đồng thì sao?"*, hệ thống thay vì đi tìm ngay sẽ dừng lại và hiển thị prompt yêu cầu bạn cung cấp thêm thông tin bối cảnh. 
Khi bạn nhập thông tin đính chính, hệ thống sẽ kết hợp context cũ và mới, query Qdrant (top 20) -> Rerank qua module (lấy top 5) và trình bày ở cửa sổ thả ra, đồng thời yêu cầu LLM Generator sinh câu trả lời tự nhiên. Tại cuối mỗi chat, bạn cũng có thể log nút phản hồi để lưu metric theo yêu cầu Human-in-the-loop.
