import gradio as gr
import PyPDF2
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModel, AutoTokenizer, pipeline
from sentence_transformers import SentenceTransformer
import os
print(" Đang tải mô hình ngôn ngữ...")
MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype="auto")
text_generator = pipeline("text-generation", model=model, tokenizer=tokenizer, max_new_tokens=250)

print("Đang tải mô hình nhúng (embedding)...")
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def read_pdf(file):
    pdf_reader = PyPDF2.PdfReader(file)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text() + "\n"
    return text

def load_pdf(pdf_file=None):
    if pdf_file is not None:
        text = read_pdf(pdf_file)
    else:
        text = read_pdf("data/sample_document.pdf")
    chunks, embeddings = build_knowledge_base(text)
    return chunks, embeddings, "Tài liệu sẵn sàng!"

def split_text(text, chunk_size=500):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i+chunk_size])
        chunks.append(chunk)
    return chunks

def build_knowledge_base(text):
    chunks = split_text(text)
    embeddings = embedder.encode(chunks)
    return chunks, embeddings


def retrieve_context(query, chunks, embeddings, top_k=2):
    query_vec = embedder.encode([query])
    sims = cosine_similarity(query_vec, embeddings)[0]
    top_idx = np.argsort(sims)[-top_k:][::-1]
    return "\n\n".join([chunks[i] for i in top_idx])

def answer_question(query, chunks, embeddings):
    context = retrieve_context(query, chunks, embeddings)
    prompt = f"<|system|>Bạn là trợ lý AI hiểu nội dung tài liệu PDF.<|user|>Tài liệu có nội dung:\n{context}\n\nCâu hỏi: {query}\n<|assistant|>"
    output = text_generator(prompt)[0]["generated_text"]
    answer = output.split("<|assistant|>")[-1]
    return answer.strip()


def process_pdf(pdf_file):
    text = read_pdf(pdf_file)
    chunks, embeddings = build_knowledge_base(text)
    return chunks, embeddings, " Tải và xử lý tài liệu thành công! Giờ bạn có thể đặt câu hỏi."

def chat_with_pdf(query, chunks, embeddings):
    if not chunks:
        return " Chưa có tài liệu PDF nào được tải."
    return answer_question(query, chunks, embeddings)

with gr.Blocks() as demo:
    gr.Markdown("# PDF-Chat App\nChat với tài liệu PDF bằng mô hình LLM chạy trên máy của bạn!")

    pdf_file = gr.File(label="Chọn file PDF")
    load_btn = gr.Button("Xử lý tài liệu")
    status = gr.Textbox(label="Trạng thái", interactive=False)

    question = gr.Textbox(label="Câu hỏi", placeholder="Nhập câu hỏi về tài liệu...")
    ask_btn = gr.Button("Hỏi PDF")
    answer = gr.Textbox(label="Trả lời", lines=10)
    chunks_state = gr.State([])
    embeddings_state = gr.State([])

    load_btn.click(fn=process_pdf, inputs=pdf_file, outputs=[chunks_state, embeddings_state, status])
    ask_btn.click(fn=chat_with_pdf, inputs=[question, chunks_state, embeddings_state], outputs=answer)

demo.launch()
