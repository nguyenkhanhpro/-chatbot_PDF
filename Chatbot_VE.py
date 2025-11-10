import gradio as gr
import PyPDF2
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline, MarianMTModel, MarianTokenizer
from sentence_transformers import SentenceTransformer
import re
import os
import glob

print("Đang tải mô hình ngôn ngữ...")
MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype="auto")
text_generator = pipeline(
    "text-generation", 
    model=model, 
    tokenizer=tokenizer, 
    max_new_tokens=300,
    temperature=0.7,
    do_sample=True,
    top_p=0.9
)

print("Đang tải mô hình embedding...")
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

print("Đang tải mô hình dịch...")

vi_en_model_name = 'Helsinki-NLP/opus-mt-vi-en'
vi_en_tokenizer = MarianTokenizer.from_pretrained(vi_en_model_name)
vi_en_model = MarianMTModel.from_pretrained(vi_en_model_name)

en_vi_model_name = 'Helsinki-NLP/opus-mt-en-vi'
en_vi_tokenizer = MarianTokenizer.from_pretrained(en_vi_model_name)
en_vi_model = MarianMTModel.from_pretrained(en_vi_model_name)

print("Tất cả mô hình đã tải xong!")

def translate_vi_to_en(text):
    """Dịch từ tiếng Việt sang tiếng Anh"""
    try:
        inputs = vi_en_tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512)
        translated = vi_en_model.generate(**inputs, max_length=512)
        result = vi_en_tokenizer.decode(translated[0], skip_special_tokens=True)
        return result
    except Exception as e:
        print(f"Lỗi dịch Việt->Anh: {e}")
        return text

def translate_en_to_vi(text):
    """Dịch từ tiếng Anh sang tiếng Việt"""
    try:
        inputs = en_vi_tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512)
        translated = en_vi_model.generate(**inputs, max_length=512)
        result = en_vi_tokenizer.decode(translated[0], skip_special_tokens=True)
        return result
    except Exception as e:
        print(f"Lỗi dịch Anh->Việt: {e}")
        return text

def detect_language(text):
    """Phát hiện ngôn ngữ cải tiến"""
    text_lower = text.lower()
    
    vietnamese_words = [
        'là', 'gì', 'của', 'các', 'có', 'được', 'trong', 'và', 'để', 
        'cho', 'với', 'từ', 'này', 'đó', 'những', 'nào', 'như', 'về',
        'ai', 'trí', 'tuệ', 'nhân', 'tạo', 'học', 'máy', 'sâu', 'dữ', 'liệu',
        'ứng', 'dụng', 'thuật', 'toán', 'mạng', 'nơ', 'ron', 'thế', 'nào',
        'khi', 'bao', 'nhiêu', 'đâu', 'sao', 'tại', 'vì', 'khi', 'bằng',
        'theo', 'giữa', 'sau', 'trước', 'đang', 'sẽ', 'đã'
    ]
    
    vietnamese_chars = 'áàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹỵđ'
    
    words = text_lower.split()
    vi_word_count = sum(1 for word in words if word in vietnamese_words)
    vi_char_count = sum(1 for char in text_lower if char in vietnamese_chars)
    
    if vi_word_count >= 1:
        return 'vi'
    if vi_char_count >= 2:
        return 'vi'
    if vi_char_count >= 1 and len(words) <= 5:
        return 'vi'
    
    return 'en'

def clean_text(text):
    """Làm sạch text từ PDF"""
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def read_pdf(file_path):
    """Đọc PDF từ file path hoặc file object"""
    try:
        # Nếu là file object từ Gradio
        if hasattr(file_path, 'name'):
            file_path = file_path.name
        
        with open(file_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            text = ""
            for page in pdf_reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += clean_text(page_text) + "\n"
            return text
    except Exception as e:
        print(f"Lỗi đọc PDF {file_path}: {str(e)}")
        return ""

def read_all_pdfs_from_folder(folder_path="data"):
    """Đọc tất cả file PDF trong thư mục data/"""
    all_text = ""
    pdf_files = []
    
    if os.path.exists(folder_path):
        pdf_files = glob.glob(os.path.join(folder_path, "*.pdf"))
    
    if not pdf_files:
        return "", []
    
    file_names = []
    for pdf_file in pdf_files:
        text = read_pdf(pdf_file)
        if text:
            all_text += text + "\n\n"
            file_names.append(os.path.basename(pdf_file))
    
    return all_text, file_names

def split_text(text, chunk_size=400):
    """Chia text thành chunks"""
    sentences = re.split(r'[.!?]\s+', text)
    chunks = []
    current_chunk = ""
    
    for sentence in sentences:
        if len(current_chunk.split()) + len(sentence.split()) <= chunk_size:
            current_chunk += sentence + ". "
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = sentence + ". "
    
    if current_chunk:
        chunks.append(current_chunk.strip())
    
    return chunks

def build_knowledge_base(text):
    chunks = split_text(text)
    embeddings = embedder.encode(chunks)
    return chunks, embeddings

def retrieve_context(query, chunks, embeddings, top_k=3):
    """Lấy context liên quan nhất"""
    query_vec = embedder.encode([query])
    sims = cosine_similarity(query_vec, embeddings)[0]
    top_idx = np.argsort(sims)[-top_k:][::-1]
    
    contexts = []
    for idx in top_idx:
        if sims[idx] > 0.1:
            contexts.append(chunks[idx])
    
    return "\n\n".join(contexts) if contexts else chunks[0]

def answer_question(query, chunks, embeddings):
    """Tạo câu trả lời với dịch tự động"""
    
    query_lang = detect_language(query)
    
    if query_lang == 'vi':
        query_en = translate_vi_to_en(query)
    else:
        query_en = query
    
    context = retrieve_context(query_en, chunks, embeddings)
    
    prompt = f"""<|system|>
You are a helpful assistant that answers questions based on the provided document context. 
Answer concisely and accurately based ONLY on the information given.
<|user|>
Document context:
{context[:1500]}

Question: {query_en}

Please provide a clear and concise answer based on the document above.
<|assistant|>"""

    try:
        output = text_generator(
            prompt,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id
        )[0]["generated_text"]
        
        answer = output.split("<|assistant|>")[-1].strip()
        answer = re.sub(r'<\|.*?\|>', '', answer)
        answer = answer.split('\n')[0]
        
        if not answer or len(answer) < 10:
            answer = "I couldn't find relevant information in the document."
        
        if query_lang == 'vi':
            answer_vi = translate_en_to_vi(answer)
            return answer_vi
        
        return answer
        
    except Exception as e:
        return f"Lỗi khi tạo câu trả lời: {str(e)}"

def process_pdf(pdf_files, use_all_files):
    """Xử lý PDF - nhiều file hoặc tất cả file trong thư mục data/"""
    try:
        all_text = ""
        processed_files = []
        
        # Nếu chọn "Sử dụng tất cả file trong data/"
        if use_all_files:
            all_text, processed_files = read_all_pdfs_from_folder("data")
            if not all_text:
                return [], [], "Không tìm thấy file PDF nào trong thư mục data/"
            status_msg = f"Đã tải {len(processed_files)} file từ thư mục data/: {', '.join(processed_files)}"
        
        # Nếu có upload file
        elif pdf_files is not None and len(pdf_files) > 0:
            for pdf_file in pdf_files:
                text = read_pdf(pdf_file)
                if text:
                    all_text += text + "\n\n"
                    processed_files.append(os.path.basename(pdf_file.name))
            
            if not all_text:
                return [], [], "Không đọc được nội dung từ các file PDF"
            
            status_msg = f"Đã tải {len(processed_files)} file: {', '.join(processed_files)}"
        
        # Nếu không có gì, dùng text mẫu
        else:
            all_text = """
Artificial Intelligence (AI) is a field of computer science focused on creating systems capable of learning and making decisions. 

The main branches of AI include Machine Learning, which enables computers to learn from data; Deep Learning, which uses neural networks with multiple layers; Natural Language Processing (NLP), which helps computers understand human language; and Computer Vision, which allows machines to interpret visual information.

AI applications are widespread in modern life. Autonomous vehicles use AI to navigate roads safely. Virtual assistants like Siri and Alexa help users with daily tasks. E-commerce platforms use AI for product recommendations based on user behavior.
"""
            status_msg = "Đã tải văn bản mẫu về AI"
        
        if not all_text or len(all_text) < 50:
            return [], [], "Nội dung file quá ngắn hoặc không hợp lệ"
        
        chunks, embeddings = build_knowledge_base(all_text)
        return chunks, embeddings, f"{status_msg} - Đã xử lý {len(chunks)} đoạn văn bản!"
        
    except Exception as e:
        return [], [], f"Lỗi: {str(e)}"

def chat_with_pdf(query, chunks, embeddings):
    if not chunks:
        return "Vui lòng tải và xử lý file PDF trước"
    
    if not query or len(query.strip()) < 2:
        return "Vui lòng nhập câu hỏi hợp lệ"
    
    return answer_question(query, chunks, embeddings)

# Gradio Interface
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # PDF Chat Assistant (Hỗ trợ Tiếng Việt)
    Upload nhiều file PDF hoặc sử dụng tất cả file trong thư mục data/
    
    Hỗ trợ câu hỏi bằng Tiếng Việt và Tiếng Anh
    """)
    
    with gr.Row():
        with gr.Column():
            pdf_files = gr.File(
                label="Chọn nhiều file PDF (tùy chọn)", 
                file_types=[".pdf"],
                file_count="multiple"
            )
            use_all_files = gr.Checkbox(
                label="Sử dụng tất cả file PDF trong thư mục data/",
                value=False
            )
            load_btn = gr.Button("Xử lý tài liệu", variant="primary")
            status = gr.Textbox(label="Trạng thái", interactive=False, lines=3)
        
        with gr.Column():
            question = gr.Textbox(
                label="Câu hỏi (Tiếng Việt/English)", 
                placeholder="VD: AI là gì? hoặc What is AI?",
                lines=2
            )
            ask_btn = gr.Button("Hỏi", variant="primary")
            answer = gr.Textbox(label="Trả lời", lines=8)
    
    gr.Markdown("""
    ### Hướng dẫn sử dụng:
    1. Chọn một trong hai cách:
       - Upload nhiều file PDF (chọn nhiều file cùng lúc)
       - Hoặc tick vào checkbox để dùng tất cả file trong thư mục data/
    2. Bấm "Xử lý tài liệu"
    3. Đặt câu hỏi bằng Tiếng Việt hoặc Tiếng Anh
    
    ### Câu hỏi mẫu:
    - Tiếng Việt: "AI là gì?", "Các nhánh chính của AI là gì?", "Ứng dụng của AI?"
    - English: "What is AI?", "What are the main branches?", "Give me AI applications"
    """)
    
    chunks_state = gr.State([])
    embeddings_state = gr.State([])
    
    load_btn.click(
        fn=process_pdf, 
        inputs=[pdf_files, use_all_files], 
        outputs=[chunks_state, embeddings_state, status]
    )
    
    ask_btn.click(
        fn=chat_with_pdf, 
        inputs=[question, chunks_state, embeddings_state], 
        outputs=answer
    )

if __name__ == "__main__":
    demo.launch(share=False)