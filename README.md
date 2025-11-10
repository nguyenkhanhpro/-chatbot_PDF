# PDF Chatbot với hỗ trợ Tiếng Việt

Ứng dụng chatbot cho phép hỏi đáp về nội dung file PDF, hỗ trợ cả Tiếng Việt và Tiếng Anh.

## Tính năng

- Upload nhiều file PDF cùng lúc
- Tự động load tất cả file trong thư mục `data/`
- Hỗ trợ hỏi đáp bằng Tiếng Việt và Tiếng Anh
- Tự động dịch câu hỏi và câu trả lời
- Sử dụng mô hình AI: TinyLlama-1.1B-Chat

## Cài đặt
```bash
# Clone repository
git clone https://github.com/nguyenkhanhpro/-chatbot_PDF.git
cd -chatbot_PDF

# Cài đặt thư viện
pip install -r requirements.txt
```

## Sử dụng
```bash
python pdf.py
python ChatBot_Eng.py
python Chatbot_VE.py
```

Sau đó mở trình duyệt tại `http://localhost:7860`

## Cấu trúc thư mục
```
chatbot_PDF/
├── ChatBot_Eng.py        # File chính
├── Chatbot_VE.py         # File chính
├── requirements.txt      # Thư viện cần thiết
├── README.md             # Hướng dẫn
├── pdf.py                # File tạo ra pdf nếu chưa có
├── .gitignore            # File ignore
└── data/                 # Thư mục chứa PDF mặc định
    └── my_document.pdf
```

## Lưu ý

- Lần chạy đầu tiên sẽ mất thời gian để tải các mô hình AI
- File PDF cần có text (không phải scan ảnh)
- Hỗ trợ tiếng Việt có dấu
