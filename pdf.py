from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

file_path = "data/my_document.pdf"
c = canvas.Canvas(file_path, pagesize=A4)

text = c.beginText(50, 800)
text.setFont("Helvetica", 12)
lines = [
 """
Artificial Intelligence (AI) is a field of computer science focused on creating systems capable of learning and making decisions. 

The main branches of AI include Machine Learning, which enables computers to learn from data; Deep Learning, which uses neural networks with multiple layers; Natural Language Processing (NLP), which helps computers understand human language; and Computer Vision, which allows machines to interpret visual information.

AI applications are widespread in modern life. Autonomous vehicles use AI to navigate roads safely. Virtual assistants like Siri and Alexa help users with daily tasks. E-commerce platforms use AI for product recommendations based on user behavior. Healthcare systems employ AI for disease diagnosis and treatment planning.

The development of AI has accelerated rapidly in recent years, driven by advances in computing power, availability of large datasets, and improvements in algorithms. However, AI also raises important ethical questions about privacy, job displacement, and decision-making transparency.

Looking forward, AI is expected to continue transforming industries including finance, education, manufacturing, and entertainment. Researchers are working on making AI systems more interpretable, fair, and aligned with human values.
"""
]

for line in lines:
    text.textLine(line)

c.drawText(text)
c.showPage()
c.save()
