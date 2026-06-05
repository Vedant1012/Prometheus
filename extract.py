import sys
try:
    import fitz # PyMuPDF
    doc = fitz.open("KDD paper.pdf")
    text = ""
    for page in doc:
        text += page.get_text() + "\n"
    with open("kdd_paper.txt", "w", encoding="utf-8") as f:
        f.write(text)
    print("Extracted with PyMuPDF")
except ImportError:
    try:
        from PyPDF2 import PdfReader
        reader = PdfReader("KDD paper.pdf")
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        with open("kdd_paper.txt", "w", encoding="utf-8") as f:
            f.write(text)
        print("Extracted with PyPDF2")
    except Exception as e:
        print("Failed to extract:", e)
