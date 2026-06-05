import PyPDF2

with open('kronos_recsys26.pdf', 'rb') as f:
    pdf = PyPDF2.PdfReader(f)
    with open('kronos_recsys26.txt', 'w', encoding='utf-8') as out:
        for page in pdf.pages:
            out.write(page.extract_text() + '\n')
