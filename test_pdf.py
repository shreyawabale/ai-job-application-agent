from pypdf import PdfReader

pdf_path = "resumes/Shreya_Resume.pdf"

reader = PdfReader(pdf_path)

text = ""

for page in reader.pages:
    text += page.extract_text() or ""

print("\n========== EXTRACTED RESUME ==========\n")
print(text)