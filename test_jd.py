from pypdf import PdfReader

pdf_path = "job_descriptions/AI_Engineer_Job.pdf"

reader = PdfReader(pdf_path)

text = ""

for page in reader.pages:
    text += page.extract_text() or ""

print("\n========== EXTRACTED JOB DESCRIPTION ==========\n")
print(text)