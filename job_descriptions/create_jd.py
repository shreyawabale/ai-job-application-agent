from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4

path = "job_descriptions/AI_Engineer_Job.pdf"

doc = SimpleDocTemplate(path, pagesize=A4)

styles = getSampleStyleSheet()

story = []

story.append(
    Paragraph(
        "Junior AI Engineer - Job Description",
        styles["Title"]
    )
)

story.append(Spacer(1, 15))

sections = [
    (
        "Job Overview",
        "We are looking for a Junior AI Engineer to develop AI-powered applications and machine learning solutions."
    ),

    (
        "Required Skills",
        "Python, Machine Learning, Deep Learning, SQL, Git, LangChain, RAG"
    ),

    (
        "Preferred Skills",
        "Docker, AWS, FastAPI, Generative AI"
    ),

    (
        "Responsibilities",
        "Develop AI applications.<br/>"
        "Build machine learning solutions.<br/>"
        "Work with Large Language Models and RAG systems.<br/>"
        "Develop REST APIs for AI applications."
    ),

    (
        "Experience",
        "Candidates with academic projects or internship experience in AI and software development are encouraged to apply."
    )
]

for heading, content in sections:

    story.append(
        Paragraph(heading, styles["Heading2"])
    )

    story.append(
        Paragraph(content, styles["BodyText"])
    )

    story.append(Spacer(1, 10))

doc.build(story)

print("Job Description PDF created successfully.")
print(path)