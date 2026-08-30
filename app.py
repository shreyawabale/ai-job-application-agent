# ==========================================
# AI JOB APPLICATION AGENT
# RAG + GEMINI
# ==========================================

from langchain_google_genai import ChatGoogleGenerativeAI
from config import GOOGLE_API_KEY

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# ==========================================
# 1. FILE PATHS
# ==========================================

resume_path = "resumes/Shreya_Resume.pdf"
jd_path = "job_descriptions/AI_Engineer_Job.pdf"


print("\n========================================")
print("       AI JOB APPLICATION AGENT")
print("========================================")


# ==========================================
# 2. LOAD RESUME
# ==========================================

print("\nLoading resume...")

resume_loader = PyPDFLoader(resume_path)
resume_documents = resume_loader.load()

print("Resume loaded successfully.")
print("Resume pages:", len(resume_documents))


# ==========================================
# 3. LOAD JOB DESCRIPTION
# ==========================================

print("\nLoading job description...")

jd_loader = PyPDFLoader(jd_path)
jd_documents = jd_loader.load()

print("Job description loaded successfully.")
print("JD pages:", len(jd_documents))


# ==========================================
# 4. SPLIT RESUME INTO CHUNKS
# ==========================================

print("\nCreating resume chunks...")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

resume_chunks = text_splitter.split_documents(
    resume_documents
)

print("Resume chunks:", len(resume_chunks))


# ==========================================
# 5. CREATE EMBEDDINGS
# ==========================================

print("\nCreating embeddings...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embeddings ready.")


# ==========================================
# 6. CREATE CHROMADB
# ==========================================

print("\nCreating ChromaDB...")

vectorstore = Chroma.from_documents(
    documents=resume_chunks,
    embedding=embeddings,
    persist_directory="chroma_job_db"
)

print("ChromaDB ready.")


# ==========================================
# 7. EXTRACT JOB DESCRIPTION
# ==========================================

jd_text = "\n".join(
    document.page_content
    for document in jd_documents
)


# ==========================================
# 8. RAG RETRIEVAL
# ==========================================

print("\n========================================")
print("       PERFORMING RAG RETRIEVAL")
print("========================================")

query = f"""
Analyze the resume information relevant to this job description.

Job Description:

{jd_text}

Find the candidate's skills, projects, education,
experience and technical knowledge that are relevant
to this job.
"""

results = vectorstore.max_marginal_relevance_search(
    query,
    k=3,
    fetch_k=6
)

# ==========================================
# 9. BUILD RETRIEVED CONTEXT
# ==========================================

retrieved_context = ""

for result in results:
    retrieved_context += result.page_content + "\n\n"


print("\nRelevant resume information retrieved.")


# ==========================================
# 10. INITIALIZE GEMINI
# ==========================================

print("\nConnecting to Gemini...")

llm = ChatGoogleGenerativeAI(
    model="gemini-3.6-flash",
    google_api_key=GOOGLE_API_KEY,
    temperature=0
)

print("Gemini connected.")


# ==========================================
# 11. CREATE AI PROMPT
# ==========================================

prompt = f"""
You are an AI Job Application Agent.

Your task is to analyze a candidate's resume
against a job description.

Use the retrieved resume context as the primary
source of candidate information.

Do NOT invent skills or experience that are not
supported by the resume context.

========================================
RETRIEVED RESUME CONTEXT
========================================

{retrieved_context}

========================================
JOB DESCRIPTION
========================================

{jd_text}

========================================
ANALYSIS REQUIRED
========================================

Provide the following:

1. Overall Match Score
Give a percentage from 0 to 100.

2. Matching Skills
List skills from the resume that match the job.

3. Missing Skills
List required or preferred skills that are
missing or not explicitly demonstrated.

4. Resume Strengths
Explain the strongest parts of the candidate's
resume for this job.

5. Resume Weaknesses
Explain what could reduce the candidate's chances.

6. Recommended Skills
Suggest the most important skills the candidate
should learn next.

7. Recommended Projects
Suggest practical projects that would improve
the candidate's profile.

8. Interview Preparation Topics
List topics the candidate should prepare.

9. Final Recommendation
Clearly state whether the candidate should apply
and what they should improve first.

Keep the answer structured and easy to understand.
"""


# ==========================================
# 12. SEND DATA TO GEMINI
# ==========================================

print("\n========================================")
print("          ANALYZING RESUME")
print("========================================")

response = llm.invoke(prompt)


# ==========================================
# 13. DISPLAY RESULT
# ==========================================

print("\n========================================")
print("          AI ANALYSIS RESULT")
print("========================================\n")


if isinstance(response.content, list):

    for item in response.content:

        if isinstance(item, dict) and "text" in item:
            print(item["text"])

        else:
            print(item)

else:

    print(response.content)


# ==========================================
# 14. END
# ==========================================

print("\n========================================")
print("       AI ANALYSIS COMPLETE")
print("========================================")
