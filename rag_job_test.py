# ==========================================
# RAG + JOB DESCRIPTION ANALYSIS
# ==========================================

from langchain_google_genai import ChatGoogleGenerativeAI
from config import GOOGLE_API_KEY
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# ==========================================
# 1. LOAD RESUME
# ==========================================

resume_path = "resumes/Shreya_Resume.pdf"

resume_loader = PyPDFLoader(resume_path)
resume_documents = resume_loader.load()

print("\n========================================")
print("          RESUME LOADED")
print("========================================")

print("Resume pages:", len(resume_documents))


# ==========================================
# 2. LOAD JOB DESCRIPTION
# ==========================================

jd_path = "job_descriptions/AI_Engineer_Job.pdf"

jd_loader = PyPDFLoader(jd_path)
jd_documents = jd_loader.load()

print("\n========================================")
print("       JOB DESCRIPTION LOADED")
print("========================================")

print("JD pages:", len(jd_documents))


# ==========================================
# 3. SPLIT RESUME INTO CHUNKS
# ==========================================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100
)

resume_chunks = text_splitter.split_documents(
    resume_documents
)

print("\nResume chunks:", len(resume_chunks))


# ==========================================
# 4. CREATE EMBEDDINGS
# ==========================================

print("\nCreating embeddings...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embeddings ready.")


# ==========================================
# 5. CREATE CHROMADB VECTOR STORE
# ==========================================

print("\nCreating ChromaDB...")

vectorstore = Chroma.from_documents(
    documents=resume_chunks,
    embedding=embeddings,
    collection_name="resume_collection",
    persist_directory="chroma_job_db"
)
print("ChromaDB ready.")


# ==========================================
# 6. EXTRACT JOB DESCRIPTION TEXT
# ==========================================

jd_text = "\n".join(
    document.page_content
    for document in jd_documents
)


# ==========================================
# 7. RETRIEVE RELEVANT RESUME INFORMATION
# ==========================================

query = f"""
Job Description:

{jd_text}

Find the resume information that is most relevant
to the skills and requirements in this job description.
"""

print("\n========================================")
print("       PERFORMING RAG RETRIEVAL")
print("========================================")

# Use MMR to retrieve relevant but diverse chunks
results = vectorstore.max_marginal_relevance_search(
    query,
    k=3,
    fetch_k=6
)


# ==========================================
# 8. DISPLAY RETRIEVED INFORMATION
# ==========================================

print("\n========================================")
print("        RETRIEVED RESUME CONTEXT")
print("========================================\n")

retrieved_context = ""

for i, result in enumerate(results, start=1):

    print(f"--- Retrieved Result {i} ---")
    print(result.page_content)
    print()

    retrieved_context += result.page_content + "\n\n"

# ==========================================
# 9. SEND RAG CONTEXT TO GEMINI
# ==========================================

print("\n========================================")
print("          SENDING TO GEMINI")
print("========================================")

llm = ChatGoogleGenerativeAI(
    model="gemini-3.6-flash",
    google_api_key=GOOGLE_API_KEY,
    temperature=0
)

# ==========================================
# 10. CREATE ANALYSIS PROMPT
# ==========================================

prompt = f"""
You are an AI Job Application Agent.

Analyze the candidate's resume against the job description.

IMPORTANT:
Use the retrieved resume context as the primary source
for determining the candidate's skills and experience.

==============================
RETRIEVED RESUME CONTEXT
==============================

{retrieved_context}

==============================
JOB DESCRIPTION
==============================

{jd_text}

==============================
ANALYSIS REQUIRED
==============================

Provide:

1. Overall Match Score
2. Matching Skills
3. Missing Skills
4. Resume Strengths
5. Resume Weaknesses
6. Recommended Skills
7. Recommended Projects
8. Interview Preparation Topics
9. Final Recommendation

Give a clear and structured response.
"""


# ==========================================
# 11. GET GEMINI RESPONSE
# ==========================================

response = llm.invoke(prompt)


# ==========================================
# 12. DISPLAY AI ANALYSIS
# ==========================================

print("\n========================================")
print("          AI RAG ANALYSIS")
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
# 13. END
# ==========================================

print("\n========================================")
print("          RAG ANALYSIS END")
print("========================================")