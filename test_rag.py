# ==========================================
# RAG TEST - RESUME PDF
# ==========================================

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# ==========================================
# 1. LOAD RESUME PDF
# ==========================================

pdf_path = "resumes/Shreya_Resume.pdf"

loader = PyPDFLoader(pdf_path)
documents = loader.load()

print("\n========================================")
print("        PDF LOADED SUCCESSFULLY")
print("========================================")

print("Pages loaded:", len(documents))


# ==========================================
# 2. SPLIT DOCUMENT INTO CHUNKS
# ==========================================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)

print("\n========================================")
print("        TEXT CHUNKING COMPLETE")
print("========================================")

print("Number of chunks:", len(chunks))


# ==========================================
# 3. CREATE EMBEDDINGS
# ==========================================

print("\nCreating embeddings...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embeddings created successfully.")


# ==========================================
# 4. CREATE CHROMA VECTOR DATABASE
# ==========================================

print("\nCreating ChromaDB vector store...")

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="chroma_db"
)

print("ChromaDB created successfully.")


# ==========================================
# 5. TEST RETRIEVAL
# ==========================================

query = "What technical skills does Shreya have?"

results = vectorstore.similarity_search(
    query,
    k=3
)


# ==========================================
# 6. DISPLAY RETRIEVED INFORMATION
# ==========================================

print("\n========================================")
print("        RAG RETRIEVAL RESULT")
print("========================================\n")

for i, result in enumerate(results, start=1):

    print(f"--- Result {i} ---")
    print(result.page_content)
    print()
    

print("========================================")
print("             RAG TEST END")
print("========================================")