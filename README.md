# 🤖 AI Job Application Agent

An AI-powered resume and job matching application that analyzes a candidate's resume against a job description using Retrieval-Augmented Generation (RAG), LangChain, Google Gemini, ChromaDB, and an explainable 70/30 skill-scoring system.

The application helps students and job seekers understand their compatibility with a job role, identify missing skills, and receive AI-generated recommendations for improving their job readiness.

---

## 📌 Project Overview

Finding a suitable job can be difficult because candidates often do not know how well their skills match a particular job description.

The AI Job Application Agent solves this problem by allowing users to upload:

- 📄 Resume PDF
- 💼 Job Description PDF

The system extracts the document content, processes the resume using a RAG pipeline, retrieves relevant information, and uses Google Gemini for intelligent analysis.

The final results are presented through an interactive Streamlit dashboard.

---

## 🎯 Objectives

- Analyze a resume against a specific job description
- Identify required skills present in the resume
- Identify preferred skills present in the resume
- Detect missing skills
- Use RAG to retrieve relevant resume information
- Use LangChain for AI/RAG workflow integration
- Use Google Gemini for intelligent job-match analysis
- Calculate an explainable job-match score
- Provide personalized skill recommendations
- Generate downloadable PDF reports
- Provide an interactive web interface

---

## ✨ Key Features

### 📄 Resume Upload

Users can upload their resume in PDF format.

The application extracts readable text from the PDF for further analysis.

### 💼 Job Description Upload

Users can upload a job description in PDF format.

The system analyzes the requirements and skills mentioned in the job description.

### 🔎 RAG-Based Resume Retrieval

The application uses Retrieval-Augmented Generation (RAG) to retrieve relevant sections of the resume.

Workflow:

Resume PDF
↓
Text Extraction
↓
Text Chunking
↓
HuggingFace Embeddings
↓
ChromaDB
↓
Similarity Search
↓
Relevant Resume Context

This relevant context is then provided to the AI analysis process.

### 🔗 LangChain Integration

LangChain is used for the RAG and document-processing workflow.

It supports:

- Document processing
- Text splitting
- Embedding integration
- Vector-store integration
- Retrieval workflow
- Gemini-based analysis

### 🗃️ ChromaDB Vector Database

ChromaDB is used as the vector store for resume embeddings.

It enables semantic similarity search and retrieval of relevant resume information.

### 🧠 Google Gemini AI

Google Gemini is used to analyze the resume and job description.

The AI generates:

- Overall job-match analysis
- Resume strengths
- Resume weaknesses
- Missing skills
- Recommended skills
- Recommended projects
- Interview preparation topics
- Final application recommendation

---

# 📐 70/30 Skill Scoring

The project uses an explainable 70/30 scoring mechanism.

## 🔵 Required Skills — 70%

Required skills contribute up to 70 points.

Formula:

Required Score =
(Matched Required Skills / Total Required Skills) × 70

## 🟣 Preferred Skills — 30%

Preferred skills contribute up to 30 points.

Formula:

Preferred Score =
(Matched Preferred Skills / Total Preferred Skills) × 30

## 🎯 Final Match Score

Final Score =
Required Score + Preferred Score

Maximum Score = 100

### Example

Required Score: 70 / 70

Preferred Score: 12.9 / 30

Final Score: 82.9 / 100

The dashboard displays the individual contributions so that the final score is transparent and explainable.

---

# 📊 Skill Match Dashboard

The Streamlit dashboard displays:

- Overall Match Score
- Required Skill Score
- Preferred Skill Score
- Required Skills Matched
- Preferred Skills Matched
- Missing Skills
- Required Skill Breakdown
- Preferred Skill Breakdown
- AI-generated recommendations

Example:

Overall Match Score
83 / 100

Required Skills: 70 / 70

Preferred Skills: 12.9 / 30

Required Matched: 9

Preferred Matched: 3

Missing Skills: 4

The values change according to the uploaded resume and job description.

---

# 🧠 AI Analysis

After processing the documents, the application generates a detailed analysis containing:

### 1. Overall Match Score

An overall compatibility score between the candidate and the job.

### 2. Matching Skills

Identifies:

- Required skills matched
- Preferred skills matched

### 3. Missing Skills

Identifies:

- Required skills missing
- Preferred skills missing

### 4. Resume Strengths

Highlights the candidate's relevant strengths.

### 5. Resume Weaknesses

Identifies areas where the resume may be improved.

### 6. Recommended Skills

Suggests skills that the candidate should learn.

### 7. Recommended Projects

Suggests projects that can help improve the candidate's profile.

### 8. Interview Preparation

Provides relevant topics for interview preparation.

### 9. Final Recommendation

Provides an application recommendation based on the analysis.

---

# 🛡️ Gemini API Quota Fallback

The application includes a fallback mechanism for Gemini API availability and quota-related problems.

If Gemini becomes unavailable because of a quota, rate-limit, or API error, the application can rely on local skill-matching and scoring logic instead of completely stopping the application.

This allows the core matching functionality to remain usable even when Gemini analysis is temporarily unavailable.

> Note: Gemini API availability and quota limits depend on the Google AI API account and model being used.

---

# 📄 PDF Report Generation

The application can generate a downloadable PDF report containing the job-match analysis.

The report can include:

- Resume name
- Job description name
- Overall match score
- Matched skills
- Missing skills
- Detailed AI analysis
- Recommendations

PDF generation is implemented using ReportLab.

---

# 🏗️ System Architecture

User
│
▼
Streamlit Interface
│
├───────────────┐
▼               ▼
Resume PDF       Job Description PDF
│               │
└───────┬───────┘
        ▼
PDF Text Extraction
        │
        ▼
Text Chunking
        │
        ▼
HuggingFace Embeddings
        │
        ▼
ChromaDB Vector Store
        │
        ▼
RAG Retrieval
        │
        ▼
Google Gemini
        │
        ├───────────────┬───────────────┐
        ▼               ▼               ▼
Required Skills   Preferred Skills   AI Analysis
        │               │               │
        └───────────────┼───────────────┘
                        ▼
                  70/30 Scoring
                        │
                        ▼
                 Match Dashboard
                        │
                 ┌──────┴──────┐
                 ▼             ▼
             PDF Report    Text Report

---

# 🔄 Application Workflow

1. Upload Resume
2. Upload Job Description
3. Extract PDF Text
4. Split Resume into Chunks
5. Generate Embeddings
6. Store Embeddings in ChromaDB
7. Retrieve Relevant Resume Context
8. Analyze Using Gemini
9. Identify Required and Preferred Skills
10. Calculate 70/30 Score
11. Display Skill Match Dashboard
12. Generate Detailed Analysis
13. Export PDF/Text Report

---

# 🛠️ Technology Stack

| Technology | Purpose |
|------------|---------|
| Python | Core programming language |
| Streamlit | Web application interface |
| LangChain | RAG and AI workflow |
| Google Gemini | Generative AI analysis |
| ChromaDB | Vector database |
| HuggingFace | Text embeddings |
| PyMuPDF | PDF text extraction |
| ReportLab | PDF report generation |
| python-dotenv | Environment variable management |
| Pandas | Data processing |
| NumPy | Numerical operations |
| Scikit-learn | Supporting ML functionality |
| Git & GitHub | Version control |

---

# 📁 Project Structure

AI-Job-Application-Agent/
│
├── streamlit_app.py
├── app.py
├── config.py
├── requirements.txt
│
├── rag_job_test.py
├── test_rag.py
├── test_pdf.py
├── test_jd.py
│
├── job_descriptions/
│
├── .env.example
├── .gitignore
└── README.md

---

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/shreyawabale/ai-job-application-agent.git
cd ai-job-application-agent

2. Create a Virtual Environment
python -m venv venv

3. Activate the Virtual Environment
Windows
venv\Scripts\activate
Linux/macOS
source venv/bin/activate

4. Install Dependencies
pip install -r requirements.txt
🔑 Gemini API Key Configuration
Create a .env file in the project root.

Add:

GEMINI_API_KEY=YOUR_GEMINI_API_KEY

Replace YOUR_GEMINI_API_KEY with your own Gemini API key.

⚠️ Security Warning

Never commit your .env file to GitHub.

The project uses environment variables to protect API credentials.

▶️ Run the Application

Start the Streamlit application:

streamlit run streamlit_app.py

The application will open in your browser.

Usually:

http://localhost:8501
🧪 Testing

The repository contains supporting testing files such as:

test_rag.py
test_pdf.py
test_jd.py
rag_job_test.py

These files are used to test individual components during development.

The main application is launched using:

streamlit run streamlit_app.py
📌 Example Use Case

A candidate wants to apply for a Junior AI Engineer position.

The candidate uploads:

Resume.pdf
AI_Engineer_Job.pdf

The system processes both documents and identifies:

Required Skills
Python ✓
Machine Learning ✓
Deep Learning ✗
SQL ✓
Git ✓
LangChain ✓
RAG ✗
Preferred Skills
Docker ✗
AWS ✗
FastAPI ✓
Generative AI ✓

The scoring system then calculates the final compatibility score.

The dashboard provides:

Match score
Matching skills
Missing skills
Resume strengths
Resume weaknesses
Recommended skills
Recommended projects
Interview preparation topics
🔐 Security

This project requires an API key for Gemini.

For security:

Store API keys in .env
Never hard-code API keys in source code
Never commit .env to GitHub
Never share API keys publicly
Do not upload private resumes or personal information unnecessarily

If an API key is accidentally exposed, revoke it and generate a new one.

🚀 Future Enhancements

Possible future improvements include:

Automated job searching
Job portal integration
Resume optimization
Automatic cover-letter generation
Interview question generation
Personalized learning paths
Multiple resume support
User authentication
Cloud deployment
Advanced application analytics
Additional LLM providers
Automated job application assistance
🎓 Project Context

This project was developed as part of an NIELIT internship project to demonstrate the practical application of:

Artificial Intelligence
Generative AI
Retrieval-Augmented Generation
Natural Language Processing
Vector Databases
Semantic Search
Resume Analysis
Skill Matching
📜 Conclusion

The AI Job Application Agent combines Generative AI, RAG, LangChain, ChromaDB, and rule-based scoring to create an intelligent resume-job matching system.

The system helps candidates understand their compatibility with a job role by providing:

Transparent match score
Required skill analysis
Preferred skill analysis
Missing skill identification
Resume strengths and weaknesses
Learning recommendations
Interview preparation topics
Downloadable reports

The project demonstrates how modern AI technologies can be applied to solve a practical problem in career development and job preparation.

👩‍💻 Author

Shreya Wabale

Computer Engineering
Pravara Rural Engineering College, Loni

Interested in AI, Generative AI, Agentic AI and Software Development.

⭐ If you find this project useful, consider giving the repository a star!


