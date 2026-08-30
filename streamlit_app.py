import os
import re
import uuid
from pathlib import Path
from io import BytesIO

import streamlit as st
from dotenv import load_dotenv
import fitz

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from google import genai

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
    ListFlowable,
    ListItem
)


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="AI Job Application Agent",
    page_icon="🤖",
    layout="wide"
)


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
ENV_FILE = BASE_DIR / ".env"

load_dotenv(ENV_FILE, override=True)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if GEMINI_API_KEY:
    GEMINI_API_KEY = (
        GEMINI_API_KEY
        .strip()
        .strip('"')
        .strip("'")
    )


# ============================================================
# GEMINI CLIENT
# ============================================================

client = None

if GEMINI_API_KEY:
    try:
        client = genai.Client(
            api_key=GEMINI_API_KEY
        )
    except Exception:
        client = None


# Use the model that worked in your project.
MODEL_NAME = "gemini-3.6-flash"


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 42px;
        font-weight: 800;
        margin-bottom: 5px;
    }

    .subtitle {
        color: #667085;
        font-size: 17px;
        margin-bottom: 25px;
    }

    .score-box {
        padding: 25px;
        border-radius: 18px;
        border: 1px solid #d0d5dd;
        text-align: center;
        margin-top: 15px;
        margin-bottom: 20px;
    }

    .score-number {
        font-size: 58px;
        font-weight: 800;
        margin: 10px;
    }

    .metric-box {
        padding: 20px;
        border-radius: 15px;
        border: 1px solid #d0d5dd;
        text-align: center;
        min-height: 120px;
    }

    .metric-number {
        font-size: 36px;
        font-weight: 800;
    }

    .metric-title {
        font-size: 16px;
        font-weight: 700;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# PDF READER
# ============================================================

def read_pdf(uploaded_file):

    if uploaded_file is None:
        return "", 0

    data = uploaded_file.getvalue()

    if not data:
        raise ValueError(
            f"{uploaded_file.name} is empty."
        )

    try:

        pdf = fitz.open(
            stream=data,
            filetype="pdf"
        )

    except Exception as e:

        raise ValueError(
            f"Cannot open PDF: {e}"
        )

    parts = []

    for page in pdf:

        text = page.get_text("text")

        if text:
            parts.append(text)

    pages = len(pdf)

    pdf.close()

    text = "\n".join(parts).strip()

    if not text:

        raise ValueError(
            f"No readable text found in {uploaded_file.name}."
        )

    return text, pages


# ============================================================
# TEXT CHUNKING
# ============================================================

def create_chunks(text):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    return splitter.split_text(text)


# ============================================================
# EMBEDDINGS
# ============================================================

@st.cache_resource
def get_embeddings():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


# ============================================================
# RAG
# ============================================================

def retrieve_context(
    resume_text,
    job_text
):

    chunks = create_chunks(
        resume_text
    )

    documents = [
        Document(
            page_content=chunk
        )
        for chunk in chunks
    ]

    embeddings = get_embeddings()

    collection_name = (
        "resume_"
        + uuid.uuid4().hex[:12]
    )

    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name=collection_name
    )

    k = min(
        4,
        len(documents)
    )

    results = vectorstore.similarity_search(
        job_text,
        k=max(1, k)
    )

    context = "\n\n".join(
        doc.page_content
        for doc in results
    )

    try:
        vectorstore.delete_collection()
    except Exception:
        pass

    return results, context


# ============================================================
# EXTRACT SCORE
# ============================================================

def extract_score(text):

    patterns = [

        r"Score\s*:\s*\**(\d{1,3})\s*/\s*100",

        r"Final Score\s*:\s*\**(\d{1,3})\s*/\s*100",

        r"Overall Match Score.*?(\d{1,3})\s*/\s*100",

        r"\b(\d{1,3})\s*/\s*100\b",

        r"\b(\d{1,3})\s*%\b"
    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            str(text),
            re.IGNORECASE | re.DOTALL
        )

        if match:

            value = int(
                match.group(1)
            )

            if 0 <= value <= 100:

                return value

    return None


# ============================================================
# CLEAN SKILL
# ============================================================

def clean_skill(skill):

    skill = str(skill).strip()

    skill = re.sub(
        r"^[\-\*\•\d\.\)\s]+",
        "",
        skill
    )

    skill = re.sub(
        r"\*\*(.*?)\*\*",
        r"\1",
        skill
    )

    skill = skill.strip()

    return skill


# ============================================================
# EXTRACT SECTION
# ============================================================

def extract_section(
    text,
    heading,
    next_headings
):

    match = re.search(
        re.escape(heading),
        text,
        re.IGNORECASE
    )

    if not match:
        return ""

    remaining = text[
        match.end():
    ]

    positions = []

    for heading_name in next_headings:

        m = re.search(
            re.escape(heading_name),
            remaining,
            re.IGNORECASE
        )

        if m:
            positions.append(
                m.start()
            )

    if positions:

        end = min(positions)

    else:

        end = len(remaining)

    return remaining[
        :end
    ].strip()


# ============================================================
# EXTRACT BULLETS
# ============================================================

def extract_bullets(section):

    if not section:
        return []

    items = []

    for line in section.splitlines():

        line = clean_skill(line)

        if not line:
            continue

        if line.lower() in {
            "none",
            "none.",
            "n/a",
            "n/a."
        }:
            continue

        # Ignore markdown headings
        if line.startswith("#"):
            continue

        items.append(line)

    unique = []

    seen = set()

    for item in items:

        key = item.lower()

        if key not in seen:

            seen.add(key)

            unique.append(item)

    return unique


# ============================================================
# EXTRACT ALL SKILLS
# ============================================================

def extract_skill_information(
    analysis
):

    required_matched_section = extract_section(
        analysis,
        "#### Required Skills Matched",
        [
            "#### Preferred Skills Matched",
            "### 3. Missing Skills"
        ]
    )

    preferred_matched_section = extract_section(
        analysis,
        "#### Preferred Skills Matched",
        [
            "### 3. Missing Skills"
        ]
    )

    required_missing_section = extract_section(
        analysis,
        "#### Required Skills Missing",
        [
            "#### Preferred Skills Missing",
            "### 4. Resume Strengths"
        ]
    )

    preferred_missing_section = extract_section(
        analysis,
        "#### Preferred Skills Missing",
        [
            "### 4. Resume Strengths"
        ]
    )

    required_matched = extract_bullets(
        required_matched_section
    )

    preferred_matched = extract_bullets(
        preferred_matched_section
    )

    required_missing = extract_bullets(
        required_missing_section
    )

    preferred_missing = extract_bullets(
        preferred_missing_section
    )

    return (
        required_matched,
        required_missing,
        preferred_matched,
        preferred_missing
    )


# ============================================================
# 70/30 SCORE
# ============================================================

def calculate_score(
    required_matched,
    required_missing,
    preferred_matched,
    preferred_missing
):

    required_total = (
        len(required_matched)
        + len(required_missing)
    )

    preferred_total = (
        len(preferred_matched)
        + len(preferred_missing)
    )

    # Required = 70%
    if required_total > 0:

        required_score = (
            len(required_matched)
            / required_total
        ) * 70

    else:

        required_score = 0

    # Preferred = 30%
    if preferred_total > 0:

        preferred_score = (
            len(preferred_matched)
            / preferred_total
        ) * 30

    else:

        preferred_score = 0

    final_score = round(
        required_score
        + preferred_score
    )

    return (
        final_score,
        required_score,
        preferred_score
    )


# ============================================================
# FALLBACK SKILL EXTRACTION
# ============================================================

def normalize_text(text):

    return re.sub(
        r"[^a-zA-Z0-9+#.\- ]",
        " ",
        text.lower()
    )


def skill_exists(
    skill,
    resume_text
):

    resume_lower = normalize_text(
        resume_text
    )

    skill_lower = normalize_text(
        skill
    )

    return skill_lower in resume_lower


# ============================================================
# LOCAL FALLBACK ANALYSIS
# ============================================================

def local_fallback_analysis(
    resume_text,
    job_text
):

    common_skills = [

        "Python",
        "Java",
        "JavaScript",
        "SQL",
        "HTML",
        "CSS",
        "React",
        "FastAPI",
        "Flask",
        "Django",
        "Git",
        "GitHub",
        "Machine Learning",
        "Deep Learning",
        "Generative AI",
        "LangChain",
        "RAG",
        "MongoDB",
        "PostgreSQL",
        "MySQL",
        "AWS",
        "Google Cloud",
        "Azure",
        "Docker",
        "Kubernetes",
        "Pandas",
        "NumPy",
        "Scikit-learn",
        "Statistics",
        "Data Analysis",
        "Data Structures and Algorithms",
        "REST APIs",
        "TensorFlow",
        "PyTorch"
    ]

    resume_lower = normalize_text(
        resume_text
    )

    job_lower = normalize_text(
        job_text
    )

    detected = []

    for skill in common_skills:

        normalized = normalize_text(
            skill
        )

        if normalized in job_lower:

            if normalized in resume_lower:

                detected.append(
                    skill
                )

    missing = []

    for skill in common_skills:

        normalized = normalize_text(
            skill
        )

        if normalized in job_lower:

            if normalized not in resume_lower:

                missing.append(
                    skill
                )

    # Split detected/missing into required
    # and preferred using common job wording.

    preferred_words = [
        "preferred",
        "nice to have",
        "good to have",
        "bonus",
        "plus",
        "optional"
    ]

    preferred_matched = []
    preferred_missing = []

    required_matched = []
    required_missing = []

    # Look for preferred section
    preferred_text = ""

    for word in preferred_words:

        index = job_lower.find(word)

        if index != -1:

            preferred_text = job_lower[
                index:
            ]

            break

    for skill in detected:

        if normalize_text(skill) in preferred_text:

            preferred_matched.append(skill)

        else:

            required_matched.append(skill)

    for skill in missing:

        if normalize_text(skill) in preferred_text:

            preferred_missing.append(skill)

        else:

            required_missing.append(skill)

    (
        final_score,
        required_score,
        preferred_score
    ) = calculate_score(
        required_matched,
        required_missing,
        preferred_matched,
        preferred_missing
    )

    analysis = f"""
### 1. Overall Match Score

**Score: {final_score} / 100**

The score is calculated using a 70/30 weighting system:
70% for required skills and 30% for preferred skills.

### 2. Matching Skills

#### Required Skills Matched

"""

    if required_matched:

        for skill in required_matched:

            analysis += (
                f"- {skill}\n"
            )

    else:

        analysis += "- None detected\n"

    analysis += """
#### Preferred Skills Matched

"""

    if preferred_matched:

        for skill in preferred_matched:

            analysis += (
                f"- {skill}\n"
            )

    else:

        analysis += "- None detected\n"

    analysis += """
### 3. Missing Skills

#### Required Skills Missing

"""

    if required_missing:

        for skill in required_missing:

            analysis += (
                f"- {skill}\n"
            )

    else:

        analysis += "- None detected\n"

    analysis += """
#### Preferred Skills Missing

"""

    if preferred_missing:

        for skill in preferred_missing:

            analysis += (
                f"- {skill}\n"
            )

    else:

        analysis += "- None detected\n"

    analysis += """

### 4. Resume Strengths

"""

    if required_matched:

        for skill in required_matched:

            analysis += (
                f"- Experience or knowledge related to {skill}\n"
            )

    else:

        analysis += (
            "- Some relevant technical skills are present.\n"
        )

    analysis += """

### 5. Resume Weaknesses

"""

    if missing:

        for skill in missing:

            analysis += (
                f"- {skill} is not clearly demonstrated in the resume.\n"
            )

    else:

        analysis += (
            "- No major missing skills detected from the available information.\n"
        )

    analysis += """

### 6. Recommended Skills to Learn

"""

    for skill in missing[:5]:

        analysis += (
            f"1. {skill}\n"
        )

    if not missing:

        analysis += (
            "1. Continue strengthening existing technical skills.\n"
        )

    analysis += """

### 7. Recommended Projects

1. Build a project using the most important missing technical skill.
2. Build a resume-ready end-to-end project related to the target role.

### 8. Interview Preparation Topics

"""

    for skill in (
        required_matched[:5]
        + missing[:3]
    ):

        analysis += (
            f"- {skill}\n"
        )

    analysis += """

### 9. Final Recommendation

"""

    if final_score >= 80:

        analysis += (
            "**Apply Immediately**\n\n"
            "The resume demonstrates strong alignment with the detected job requirements."
        )

    elif final_score >= 65:

        analysis += (
            "**Apply While Improving**\n\n"
            "The candidate has a good foundation but should continue improving the missing skills."
        )

    elif final_score >= 50:

        analysis += (
            "**Improve Skills Before Applying**\n\n"
            "Several relevant skills should be strengthened before targeting this position."
        )

    else:

        analysis += (
            "**Improve Skills Before Applying**\n\n"
            "There are significant skill gaps compared with the detected requirements."
        )

    return analysis.strip()


# ============================================================
# GEMINI ANALYSIS
# ============================================================

def analyze_with_gemini(
    resume_text,
    job_text,
    context
):

    if client is None:

        return None, "API_NOT_AVAILABLE"

    prompt = f"""
You are an expert AI recruitment assistant.

Compare the resume against the job description.

STRICT RULES:

1. Do not invent skills or experience.
2. Match skills only when the resume provides evidence.
3. Do not assume AWS from Google Cloud.
4. Do not assume Deep Learning from Machine Learning.
5. Do not assume RAG from LangChain.
6. Keep basic technologies as basic.
7. Academic projects count for junior roles.
8. Give a realistic score.
9. Do not automatically give 100.
10. Base the result only on the supplied resume and job description.
11. Clearly separate REQUIRED skills from PREFERRED skills.
12. Do not treat preferred skills as required skills.

Use exactly these sections:

### 1. Overall Match Score

**Score: XX / 100**

Explain the score.

### 2. Matching Skills

#### Required Skills Matched

- skill

#### Preferred Skills Matched

- skill

### 3. Missing Skills

#### Required Skills Missing

- skill

#### Preferred Skills Missing

- skill

### 4. Resume Strengths

- strength

### 5. Resume Weaknesses

- weakness

### 6. Recommended Skills to Learn

1. skill
2. skill
3. skill

### 7. Recommended Projects

1. project
2. project

### 8. Interview Preparation Topics

- topic
- topic
- topic

### 9. Final Recommendation

Choose one:

**Apply Immediately**

OR

**Apply While Improving**

OR

**Improve Skills Before Applying**

Explain why.

========================
RETRIEVED RESUME CONTEXT
========================

{context}

========================
FULL RESUME
========================

{resume_text}

========================
JOB DESCRIPTION
========================

{job_text}
"""

    try:

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt
        )

        if not response:

            return None, "EMPTY_RESPONSE"

        result = getattr(
            response,
            "text",
            None
        )

        if not result:

            result = str(response)

        if not result.strip():

            return None, "EMPTY_RESPONSE"

        return result.strip(), None

    except Exception as e:

        error_text = str(e)

        # Gemini quota / billing / 429 fallback
        if (
            "429" in error_text
            or "RESOURCE_EXHAUSTED" in error_text
            or "quota" in error_text.lower()
            or "exceeded your current quota"
            in error_text.lower()
        ):

            return None, "QUOTA"

        return None, error_text


# ============================================================
# DASHBOARD
# ============================================================

def show_dashboard(
    analysis
):

    (
        required_matched,
        required_missing,
        preferred_matched,
        preferred_missing
    ) = extract_skill_information(
        analysis
    )

    # Calculate our own score
    (
        score,
        required_score,
        preferred_score
    ) = calculate_score(
        required_matched,
        required_missing,
        preferred_matched,
        preferred_missing
    )

    # If Gemini gave a score, use it only when
    # our skill calculation cannot be performed.
    gemini_score = extract_score(
        analysis
    )

    if (
        not required_matched
        and not required_missing
        and not preferred_matched
        and not preferred_missing
        and gemini_score is not None
    ):

        score = gemini_score

    # ========================================================
    # TITLE
    # ========================================================

    st.markdown(
        "## 📊 Skill Match Dashboard"
    )

    # ========================================================
    # SCORE
    # ========================================================

    st.info(
        f"### Overall Match Score\n\n"
        f"# {score}/100\n\n"
        f"Resume compatibility with this job"
    )

    # ========================================================
    # 70 / 30 CALCULATION
    # ========================================================

    st.markdown(
        "### 📐 70/30 Score Calculation"
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        st.info(
            f"🔵 Required Skills\n\n"
            f"**{required_score:.1f}/70**"
        )

    with c2:

        st.info(
            f"🟣 Preferred Skills\n\n"
            f"**{preferred_score:.1f}/30**"
        )

    with c3:

        st.success(
            f"🎯 Final Score\n\n"
            f"**{score}/100**"
        )

    # ========================================================
    # PROGRESS
    # ========================================================

    st.progress(
        min(
            max(score / 100, 0),
            1
        )
    )

    # ========================================================
    # RECOMMENDATION
    # ========================================================

    if score >= 80:

        st.success(
            "🎉 Excellent match! "
            "The candidate strongly matches this role."
        )

    elif score >= 65:

        st.info(
            "👍 Good match! "
            "The candidate meets many requirements."
        )

    elif score >= 50:

        st.warning(
            "⚠️ Moderate match. "
            "Some skills should be improved."
        )

    else:

        st.error(
            "🔴 Low match. "
            "Significant skill gaps were detected."
        )

    # ========================================================
    # METRICS
    # ========================================================

    c1, c2, c3 = st.columns(3)

    with c1:

        st.metric(
            "🟢 Required Matched",
            len(required_matched)
        )

    with c2:

        st.metric(
            "🟣 Preferred Matched",
            len(preferred_matched)
        )

    with c3:

        st.metric(
            "🔴 Missing Skills",
            len(required_missing)
            + len(preferred_missing)
        )

    # ========================================================
    # SKILL BREAKDOWN
    # ========================================================

    st.markdown(
        "### 📋 Skill Breakdown"
    )

    st.markdown(
        "#### 🔵 Required Skills"
    )

    col1, col2 = st.columns(2)

    with col1:

        st.write(
            f"Matched: **{len(required_matched)}**"
        )

    with col2:

        st.write(
            f"Missing: **{len(required_missing)}**"
        )

    st.write(
        "Weight: **70%**"
    )

    st.write(
        f"Contribution: **{required_score:.1f}/70**"
    )

    st.divider()

    st.markdown(
        "#### 🟣 Preferred Skills"
    )

    col1, col2 = st.columns(2)

    with col1:

        st.write(
            f"Matched: **{len(preferred_matched)}**"
        )

    with col2:

        st.write(
            f"Missing: **{len(preferred_missing)}**"
        )

    st.write(
        "Weight: **30%**"
    )

    st.write(
        f"Contribution: **{preferred_score:.1f}/30**"
    )

    # ========================================================
    # REQUIRED MATCHED
    # ========================================================

    st.markdown(
        "### 🔵 Required Skills Matched"
    )

    if required_matched:

        for skill in required_matched:

            st.success(
                f"✓ {skill}"
            )

    else:

        st.caption(
            "No required skills detected."
        )

    # ========================================================
    # PREFERRED MATCHED
    # ========================================================

    st.markdown(
        "### 🟣 Preferred Skills Matched"
    )

    if preferred_matched:

        for skill in preferred_matched:

            st.info(
                f"✓ {skill}"
            )

    else:

        st.caption(
            "No preferred skills detected."
        )

    # ========================================================
    # REQUIRED MISSING
    # ========================================================

    st.markdown(
        "### 🔴 Required Skills Missing"
    )

    if required_missing:

        for skill in required_missing:

            st.error(
                f"✗ {skill}"
            )

    else:

        st.success(
            "No required skill gaps detected."
        )

    # ========================================================
    # PREFERRED MISSING
    # ========================================================

    st.markdown(
        "### 🟡 Preferred Skills Missing"
    )

    if preferred_missing:

        for skill in preferred_missing:

            st.warning(
                f"• {skill}"
            )

    else:

        st.success(
            "No preferred skill gaps detected."
        )

    return (
        score,
        required_matched,
        required_missing,
        preferred_matched,
        preferred_missing
    )


# ============================================================
# PDF REPORT
# ============================================================

def make_pdf_report(
    analysis,
    score,
    required_matched,
    required_missing,
    preferred_matched,
    preferred_missing,
    resume_name,
    job_name
):

    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=42,
        leftMargin=42,
        topMargin=42,
        bottomMargin=42
    )

    styles = getSampleStyleSheet()

    title = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        fontSize=22,
        leading=28,
        spaceAfter=14
    )

    subtitle = ParagraphStyle(
        "Subtitle",
        parent=styles["Normal"],
        alignment=TA_CENTER,
        fontSize=10,
        textColor=colors.grey,
        spaceAfter=18
    )

    heading = ParagraphStyle(
        "Heading",
        parent=styles["Heading2"],
        fontSize=15,
        leading=19,
        spaceBefore=12,
        spaceAfter=8
    )

    body = ParagraphStyle(
        "Body",
        parent=styles["BodyText"],
        fontSize=9.5,
        leading=14,
        spaceAfter=6
    )

    small = ParagraphStyle(
        "Small",
        parent=body,
        fontSize=8,
        leading=11
    )

    story = []

    story.append(
        Paragraph(
            "AI Job Application Agent",
            title
        )
    )

    story.append(
        Paragraph(
            "AI-Powered Resume & Job Match Analysis Report",
            subtitle
        )
    )

    info_data = [
        ["Resume", resume_name],
        ["Job Description", job_name],
        ["Overall Match Score", f"{score}/100"],
    ]

    info_table = Table(
        info_data,
        colWidths=[125, 365]
    )

    info_table.setStyle(
        TableStyle([
            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.5,
                colors.grey
            ),
            (
                "FONTNAME",
                (0, 0),
                (0, -1),
                "Helvetica-Bold"
            ),
            (
                "VALIGN",
                (0, 0),
                (-1, -1),
                "TOP"
            ),
            (
                "PADDING",
                (0, 0),
                (-1, -1),
                7
            ),
        ])
    )

    story.append(
        info_table
    )

    story.append(
        Spacer(1, 16)
    )

    story.append(
        Paragraph(
            "70/30 Skill Score",
            heading
        )
    )

    score_data = [
        ["Category", "Matched", "Missing", "Weight", "Contribution"],
        [
            "Required",
            str(len(required_matched)),
            str(len(required_missing)),
            "70%",
            f"{70 * len(required_matched) / max(1, len(required_matched) + len(required_missing)):.1f}/70"
        ],
        [
            "Preferred",
            str(len(preferred_matched)),
            str(len(preferred_missing)),
            "30%",
            f"{30 * len(preferred_matched) / max(1, len(preferred_matched) + len(preferred_missing)):.1f}/30"
        ],
    ]

    score_table = Table(
        score_data,
        colWidths=[
            90,
            80,
            80,
            80,
            160
        ]
    )

    score_table.setStyle(
        TableStyle([
            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.5,
                colors.grey
            ),
            (
                "BACKGROUND",
                (0, 0),
                (-1, 0),
                colors.lightgrey
            ),
            (
                "FONTNAME",
                (0, 0),
                (-1, 0),
                "Helvetica-Bold"
            ),
            (
                "ALIGN",
                (1, 1),
                (-1, -1),
                "CENTER"
            ),
            (
                "PADDING",
                (0, 0),
                (-1, -1),
                6
            ),
        ])
    )

    story.append(
        score_table
    )

    story.append(
        Paragraph(
            "Required Skills Matched",
            heading
        )
    )

    if required_matched:

        story.append(
            ListFlowable(
                [
                    ListItem(
                        Paragraph(
                            str(skill),
                            body
                        )
                    )
                    for skill in required_matched
                ],
                bulletType="bullet",
                leftIndent=18
            )
        )

    else:

        story.append(
            Paragraph(
                "None detected.",
                body
            )
        )

    story.append(
        Paragraph(
            "Preferred Skills Matched",
            heading
        )
    )

    if preferred_matched:

        story.append(
            ListFlowable(
                [
                    ListItem(
                        Paragraph(
                            str(skill),
                            body
                        )
                    )
                    for skill in preferred_matched
                ],
                bulletType="bullet",
                leftIndent=18
            )
        )

    else:

        story.append(
            Paragraph(
                "None detected.",
                body
            )
        )

    story.append(
        Paragraph(
            "Required Skills Missing",
            heading
        )
    )

    if required_missing:

        story.append(
            ListFlowable(
                [
                    ListItem(
                        Paragraph(
                            str(skill),
                            body
                        )
                    )
                    for skill in required_missing
                ],
                bulletType="bullet",
                leftIndent=18
            )
        )

    else:

        story.append(
            Paragraph(
                "None detected.",
                body
            )
        )

    story.append(
        Paragraph(
            "Preferred Skills Missing",
            heading
        )
    )

    if preferred_missing:

        story.append(
            ListFlowable(
                [
                    ListItem(
                        Paragraph(
                            str(skill),
                            body
                        )
                    )
                    for skill in preferred_missing
                ],
                bulletType="bullet",
                leftIndent=18
            )
        )

    else:

        story.append(
            Paragraph(
                "None detected.",
                body
            )
        )

    story.append(
        PageBreak()
    )

    story.append(
        Paragraph(
            "Complete AI Analysis",
            heading
        )
    )

    for raw_line in analysis.splitlines():

        line = raw_line.strip()

        if not line:

            story.append(
                Spacer(1, 5)
            )

            continue

        line = re.sub(
            r"\*\*(.*?)\*\*",
            r"<b>\1</b>",
            line
        )

        line = re.sub(
            r"`(.*?)`",
            r"<font name='Courier'>\1</font>",
            line
        )

        if line.startswith("### "):

            story.append(
                Paragraph(
                    line[4:],
                    heading
                )
            )

        elif line.startswith("## "):

            story.append(
                Paragraph(
                    line[3:],
                    heading
                )
            )

        elif line.startswith("- "):

            story.append(
                Paragraph(
                    "• " + line[2:],
                    body
                )
            )

        else:

            story.append(
                Paragraph(
                    line,
                    body
                )
            )

    story.append(
        Spacer(1, 15)
    )

    story.append(
        Paragraph(
            "Generated by AI Job Application Agent",
            small
        )
    )

    doc.build(
        story
    )

    return buffer.getvalue()


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">🤖 AI Job Application Agent</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Upload your resume and a job description to analyze your job match '
    'using RAG and Gemini.'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        "## ⚙️ Application"
    )

    st.markdown(
        """
        - 🤖 Gemini AI
        - 🔎 RAG
        - 🗃️ ChromaDB
        - 🔗 LangChain
        - 🤗 HuggingFace
        - 📄 PyMuPDF
        - 📑 PDF Report
        - 🛡️ Gemini Quota Fallback
        """
    )

    st.divider()

    st.caption(
        f"Model: {MODEL_NAME}"
    )

    if GEMINI_API_KEY:

        st.success(
            "Gemini API key detected"
        )

    else:

        st.warning(
            "Gemini API key not detected. "
            "Local fallback will be used."
        )


# ============================================================
# UPLOAD
# ============================================================

st.markdown(
    "## 📄 Upload Documents"
)

col1, col2 = st.columns(2)

with col1:

    resume_file = st.file_uploader(
        "Upload Resume",
        type=["pdf"],
        key="resume_upload"
    )

with col2:

    job_file = st.file_uploader(
        "Upload Job Description",
        type=["pdf"],
        key="job_upload"
    )


if not resume_file or not job_file:

    st.info(
        "Upload both PDFs to begin."
    )

    st.stop()


# ============================================================
# READ PDFS
# ============================================================

with st.spinner(
    "Reading PDF files..."
):

    try:

        resume_text, resume_pages = read_pdf(
            resume_file
        )

        job_text, job_pages = read_pdf(
            job_file
        )

    except Exception as e:

        st.error(
            f"❌ Unable to read PDF files: {e}"
        )

        st.stop()


st.success(
    f"Resume loaded successfully. Pages: {resume_pages}"
)

st.success(
    f"Job description loaded successfully. Pages: {job_pages}"
)


# ============================================================
# RAG
# ============================================================

chunks = create_chunks(
    resume_text
)

st.write(
    f"📚 Resume chunks created: **{len(chunks)}**"
)


with st.spinner(
    "Creating embeddings and retrieving relevant resume context..."
):

    try:

        retrieved_docs, rag_context = retrieve_context(
            resume_text,
            job_text
        )

    except Exception as e:

        st.error(
            f"❌ RAG/ChromaDB error: {e}"
        )

        st.stop()


st.success(
    "✅ Embeddings ready."
)

st.success(
    "✅ ChromaDB ready."
)


with st.expander(
    "🔎 View Retrieved Resume Context"
):

    for i, doc in enumerate(
        retrieved_docs,
        1
    ):

        st.markdown(
            f"### Retrieved Result {i}"
        )

        st.write(
            doc.page_content
        )


# ============================================================
# ANALYZE BUTTON
# ============================================================

if st.button(
    "🚀 Analyze Job Match",
    type="primary",
    use_container_width=True
):

    with st.spinner(
        "🤖 Analyzing resume and job description..."
    ):

        # ----------------------------------------------------
        # TRY GEMINI
        # ----------------------------------------------------

        analysis, error = analyze_with_gemini(
            resume_text,
            job_text,
            rag_context
        )

        # ----------------------------------------------------
        # QUOTA FALLBACK
        # ----------------------------------------------------

        if error == "QUOTA":

            st.warning(
                "⚠️ Gemini free-tier quota has been reached."
            )

            st.info(
                "The application is automatically switching "
                "to the built-in local analysis engine. "
                "You do not need to pay for Gemini."
            )

            analysis = local_fallback_analysis(
                resume_text,
                job_text
            )

            st.session_state[
                "analysis_mode"
            ] = "Local Fallback"

        # ----------------------------------------------------
        # API NOT AVAILABLE
        # ----------------------------------------------------

        elif error == "API_NOT_AVAILABLE":

            st.warning(
                "⚠️ Gemini API is not available."
            )

            st.info(
                "Using the built-in local analysis engine."
            )

            analysis = local_fallback_analysis(
                resume_text,
                job_text
            )

            st.session_state[
                "analysis_mode"
            ] = "Local Fallback"

        # ----------------------------------------------------
        # EMPTY RESPONSE
        # ----------------------------------------------------

        elif error == "EMPTY_RESPONSE":

            st.warning(
                "⚠️ Gemini returned an empty response."
            )

            st.info(
                "Using the built-in local analysis engine."
            )

            analysis = local_fallback_analysis(
                resume_text,
                job_text
            )

            st.session_state[
                "analysis_mode"
            ] = "Local Fallback"

        # ----------------------------------------------------
        # OTHER API ERROR
        # ----------------------------------------------------

        elif error:

            st.warning(
                "⚠️ Gemini encountered an error."
            )

            with st.expander(
                "View Gemini error"
            ):

                st.code(
                    error
                )

            st.info(
                "Using the built-in local analysis engine "
                "so the project can continue working."
            )

            analysis = local_fallback_analysis(
                resume_text,
                job_text
            )

            st.session_state[
                "analysis_mode"
            ] = "Local Fallback"

        # ----------------------------------------------------
        # GEMINI SUCCESS
        # ----------------------------------------------------

        else:

            st.success(
                "✅ Gemini analysis completed successfully!"
            )

            st.session_state[
                "analysis_mode"
            ] = "Gemini AI"

        # ----------------------------------------------------
        # SAVE ANALYSIS
        # ----------------------------------------------------

        st.session_state[
            "analysis"
        ] = analysis


# ============================================================
# RESULTS
# ============================================================

if "analysis" in st.session_state:

    analysis = st.session_state[
        "analysis"
    ]

    st.divider()

    # ========================================================
    # MODE
    # ========================================================

    if (
        st.session_state.get(
            "analysis_mode"
        )
        == "Local Fallback"
    ):

        st.info(
            "🛡️ Analysis Mode: Local Quota Fallback"
        )

    else:

        st.success(
            "🤖 Analysis Mode: Gemini AI"
        )

    # ========================================================
    # DASHBOARD
    # ========================================================

    (
        score,
        required_matched,
        required_missing,
        preferred_matched,
        preferred_missing
    ) = show_dashboard(
        analysis
    )

    # ========================================================
    # DETAILED ANALYSIS
    # ========================================================

    st.divider()

    st.markdown(
        "## 🧠 Complete AI Job Analysis"
    )

    st.markdown(
        analysis
    )

    # ========================================================
    # FINAL RECOMMENDATION
    # ========================================================

    st.divider()

    st.markdown(
        "## 🎯 Application Recommendation"
    )

    if score >= 80:

        st.success(
            "🟢 Apply Immediately"
        )

    elif score >= 65:

        st.info(
            "🔵 Apply While Improving"
        )

    elif score >= 50:

        st.warning(
            "🟡 Improve Skills Before Applying"
        )

    else:

        st.error(
            "🔴 Build Skills First"
        )

    # ========================================================
    # PDF EXPORT
    # ========================================================

    st.divider()

    st.markdown(
        "## 📥 Export Analysis"
    )

    try:

        pdf_data = make_pdf_report(
            analysis=analysis,
            score=score,
            required_matched=required_matched,
            required_missing=required_missing,
            preferred_matched=preferred_matched,
            preferred_missing=preferred_missing,
            resume_name=resume_file.name,
            job_name=job_file.name
        )

        st.download_button(
            label="📄 Download Complete PDF Report",
            data=pdf_data,
            file_name="AI_Job_Match_Analysis_Report.pdf",
            mime="application/pdf",
            use_container_width=True
        )

        st.success(
            "✅ PDF report is ready."
        )

    except Exception as e:

        st.error(
            f"❌ Could not create PDF report: {e}"
        )

    # ========================================================
    # TEXT EXPORT
    # ========================================================

    export_text = (
        "AI JOB APPLICATION AGENT\n"
        "========================\n\n"

        f"Resume: {resume_file.name}\n"

        f"Job Description: {job_file.name}\n"

        f"Analysis Mode: "
        f"{st.session_state.get('analysis_mode', 'Unknown')}\n"

        f"Overall Match Score: "
        f"{score}/100\n\n"

        "REQUIRED SKILLS MATCHED\n"
        "=======================\n"
        + "\n".join(
            f"- {x}"
            for x in required_matched
        )

        + "\n\nREQUIRED SKILLS MISSING\n"
        "=======================\n"
        + "\n".join(
            f"- {x}"
            for x in required_missing
        )

        + "\n\nPREFERRED SKILLS MATCHED\n"
        "=========================\n"
        + "\n".join(
            f"- {x}"
            for x in preferred_matched
        )

        + "\n\nPREFERRED SKILLS MISSING\n"
        "========================\n"
        + "\n".join(
            f"- {x}"
            for x in preferred_missing
        )

        + "\n\nFULL AI ANALYSIS\n"
        "================\n"
        + analysis
    )

    st.download_button(
        "📝 Download Text Analysis",
        data=export_text,
        file_name="AI_Job_Match_Analysis.txt",
        mime="text/plain"
    )

    st.success(
        "✅ Analysis completed successfully!"
    )