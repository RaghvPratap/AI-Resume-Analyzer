
import os
import json
import tempfile

import streamlit as st
import plotly.graph_objects as go

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# 2. CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.main-title {
    font-size: 38px;
    font-weight: 750;
    color: #2563eb;
    text-align: center;
}

.subtitle {
    text-align: center;
    color: #64748b;
    font-size: 16px;
}

.section-title {
    font-size: 24px;
    font-weight: 650;
}

.skill {
    display: inline-block;
    padding: 6px 12px;
    margin: 4px;
    border-radius: 15px;
    font-size: 13px;
    color: #1e293b;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. LOAD ENVIRONMENT VARIABLES
# ============================================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    st.error(
        "GROQ_API_KEY not found. Please configure your .env file."
    )
    st.stop()


# ============================================================
# 4. INITIALIZE GROQ LLM
# ============================================================

@st.cache_resource
def initialize_llm():

    return ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0
    )


llm = initialize_llm()


# ============================================================
# 5. PYDANTIC SCHEMAS
# ============================================================

class ResumeAnalysis(BaseModel):

    candidate_name: str = Field(
        description="Name of candidate"
    )

    skills: list[str] = Field(
        description="Candidate's skills"
    )

    education: list[str] = Field(
        description="Educational qualifications"
    )

    experience: str = Field(
        description="Work experience"
    )

    strengths: list[str] = Field(
        description="Candidate's strengths"
    )

    weaknesses: list[str] = Field(
        description="Areas of improvement"
    )

    missing_skills: list[str] = Field(
        description="Required job skills not evidenced in resume"
    )

    match_score: int = Field(
        description="Compatibility score between 0 and 100",
        ge=0,
        le=100
    )

    recommendations: list[str] = Field(
        description="Suggestions to improve the resume"
    )


class JobReq(BaseModel):

    req_skills: list[str] = Field(
        description="Skills explicitly required for the job"
    )

    prefered_skills: list[str] = Field(
        description="Skills mentioned as preferred or desirable"
    )


class Categories(BaseModel):

    tech_skills: list[str] = Field(
        description="Programming languages, frameworks, tools and technical concepts"
    )

    non_tech_skills: list[str] = Field(
        description="Communication, leadership, teamwork and other soft skills"
    )


class ExperienceEducationAssessment(BaseModel):

    relevance_score: int = Field(
        description="Relevance of candidate's education and experience to the job, from 0 to 100",
        ge=0,
        le=100
    )

    reasoning: str = Field(
        description="Explain the score using evidence from the resume and job description"
    )


class MatchScoreBreakdown(BaseModel):

    required_skill_score: float | None

    preferred_skill_score: float | None

    experience_education_score: int

    final_match_score: int


class FinalResumeReport(BaseModel):

    candidate_name: str
    skills: list[str]
    education: list[str]
    experience: str

    strengths: list[str]
    weaknesses: list[str]

    matching_required_skills: list[str]
    missing_required_skills: list[str]

    matching_preferred_skills: list[str]
    missing_preferred_skills: list[str]

    additional_skills: list[str]

    experience_education_reasoning: str

    score_breakdown: MatchScoreBreakdown

    recommendations: list[str]


# ============================================================
# 6. STRUCTURED LLM INITIALIZATION
# ============================================================

structured_llm = llm.with_structured_output(ResumeAnalysis)

job_skill_llm = llm.with_structured_output(JobReq)

skill_category_llm = llm.with_structured_output(Categories)

assess_llm = llm.with_structured_output(
    ExperienceEducationAssessment
)


# ============================================================
# 7. RESUME ANALYSIS PROMPT
# ============================================================

resume_prompt = PromptTemplate(
    template="""
    You are an expert AI Resume Analyzer.

    Analyze the candidate's resume against the job description.

    RESUME:
    {resume_text}

    JOB DESCRIPTION:
    {job_description}

    Instructions:

    1. Extract candidate information.
    2. Identify technical and non-technical skills.
    3. Identify education and experience.
    4. Identify strengths and weaknesses.
    5. Identify job-required skills not evidenced in the resume.
    6. Calculate a compatibility score between 0 and 100.
    7. Provide actionable recommendations.

    Important:
    - Do not invent qualifications or experience.
    - Base your analysis only on the provided information.
    - Do not treat an unmentioned skill as definitively absent.
    - Be objective and unbiased.

    """,
    input_variables=["resume_text", "job_description"]
)

chain = resume_prompt | structured_llm


# ============================================================
# 8. JOB SKILL EXTRACTION PROMPT
# ============================================================

job_skill_prompt = PromptTemplate(
    template="""
    You are an expert technical recruiter.

    Extract skills from the following job description.

    JOB DESCRIPTION:
    {job_description}

    Instructions:
    1. Extract explicitly required skills.
    2. Extract preferred or desirable skills separately.
    3. Include technical and non-technical skills.
    4. Do not invent skills.
    5. Avoid duplicate skills.

    """,
    input_variables=["job_description"]
)

job_skill_chain = job_skill_prompt | job_skill_llm


# ============================================================
# 9. SKILL CATEGORIZATION PROMPT
# ============================================================

skill_category_prompt = PromptTemplate(
    template="""
    You are an expert skill classification system.

    Classify the following skills into technical
    and non-technical categories.

    SKILLS:
    {skills}

    Rules:
    1. Do not invent new skills.
    2. Preserve the original skill names.
    3. Do not duplicate skills.
    4. Every skill must belong to the most appropriate category.

    """,
    input_variables=["skills"]
)

skill_chain = skill_category_prompt | skill_category_llm


# ============================================================
# 10. EXPERIENCE AND EDUCATION ASSESSMENT PROMPT
# ============================================================

assess_prompt = PromptTemplate(
    template="""
    You are an expert technical recruiter.

    Evaluate how relevant the candidate's education and
    experience are to the given job description.

    RESUME:
    {resume_text}

    JOB DESCRIPTION:
    {job_description}

    Evaluate using the following guidelines:

    90-100: Highly relevant education and substantial relevant experience.
    70-89: Relevant education and/or good practical experience.
    50-69: Partially relevant education or limited practical experience.
    30-49: Weak relevance to the job.
    0-29: No meaningful evidence of relevant education or experience.

    Important:
    - Consider projects as practical experience, but distinguish them from employment.
    - Do not invent qualifications or experience.
    - Do not penalize freshers simply for having no employment history.
    - Use only evidence available in the resume.
    - Explain your assessment.

    """,
    input_variables=["resume_text", "job_description"]
)

assess_chain = assess_prompt | assess_llm


# ============================================================
# 11. PDF TEXT EXTRACTION
# ============================================================

def extract_resume_text(uploaded_file):

    temp_path = None

    try:

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as temp_file:

            temp_file.write(uploaded_file.getvalue())
            temp_path = temp_file.name

        loader = PyPDFLoader(temp_path)

        docs = loader.load()

        resume_text = "\n".join(
            doc.page_content for doc in docs
        )

        if not resume_text.strip():
            raise ValueError(
                "No readable text found in the PDF."
            )

        return resume_text

    finally:

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


# ============================================================
# 12. SKILL NORMALIZATION
# ============================================================

def normalize_skill(skill):

    return skill.strip().lower()


# ============================================================
# 13. SKILL MATCHING
# ============================================================

def match_skills(
    candidate_skills,
    required_skills,
    preferred_skills
):

    candidate = {}

    for s in candidate_skills:
        candidate[normalize_skill(s)] = s

    required = {}

    for s in required_skills:
        required[normalize_skill(s)] = s

    prefered = {}

    for s in preferred_skills:
        prefered[normalize_skill(s)] = s

    matching_required = [
        required[key]
        for key in required
        if key in candidate
    ]

    missing_required = [
        required[key]
        for key in required
        if key not in candidate
    ]

    matching_preferred = [
        prefered[key]
        for key in prefered
        if key in candidate
    ]

    missing_preferred = [
        prefered[key]
        for key in prefered
        if key not in candidate
    ]

    job_skills = set(required) | set(prefered)

    additional_skills = [
        candidate[key]
        for key in candidate
        if key not in job_skills
    ]

    return {
        "matching_required": matching_required,
        "missing_required": missing_required,
        "matching_preferred": matching_preferred,
        "missing_preferred": missing_preferred,
        "additional_skills": additional_skills
    }


# ============================================================
# 14. FINAL SCORE CALCULATION
# ============================================================

def calc_final_score(skill_results, assess):

    total_required = (
        len(skill_results["missing_required"])
        + len(skill_results["matching_required"])
    )

    matched_required = len(
        skill_results["matching_required"]
    )

    required_score = (
        matched_required / total_required * 100
        if total_required > 0 else None
    )

    total_preferred = (
        len(skill_results["matching_preferred"])
        + len(skill_results["missing_preferred"])
    )

    matched_preferred = len(
        skill_results["matching_preferred"]
    )

    preferred_score = (
        matched_preferred / total_preferred * 100
        if total_preferred > 0 else None
    )

    relevance_score = assess.relevance_score

    # Preserve the original 60/20/20 weighting.
    # Normalize weights if one skill category is unavailable.

    weighted_score = 0
    total_weight = 0

    if required_score is not None:

        weighted_score += required_score * 0.60
        total_weight += 0.60

    if preferred_score is not None:

        weighted_score += preferred_score * 0.20
        total_weight += 0.20

    weighted_score += relevance_score * 0.20
    total_weight += 0.20

    final_score = round(
        weighted_score / total_weight
    )

    return {

        "required_skill_score": (
            round(required_score, 2)
            if required_score is not None else None
        ),

        "preferred_skill_score": (
            round(preferred_score, 2)
            if preferred_score is not None else None
        ),

        "experience_education_score": relevance_score,

        "final_match_score": final_score
    }


# ============================================================
# 15. COMPLETE BACKEND PIPELINE
# ============================================================

def run_backend_analysis(uploaded_file, job_description):

    # Step 1: Extract resume text

    resume_text = extract_resume_text(uploaded_file)

    # Step 2: Analyze resume

    result = chain.invoke({

        "resume_text": resume_text,

        "job_description": job_description

    })

    # Step 3: Extract job requirements

    job_requirements = job_skill_chain.invoke({

        "job_description": job_description

    })

    # Step 4: Categorize candidate skills

    candidate_categories = skill_chain.invoke({

        "skills": ", ".join(result.skills)

    })

    # Step 5: Categorize job skills

    job_categories = skill_chain.invoke({

        "skills": ", ".join(
            job_requirements.req_skills
            + job_requirements.prefered_skills
        )

    })

    # Step 6: Combine candidate skills

    candidate_skills = (
        candidate_categories.tech_skills
        + candidate_categories.non_tech_skills
    )

    required_skills = job_requirements.req_skills

    preferred_skills = job_requirements.prefered_skills

    # Step 7: Match skills

    skill_results = match_skills(
        candidate_skills,
        required_skills,
        preferred_skills
    )

    # Step 8: Assess experience and education

    assess = assess_chain.invoke({

        "resume_text": resume_text,

        "job_description": job_description

    })

    # Step 9: Calculate final score

    match_results = calc_final_score(
        skill_results,
        assess
    )

    # Step 10: Create score breakdown

    score_breakdown = MatchScoreBreakdown(

        required_skill_score=match_results[
            "required_skill_score"
        ],

        preferred_skill_score=match_results[
            "preferred_skill_score"
        ],

        experience_education_score=match_results[
            "experience_education_score"
        ],

        final_match_score=match_results[
            "final_match_score"
        ]
    )

    # Step 11: Generate final report

    final_report = FinalResumeReport(

        candidate_name=result.candidate_name,

        skills=result.skills,

        education=result.education,

        experience=result.experience,

        strengths=result.strengths,

        weaknesses=result.weaknesses,

        matching_required_skills=skill_results[
            "matching_required"
        ],

        missing_required_skills=skill_results[
            "missing_required"
        ],

        matching_preferred_skills=skill_results[
            "matching_preferred"
        ],

        missing_preferred_skills=skill_results[
            "missing_preferred"
        ],

        additional_skills=skill_results[
            "additional_skills"
        ],

        experience_education_reasoning=assess.reasoning,

        score_breakdown=score_breakdown,

        recommendations=result.recommendations

    )

    return final_report


# ============================================================
# 16. STREAMLIT HEADER
# ============================================================

st.markdown(
    '<div class="main-title">📄 AI Resume Analyzer</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Intelligent Resume Screening and Job Compatibility Analysis'
    '</div>',
    unsafe_allow_html=True
)

st.write("")

st.divider()


# ============================================================
# 17. SIDEBAR
# ============================================================

with st.sidebar:

    st.title("📄 AI Resume Analyzer")

    st.write(
        "Analyze your resume against job requirements "
        "using LangChain and Groq."
    )

    st.divider()

    st.subheader("How it works")

    st.markdown("""
    1. Upload your resume.
    2. Paste the job description.
    3. Click Analyze Resume.
    4. View your compatibility report.
    """)

    st.divider()

    st.caption("Powered by LangChain + Groq + Streamlit")


# ============================================================
# 18. INPUT SECTION
# ============================================================

st.header("Upload Your Resume")

col1, col2 = st.columns(2)

with col1:

    uploaded_file = st.file_uploader(
        "Choose your resume (PDF)",
        type=["pdf"]
    )

with col2:

    st.info(
        "Upload a text-based PDF resume. "
        "Scanned PDFs may require OCR."
    )

st.write("")

st.header("Job Description")

job_description = st.text_area(

    "Paste the complete job description",

    height=220,

    placeholder=(
        "Paste the job description here...\n\n"
        "Example:\n"
        "We are looking for an AI/ML Engineer.\n"
        "Required Skills: Python, ML, DL, TensorFlow..."
    )

)

st.write("")

analyze_button = st.button(
    "🚀 Analyze Resume",
    type="primary",
    use_container_width=True
)


# ============================================================
# 19. SKILL DISPLAY FUNCTION
# ============================================================

def display_skill_list(skills, background):

    if not skills:

        st.caption("No skills identified.")

        return

    html = ""

    for skill in skills:

        html += (
            f'<span class="skill" '
            f'style="background-color:{background};">'
            f'{skill}'
            f'</span>'
        )

    st.markdown(
        html,
        unsafe_allow_html=True
    )


# ============================================================
# 20. SCORE GAUGE
# ============================================================

def display_score_chart(score):

    fig = go.Figure(

        go.Indicator(

            mode="gauge+number",

            value=score,

            number={
                "suffix": "/100",
                "font": {"size": 40}
            },

            gauge={

                "axis": {
                    "range": [0, 100]
                },

                "bar": {
                    "color": "#2563eb"
                },

                "steps": [

                    {
                        "range": [0, 40],
                        "color": "#fee2e2"
                    },

                    {
                        "range": [40, 70],
                        "color": "#fef3c7"
                    },

                    {
                        "range": [70, 100],
                        "color": "#dcfce7"
                    }

                ]

            }

        )

    )

    fig.update_layout(
        height=270,
        margin=dict(l=20, r=20, t=30, b=10)
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ============================================================
# 21. DISPLAY FINAL REPORT
# ============================================================

def display_report(report):

    st.divider()

    st.header("📊 Resume Analysis Report")

    # Candidate information

    st.subheader("Candidate Profile")

    st.success(
        f"Candidate Name: {report.candidate_name}"
    )

    # Score section

    st.divider()

    st.subheader("🎯 Compatibility Score")

    col1, col2 = st.columns([1, 1])

    with col1:

        display_score_chart(
            report.score_breakdown.final_match_score
        )

    with col2:

        st.markdown("### Score Breakdown")

        breakdown = report.score_breakdown

        if breakdown.required_skill_score is not None:

            st.metric(
                "Required Skills",
                f"{breakdown.required_skill_score}%"
            )

        else:

            st.metric(
                "Required Skills",
                "N/A"
            )

        if breakdown.preferred_skill_score is not None:

            st.metric(
                "Preferred Skills",
                f"{breakdown.preferred_skill_score}%"
            )

        else:

            st.metric(
                "Preferred Skills",
                "N/A"
            )

        st.metric(
            "Experience & Education",
            f"{breakdown.experience_education_score}/100"
        )

        st.metric(
            "Final Match Score",
            f"{breakdown.final_match_score}/100"
        )

    # Skills section

    st.divider()

    st.header("💡 Skills Analysis")

    st.subheader("All Identified Skills")

    display_skill_list(
        report.skills,
        "#dbeafe"
    )

    st.subheader("Additional Skills")

    display_skill_list(
        report.additional_skills,
        "#e0e7ff"
    )

    # Required skills

    st.divider()

    st.subheader("Required Skills Matching")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("#### ✅ Matched Skills")

        display_skill_list(
            report.matching_required_skills,
            "#dcfce7"
        )

    with col2:

        st.markdown("#### ❌ Missing Skills")

        display_skill_list(
            report.missing_required_skills,
            "#fee2e2"
        )

    # Preferred skills

    st.subheader("Preferred Skills Matching")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("#### ✅ Matched Skills")

        display_skill_list(
            report.matching_preferred_skills,
            "#dcfce7"
        )

    with col2:

        st.markdown("#### ❌ Missing Skills")

        display_skill_list(
            report.missing_preferred_skills,
            "#fee2e2"
        )

    # Education and experience

    st.divider()

    st.header("🎓 Education & Experience")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Education")

        for education in report.education:

            st.markdown(f"- {education}")

    with col2:

        st.subheader("Experience")

        st.write(report.experience)

    st.markdown("**Experience & Education Assessment**")

    st.info(
        report.experience_education_reasoning
    )

    # Strengths and weaknesses

    st.divider()

    st.header("📌 Candidate Assessment")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Strengths")

        for strength in report.strengths:

            st.markdown(f"✅ {strength}")

    with col2:

        st.subheader("Areas of Improvement")

        for weakness in report.weaknesses:

            st.markdown(f"⚠️ {weakness}")

    # Recommendations

    st.divider()

    st.header("🎯 Recommendations")

    for index, recommendation in enumerate(
        report.recommendations,
        start=1
    ):

        st.markdown(
            f"**{index}.** {recommendation}"
        )

    # Download JSON

    st.divider()

    st.subheader("Download Your Report")

    st.download_button(

        label="📥 Download Analysis Report (JSON)",

        data=report.model_dump_json(indent=4),

        file_name="resume_analysis_report.json",

        mime="application/json",

        use_container_width=True

    )


# ============================================================
# 22. ANALYZE BUTTON LOGIC
# ============================================================

if analyze_button:

    if uploaded_file is None:

        st.warning(
            "Please upload your resume first."
        )

    elif not job_description.strip():

        st.warning(
            "Please enter a job description."
        )

    else:

        try:

            with st.spinner(
                "Extracting resume and analyzing job requirements..."
            ):

                final_report = run_backend_analysis(
                    uploaded_file,
                    job_description
                )

            st.success(
                "Resume analysis completed successfully!"
            )

            display_report(final_report)

        except Exception as e:

            st.error(
                f"An error occurred: {str(e)}"
            )

            st.exception(e)
