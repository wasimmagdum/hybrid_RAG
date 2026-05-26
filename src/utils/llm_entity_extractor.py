"""LLM-driven entity extraction using Gemini structured output.

Uses `with_structured_output` to get typed Pydantic objects directly from the
LLM — no JSON parsing, no regex, no null-guard hacks.
"""

import logging
from typing import List, Optional

from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama

from src.models.entities import (
    Skill, Education, WorkExperience, Project, Certification, Award, Language,
    SkillCategory, ProficiencyLevel, SeniorityLevel,
)
from config.settings import get_settings

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
#  LLM-facing extraction schema (simple types → Gemini schema-compatible)
# ─────────────────────────────────────────────────────────────────────────────

class SkillEntity(BaseModel):
    name: str = Field(description="Skill name, e.g. Python, AWS, React")
    category: str = Field(
        default="technical",
        description="One of: language, framework, tool, cloud, domain, technical, soft",
    )
    proficiency: Optional[str] = Field(
        default=None,
        description="One of: beginner, intermediate, advanced, expert — or null",
    )
    years_experience: Optional[float] = Field(
        default=None, description="Years using this skill, if stated"
    )


class WorkEntity(BaseModel):
    company: str = Field(description="Employer / organisation name")
    role: str = Field(description="Job title / position")
    location: Optional[str] = Field(default=None)
    start_date: Optional[str] = Field(
        default=None, description="Start date, e.g. 'May 2021', '2021-06'"
    )
    end_date: Optional[str] = Field(
        default=None,
        description="End date or 'Present' if still working there",
    )
    is_current: bool = Field(default=False)
    is_internship: bool = Field(default=False)
    is_volunteer: bool = Field(default=False)
    employment_type: Optional[str] = Field(
        default=None,
        description="Full-time / Part-time / Contract / Intern / Volunteer",
    )
    seniority: Optional[str] = Field(
        default=None,
        description="One of: intern, junior, mid, senior, lead, principal",
    )
    responsibilities: List[str] = Field(default_factory=list)
    achievements: List[str] = Field(default_factory=list)
    technologies: List[str] = Field(
        default_factory=list,
        description="Tools / languages / frameworks used in this role",
    )


class EducationEntity(BaseModel):
    degree: str = Field(description="Degree name, e.g. B.E., M.Tech, MBA")
    field: Optional[str] = Field(
        default=None, description="Field / major, e.g. Computer Science"
    )
    university: str = Field(description="Institution name")
    location: Optional[str] = Field(default=None)
    start_date: Optional[str] = Field(default=None)
    end_date: Optional[str] = Field(default=None)
    graduation_year: Optional[int] = Field(
        default=None, description="4-digit graduation year, e.g. 2022"
    )
    gpa: Optional[float] = Field(default=None)
    honors: Optional[str] = Field(
        default=None, description="e.g. First Class, Distinction, Cum Laude"
    )
    is_current: bool = Field(default=False)


class ProjectEntity(BaseModel):
    name: str
    description: Optional[str] = None
    technologies: List[str] = Field(default_factory=list)
    duration: Optional[str] = None
    role: Optional[str] = None
    url: Optional[str] = None


class CertificationEntity(BaseModel):
    name: str
    issuer: Optional[str] = None
    issue_date: Optional[str] = None
    expiry_date: Optional[str] = None
    credential_id: Optional[str] = None


class AwardEntity(BaseModel):
    name: str
    issuer: Optional[str] = None
    date: Optional[str] = None
    description: Optional[str] = None


class LanguageEntity(BaseModel):
    name: str = Field(description="Spoken language, e.g. English, Hindi, French")
    proficiency: Optional[str] = Field(
        default=None,
        description="native / fluent / conversational / basic",
    )


class ResumeEntities(BaseModel):
    """Top-level extraction schema returned by the LLM."""

    name: str = Field(description="Candidate full name (required)")
    title: Optional[str] = Field(
        default=None, description="Professional headline / current title"
    )
    email: Optional[str] = None
    phone: Optional[str] = None
    location: Optional[str] = Field(default=None, description="City / state / country")
    linkedin: Optional[str] = None
    github: Optional[str] = None
    date_of_birth: Optional[str] = Field(default=None, description="DD/MM/YYYY if present")
    summary: Optional[str] = Field(default=None, description="Professional summary paragraph")
    stated_years_experience: Optional[str] = Field(
        default=None,
        description="Total experience as stated, e.g. '4+ years', '10 years'",
    )
    skills: List[SkillEntity] = Field(default_factory=list)
    work_experience: List[WorkEntity] = Field(default_factory=list)
    education: List[EducationEntity] = Field(default_factory=list)
    projects: List[ProjectEntity] = Field(default_factory=list)
    certifications: List[CertificationEntity] = Field(default_factory=list)
    awards: List[AwardEntity] = Field(default_factory=list)
    languages: List[LanguageEntity] = Field(
        default_factory=list,
        description="Spoken / written languages (NOT programming languages)",
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Extraction prompt
# ─────────────────────────────────────────────────────────────────────────────

EXTRACTION_PROMPT = """You are an expert HR analyst. Extract ALL information from the resume below.

=== RULES ===
1. Name is REQUIRED — never return null for name.
2. For work experience, create a SEPARATE entry per company/role.
   Set is_current=true when end_date is "Present"/"Current"/"Now".
   Set is_internship=true when role title contains "Intern".
   Infer seniority: intern->intern, junior/jr/associate->junior, senior/sr/staff->senior,
   lead/principal/director/head->lead or principal, else->mid.
3. For education, extract graduation_year as a 4-digit integer (e.g. 2022).
4. Skills: categorise as language (Python/Java), framework (React/Django),
   tool (Docker/Git), cloud (AWS/GCP/Azure), domain (ML/FinTech), or technical.
5. Languages section = SPOKEN languages (English, Hindi, etc.), NOT programming languages.
6. Extract certifications, awards, and projects even if in minor sections.
7. Do NOT fabricate dates or numbers — use null when unknown.

=== RESUME TEXT ===
{resume_text}
"""

_PROMPT = ChatPromptTemplate.from_template(EXTRACTION_PROMPT)


# ─────────────────────────────────────────────────────────────────────────────
#  LLMEntityExtractor
# ─────────────────────────────────────────────────────────────────────────────

class LLMEntityExtractor:
    """Extract structured entities from resume text using LLM structured output."""

    def __init__(self):
        self.settings = get_settings()
        self._init_llm()
        logger.info("LLM Entity Extractor initialised (structured-output mode)")

    def _init_llm(self):
        provider = self.settings.llm_provider

        if provider == "openai":
            base_llm = ChatOpenAI(
                model=self.settings.model_name,
                temperature=0.1,
                api_key=self.settings.openai_api_key,
            )
        elif provider == "gemini":
            base_llm = ChatGoogleGenerativeAI(
                model=self.settings.model_name,
                temperature=0.1,
                google_api_key=self.settings.google_api_key,
            )
        else:  # ollama
            base_llm = ChatOllama(
                model=self.settings.model_name,
                temperature=0.1,
                base_url="http://localhost:11434",
            )

        try:
            self.structured_llm = (_PROMPT | base_llm.with_structured_output(ResumeEntities))
            self._base_llm = base_llm
            logger.info(f"Structured-output chain ready for provider: {provider}")
        except Exception as e:
            logger.warning(f"with_structured_output unavailable ({e}), will use fallback")
            self.structured_llm = None
            self._base_llm = base_llm

    # ── Public API ───────────────────────────────────────────────────────────

    def extract_entities(self, resume_text: str) -> ResumeEntities:
        """Run LLM extraction and return a typed ResumeEntities object."""
        logger.info("Running LLM entity extraction …")
        text = resume_text[:30_000]  # Gemini 2.0 Flash supports 1M context; be reasonable

        try:
            if self.structured_llm is not None:
                result: ResumeEntities = self.structured_llm.invoke({"resume_text": text})
            else:
                result = self._fallback_extract(text)

            logger.info(
                f"Extracted: name={result.name!r}  "
                f"skills={len(result.skills)}  "
                f"work={len(result.work_experience)}  "
                f"edu={len(result.education)}  "
                f"certs={len(result.certifications)}  "
                f"langs={len(result.languages)}"
            )
            return result

        except Exception as e:
            logger.error(f"Entity extraction failed: {e}", exc_info=True)
            return ResumeEntities(name="Unknown")

    def convert_to_models(self, entities: ResumeEntities) -> dict:
        """Map typed extraction objects → domain models. No dict.get() hacks needed."""

        # ── Skills ──────────────────────────────────────────────────────────
        skills = []
        for se in entities.skills:
            cat = SkillCategory.TECHNICAL
            try:
                cat = SkillCategory((se.category or "technical").lower())
            except ValueError:
                pass
            prof = None
            if se.proficiency:
                try:
                    prof = ProficiencyLevel(se.proficiency.lower())
                except ValueError:
                    pass
            skills.append(Skill(
                name=se.name, category=cat,
                proficiency=prof, years_experience=se.years_experience,
            ))

        # ── Education ────────────────────────────────────────────────────────
        education = [
            Education(
                degree=ee.degree, field=ee.field,
                university=ee.university, location=ee.location,
                start_date=ee.start_date, end_date=ee.end_date,
                graduation_year=ee.graduation_year, gpa=ee.gpa,
                honors=ee.honors, is_current=ee.is_current,
            )
            for ee in entities.education
        ]

        # ── Work Experience ──────────────────────────────────────────────────
        work_experience = []
        for we in entities.work_experience:
            is_current = we.is_current or (we.end_date or "").lower() in (
                "present", "current", "now"
            )
            snr = None
            if we.seniority:
                try:
                    snr = SeniorityLevel(we.seniority.lower())
                except ValueError:
                    pass
            exp = WorkExperience(
                company=we.company, role=we.role, location=we.location,
                start_date=we.start_date, end_date=we.end_date,
                is_current=is_current, is_internship=we.is_internship,
                is_volunteer=we.is_volunteer, employment_type=we.employment_type,
                seniority=snr, responsibilities=we.responsibilities,
                achievements=we.achievements, technologies=we.technologies,
            )
            exp.duration_months = exp.calculate_duration_months()
            if exp.duration_months and exp.duration_months > 240:
                logger.warning(f"Capping duration for {exp.company}: {exp.duration_months}m → 240m")
                exp.duration_months = 240
            work_experience.append(exp)

        # ── Projects, Certs, Awards, Languages ───────────────────────────────
        projects = [
            Project(name=pe.name, description=pe.description,
                    technologies=pe.technologies, duration=pe.duration,
                    role=pe.role, url=pe.url)
            for pe in entities.projects
        ]
        certifications = [
            Certification(name=ce.name, issuer=ce.issuer,
                          issue_date=ce.issue_date, expiry_date=ce.expiry_date,
                          credential_id=ce.credential_id)
            for ce in entities.certifications
        ]
        awards = [
            Award(name=ae.name, issuer=ae.issuer, date=ae.date, description=ae.description)
            for ae in entities.awards
        ]
        languages = [
            Language(name=le.name, proficiency=le.proficiency)
            for le in entities.languages
        ]

        return {
            "title":                   entities.title,
            "date_of_birth":           entities.date_of_birth,
            "stated_years_experience": entities.stated_years_experience,
            "summary":                 entities.summary,
            "skills":                  skills,
            "education":               education,
            "work_experience":         work_experience,
            "projects":                projects,
            "certifications":          certifications,
            "awards":                  awards,
            "languages":               languages,
        }

    # ── Plain-LLM fallback (Ollama / providers without structured output) ────

    def _fallback_extract(self, resume_text: str) -> ResumeEntities:
        from langchain_core.output_parsers import PydanticOutputParser
        parser = PydanticOutputParser(pydantic_object=ResumeEntities)
        prompt = ChatPromptTemplate.from_template(
            EXTRACTION_PROMPT + "\n\n{format_instructions}"
        )
        chain = prompt | self._base_llm | parser
        return chain.invoke({
            "resume_text": resume_text,
            "format_instructions": parser.get_format_instructions(),
        })
