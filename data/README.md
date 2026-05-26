# Sample Resume Data

This directory should contain PDF resumes for ingestion.

## Directory Structure

```
data/
├── raw_resumes/          # Place your PDF resumes here
│   ├── candidate_1.pdf
│   ├── candidate_2.pdf
│   └── ...
├── processed/            # Processed data (auto-generated)
└── sample_resumes/       # Sample test data (optional)
```

## Instructions

### 1. Add Resumes

Place 10-15 resume PDFs in the `raw_resumes/` folder.

**Supported Format:** PDF only

**Resume Quality Tips:**
- Well-structured resumes with clear sections work best
- Should include: Experience, Education, Skills sections
- Contact information at the top
- Standard resume formats (chronological, functional)

### 2. Run Ingestion

```bash
python -m src.ingestion.main --input data/raw_resumes
```

### 3. Check Results

After ingestion, you should see:
- Confirmation messages for each processed resume
- Statistics about chunks and graph nodes
- Any errors or warnings

## Creating Sample Resumes

If you don't have real resumes, you can create sample ones:

### Sample Resume Template

```
John Doe
Software Engineer
john.doe@email.com | (555) 123-4567 | linkedin.com/in/johndoe
San Francisco, CA

SUMMARY
Experienced software engineer with 5+ years in full-stack development,
specializing in React, Node.js, and AWS cloud infrastructure.

WORK EXPERIENCE

Senior Software Engineer | TechCorp Inc. | 2021 - Present
- Led development of microservices architecture using Node.js and Docker
- Implemented CI/CD pipelines reducing deployment time by 50%
- Mentored team of 3 junior developers

Software Engineer | StartupXYZ | 2019 - 2021
- Developed React-based web applications serving 100K+ users
- Integrated AWS services (Lambda, S3, DynamoDB)
- Collaborated with cross-functional teams using Agile methodologies

EDUCATION

Bachelor of Science in Computer Science | Stanford University | 2019
GPA: 3.8/4.0

SKILLS

Programming Languages: JavaScript, Python, TypeScript, Java
Frameworks: React, Node.js, Express, Django, Flask
Cloud & DevOps: AWS, Docker, Kubernetes, Jenkins, Terraform
Databases: PostgreSQL, MongoDB, Redis
Tools: Git, JIRA, VS Code

PROJECTS

E-commerce Platform
- Built scalable e-commerce platform using MERN stack
- Technologies: React, Node.js, MongoDB, AWS

CERTIFICATIONS

AWS Certified Solutions Architect | Amazon Web Services | 2022
```

Save this as a PDF and place it in `raw_resumes/`.

## Troubleshooting

### "No PDF files found"
- Make sure files have `.pdf` extension
- Check that files are directly in `raw_resumes/`, not in subfolders

### "Failed to parse PDF"
- Some PDFs may be scanned images rather than text
- Try re-saving the PDF or using OCR

### "Entity extraction issues"
- Well-structured resumes with clear sections work best
- Avoid resumes with complex layouts or graphics

## Notes

- The system works best with 10-15 resumes for POC
- Real candidate data should be anonymized/consented
- Processed data is cached in `processed/` folder
- Vector embeddings are stored in `storage/chroma_db/`
- Knowledge graph is stored in `storage/graph_db/`
