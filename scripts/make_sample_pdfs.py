"""Generate sample resume + job-description PDFs for testing (PyMuPDF)."""

from __future__ import annotations

import sys
from pathlib import Path

import pymupdf

RESUME_LINES = [
    ("Priya Sharma", 18, True),
    ("Bengaluru, India | priya.sharma@email.com | +91 98765 43210 | linkedin.com/in/priyasharma", 9, False),
    ("", 9, False),
    ("SUMMARY", 12, True),
    ("Senior backend engineer with 6 years of experience building high-volume "
     "Python services, data pipelines and cloud infrastructure. Led a team of 4 "
     "and shipped systems serving 12M requests/day.", 10, False),
    ("", 9, False),
    ("SKILLS", 12, True),
    ("Python, FastAPI, Django, PostgreSQL, Redis, Kafka, Docker, Kubernetes, "
     "AWS, Terraform, Celery, Elasticsearch, Git, CI/CD, Prometheus, Grafana", 10, False),
    ("", 9, False),
    ("EXPERIENCE", 12, True),
    ("Senior Backend Engineer — Nexloop Technologies, Bengaluru (Mar 2022 – Present)", 11, True),
    ("• Architected a FastAPI order-processing platform handling 12M requests/day, "
     "cutting p95 latency from 820ms to 140ms.", 10, False),
    ("• Designed a Kafka-based event pipeline replacing nightly batch jobs, reducing "
     "data freshness lag from 24h to under 45 seconds.", 10, False),
    ("• Introduced Redis caching and query tuning in PostgreSQL, lowering database "
     "load by 38% and saving ~$4.2k/month on RDS.", 10, False),
    ("• Mentored 4 engineers; ran design reviews and on-call rotations.", 10, False),
    ("", 9, False),
    ("Backend Engineer — Cloudscale Systems, Noida (Jul 2019 – Feb 2022)", 11, True),
    ("• Built Django REST APIs for a B2B SaaS billing product used by 200+ business clients.", 10, False),
    ("• Containerised 12 microservices with Docker and migrated deployments to "
     "Kubernetes, improving deploy frequency from weekly to daily.", 10, False),
    ("• Wrote Celery workers processing 3M+ scheduled tasks/month with 99.7% success rate.", 10, False),
    ("• Set up CI/CD pipelines with GitHub Actions and Terraform, cutting release "
     "lead time by 60%.", 10, False),
    ("", 9, False),
    ("PROJECTS", 12, True),
    ("• Open-source contributor, FastAPI middleware for rate limiting (700+ GitHub stars).", 10, False),
    ("• Personal project: RAG-based document Q&A using pgvector and sentence transformers.", 10, False),
    ("", 9, False),
    ("EDUCATION", 12, True),
    ("B.Tech, Computer Science — Delhi Institute of Technology, 2019 (CGPA 8.7/10)", 10, False),
    ("", 9, False),
    ("CERTIFICATIONS", 12, True),
    ("• AWS Certified Solutions Architect – Associate (2023)", 10, False),
    ("• Certified Kubernetes Application Developer (CKAD, 2022)", 10, False),
]

JD_LINES = [
    ("Senior Backend Engineer (Python) — Horizon Pay", 16, True),
    ("Location: Bengaluru (Hybrid) | Experience: 5+ years", 10, False),
    ("", 9, False),
    ("ABOUT THE ROLE", 12, True),
    ("Horizon Pay is building the next generation of real-time payments "
     "infrastructure. You will own core services, raise the bar on reliability, "
     "and mentor engineers across the payments platform.", 10, False),
    ("", 9, False),
    ("RESPONSIBILITIES", 12, True),
    ("• Design, build and operate high-throughput microservices in Python.", 10, False),
    ("• Own latency, correctness and observability of payment flows.", 10, False),
    ("• Partner with product and risk teams on new payment features.", 10, False),
    ("• Mentor mid-level engineers and lead design reviews.", 10, False),
    ("", 9, False),
    ("REQUIRED SKILLS", 12, True),
    ("• 5+ years of professional software engineering experience", 10, False),
    ("• Strong Python (5+ years) and production experience with FastAPI or Django", 10, False),
    ("• PostgreSQL: schema design, query tuning, indexing", 10, False),
    ("• Docker and Kubernetes in production", 10, False),
    ("• AWS (EC2, RDS, S3, IAM) and infrastructure-as-code (Terraform)", 10, False),
    ("• Event-driven systems with Kafka or RabbitMQ", 10, False),
    ("• Strong grasp of REST API design, testing and CI/CD", 10, False),
    ("", 9, False),
    ("PREFERRED SKILLS", 12, True),
    ("• Experience with GraphQL", 10, False),
    ("• Python async performance tuning / profiling (py-spy)", 10, False),
    ("• Fintech or payments domain exposure", 10, False),
    ("• Elasticsearch and Redis at scale", 10, False),
    ("• Experience with gRPC and Protocol Buffers", 10, False),
    ("", 9, False),
    ("EDUCATION", 12, True),
    ("Bachelor's degree in Computer Science or equivalent practical experience.", 10, False),
]


def write_pdf(path: Path, lines: list[tuple[str, int, bool]]) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    y = 56.0
    for text, size, bold in lines:
        if not text:
            y += 6
            continue
        if y > 790:
            page = doc.new_page(width=595, height=842)
            y = 56.0
        font = "hebo" if bold else "helv"
        # simple wrap
        words = text.split()
        cur = ""
        for w in words:
            trial = (cur + " " + w).strip()
            if pymupdf.get_text_length(trial, fontname=font, fontsize=size) <= 495:
                cur = trial
            else:
                page.insert_text((50, y), cur, fontname=font, fontsize=size)
                y += size + 4
                cur = w
        if cur:
            page.insert_text((50, y), cur, fontname=font, fontsize=size)
            y += size + 5
        y += 2
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(path))
    doc.close()


def main() -> int:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("samples")
    write_pdf(out / "resume.pdf", RESUME_LINES)
    write_pdf(out / "job_description.pdf", JD_LINES)
    print(f"Wrote {out / 'resume.pdf'} and {out / 'job_description.pdf'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
