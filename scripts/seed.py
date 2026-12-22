"""Seed the VeriRAG knowledge base with sample PDF documents.

Usage:
    python -m scripts.seed            # add sample documents
    python -m scripts.seed --reset    # wipe documents/chunks first
"""

import argparse
import asyncio

from sqlalchemy import text

from app.db.session import SessionLocal, engine
from app.ingestion.pipeline import ingest_document
from scripts.pdf_utils import build_pdf


DOCUMENTS: list[dict] = [
    {
        "title": "VeriRAG Employee Handbook",
        "source": "data/employee_handbook.pdf",
        "access_role": "public",
        "pages": [
            (
                "VeriRAG Employee Handbook - Leave & Working Hours\n\n"
                "Annual leave: All full-time employees receive 24 days of paid annual "
                "leave per calendar year. Up to 5 unused annual leave days may be "
                "carried over to the first quarter of the following year.\n\n"
                "Sick leave: Employees receive 10 paid sick days per year. A medical "
                "certificate is required for absences longer than 3 consecutive days.\n\n"
                "Working hours: Standard working hours are 09:00 to 17:00, Monday to "
                "Friday, with a one-hour lunch break."
            ),
            (
                "VeriRAG Employee Handbook - Remote Work & Expenses\n\n"
                "Remote work: Employees may work remotely up to 3 days per week with "
                "manager approval. Remote work is not permitted during the first 90 "
                "days of employment.\n\n"
                "Equipment: The company provides a one-time home office allowance of "
                "600 USD for remote employees.\n\n"
                "Expenses: Travel expenses must be submitted within 30 days with "
                "receipts. Meals during business travel are reimbursed up to 50 USD "
                "per day."
            ),
            (
                "VeriRAG Employee Handbook - Code of Conduct & Security\n\n"
                "Security incidents: Employees must report suspected security "
                "incidents within 24 hours to security@verirag.example.\n\n"
                "Passwords: Passwords must be at least 14 characters long and rotated "
                "every 180 days. Multi-factor authentication is mandatory.\n\n"
                "Confidentiality: Confidential company information must never be "
                "shared on public forums or personal cloud storage."
            ),
        ],
    },
    {
        "title": "Confidential Compensation Review 2026",
        "source": "data/compensation_2026_hr.pdf",
        "access_role": "hr",
        "pages": [
            (
                "Confidential Compensation Review 2026 - Restricted HR Document\n\n"
                "Salary bands: Band A (Support) ranges from 38000 to 52000 USD. "
                "Band B (Engineering) ranges from 72000 to 118000 USD. Band C "
                "(Leadership) ranges from 125000 to 190000 USD.\n\n"
                "Bonuses: The annual performance bonus target is 12% of base salary "
                "for Band B and 20% for Band C.\n\n"
                "Equity: Senior engineers receive 4000 RSUs vesting over four years "
                "with a one-year cliff."
            )
        ],
    },
]


async def seed(reset: bool = False) -> None:
    if reset:
        async with SessionLocal() as session:
            async with session.begin():
                await session.execute(text("TRUNCATE TABLE documents RESTART IDENTITY CASCADE"))
        print("Reset: existing documents and chunks deleted.")

    async with SessionLocal() as session:
        for entry in DOCUMENTS:
            document_id = await ingest_document(
                session,
                build_pdf(entry["pages"]),
                title=entry["title"],
                source=entry["source"],
                access_role=entry["access_role"],
            )
            print(f"Ingested document {document_id}: {entry['title']} [{entry['access_role']}]")

    async with SessionLocal() as session:
        counts = (
            await session.execute(
                text(
                    "SELECT d.id, d.title, d.access_role, count(c.id) AS chunks "
                    "FROM documents d LEFT JOIN chunks c ON c.document_id = d.id "
                    "GROUP BY d.id ORDER BY d.id"
                )
            )
        ).all()
        print("\nKnowledge base:")
        for row in counts:
            print(f"  doc {row.id} | {row.chunks} chunks | {row.access_role} | {row.title}")

    await engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Seed sample documents into VeriRAG.")
    parser.add_argument("--reset", action="store_true", help="Delete existing documents first")
    args = parser.parse_args()
    asyncio.run(seed(reset=args.reset))
