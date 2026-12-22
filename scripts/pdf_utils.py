"""In-memory PDF builder used by sample seeding and tests (ReportLab, BSD)."""

import io
import textwrap

from reportlab.lib.pagesizes import LETTER
from reportlab.pdfgen import canvas


def build_pdf(pages: list[str]) -> bytes:
    """Create a simple text PDF from one string per page and return its bytes."""
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=LETTER)
    _, height = LETTER
    left, top, bottom = 50, height - 55, 55
    line_height, max_chars = 14, 95

    for page_text in pages:
        pdf.setFont("Helvetica", 11)
        y = top
        for raw_line in page_text.splitlines():
            for line in textwrap.wrap(raw_line, width=max_chars) or [""]:
                if y < bottom:
                    pdf.showPage()
                    pdf.setFont("Helvetica", 11)
                    y = top
                pdf.drawString(left, y, line)
                y -= line_height
        pdf.showPage()

    pdf.save()
    return buffer.getvalue()
