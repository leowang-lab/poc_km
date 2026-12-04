"""Generate the synthetic sample corpus: 2 PDF + 2 DOCX policies and 3 CSV tables.

All content is fictional ("Synthetic Bank") and exists only to exercise the pipeline.
The generated files are committed under data/, so you only need to run this if you
want to change the sample content:

    python scripts/build_sample_data.py
"""

from __future__ import annotations

import csv
import textwrap
from pathlib import Path

from docx import Document

ROOT = Path(__file__).resolve().parents[1]
DOC_DIR = ROOT / "data" / "documents"
CSV_DIR = ROOT / "data" / "structured"

BANNER = "SYNTHETIC DOCUMENT - fictional content for demonstration only."

# --------------------------------------------------------------------------- documents
# Each document: title, meta line, sections [(number, heading, [paragraphs])].

CDD_POLICY = {
    "file": "AML_Customer_Due_Diligence_Policy.pdf",
    "title": "Customer Due Diligence Policy",
    "meta": "Synthetic Bank | Version 3.2 | Effective 1 March 2026 | Owner: Financial Crime Compliance",
    "sections": [
        (1, "Purpose", [
            "This policy sets the minimum customer due diligence (CDD) standards that all business units "
            "must apply when establishing and maintaining customer relationships.",
        ]),
        (2, "Customer risk rating", [
            "Every customer is assigned a risk rating of Low, Medium or High at onboarding. The rating "
            "considers customer type, geography, products used, delivery channel and expected activity.",
            "Politically exposed persons (PEPs) are always rated High risk.",
        ]),
        (3, "Periodic review frequency", [
            "High risk customers must be reviewed at least every 12 months. Medium risk customers must be "
            "reviewed at least every 24 months. Low risk customers must be reviewed at least every 36 months.",
            "Each business unit must complete at least 98% of the High risk reviews due in a quarter by the "
            "end of that quarter. A review that is not completed by its due date is overdue and must be "
            "reported to Financial Crime Compliance.",
        ]),
        (4, "Enhanced due diligence", [
            "Enhanced due diligence is required for all High risk customers. It includes verification of "
            "source of wealth and source of funds, and senior management approval before a PEP relationship "
            "is established or continued.",
        ]),
        (5, "Large cash transactions", [
            "Cash transactions of HK$120,000 or more must be recorded in the large cash transaction log on "
            "the same business day.",
            "Advising customers to split transactions to avoid this threshold is prohibited and may "
            "constitute an offence. Suspected structuring must be escalated as a suspicious activity.",
        ]),
        (6, "Suspicious activity escalation", [
            "Staff must escalate suspected suspicious activity to the Money Laundering Reporting Officer "
            "(MLRO) within 1 business day of identification. The MLRO decides whether to file a suspicious "
            "transaction report within 5 business days of receiving the escalation.",
            "Staff must not disclose to the customer that an escalation or report has been made.",
        ]),
        (7, "Record keeping", [
            "CDD records must be retained for at least 5 years after the customer relationship ends.",
        ]),
    ],
}

COMPLAINTS = {
    "file": "Complaints_Handling_Procedure.pdf",
    "title": "Complaints Handling Procedure",
    "meta": "Synthetic Bank | Version 1.4 | Effective 1 April 2026 | Owner: Customer Experience",
    "sections": [
        (1, "Purpose", [
            "This procedure describes how staff record, acknowledge, resolve and escalate customer complaints.",
        ]),
        (2, "Recording", [
            "Every complaint must be recorded in the complaints system on the day it is received, whether it "
            "is made in branch, by phone, by email or through the mobile app. Only the personal data needed "
            "to handle the complaint may be recorded.",
        ]),
        (3, "Acknowledgement", [
            "The customer must receive a written acknowledgement within 2 business days of the complaint "
            "being received.",
        ]),
        (4, "Resolution", [
            "A final response must be issued within 30 calendar days of receipt. Each product team must "
            "resolve at least 90% of its complaints within 30 calendar days in every quarter.",
            "If a final response cannot be issued within 30 calendar days, the customer must be told the "
            "reason for the delay and the expected response date.",
        ]),
        (5, "Escalation", [
            "Complaints that remain unresolved after 30 calendar days, or where the customer is dissatisfied "
            "with the final response, are escalated to the Complaints Review Panel. The final response must "
            "inform the customer of their right to refer the complaint to the external dispute resolution "
            "scheme.",
        ]),
    ],
}

CONTROL_STANDARD = {
    "file": "Control_Testing_Standard.docx",
    "title": "Control Testing Standard",
    "meta": "Synthetic Bank | Version 2.0 | Effective 1 January 2026 | Owner: Operational Risk",
    "sections": [
        (1, "Purpose", [
            "This standard defines how first-line control owners schedule, perform and report control "
            "reviews, and how the second line monitors completion.",
        ]),
        (2, "Definitions", [
            "Control review completion rate means the number of control reviews completed in a quarter "
            "divided by the number of control reviews scheduled for that quarter, expressed as a percentage.",
            "An overdue review is a scheduled control review that is not completed within 30 calendar days "
            "after its due date.",
        ]),
        (3, "Targets", [
            "Each business unit must achieve a control review completion rate of at least 95% in every quarter.",
            "A business unit with a completion rate below 90% in a quarter must be escalated to the "
            "Operational Risk Committee within 10 business days of quarter end, together with a remediation plan.",
        ]),
        (4, "Roles", [
            "Control owners perform and evidence the reviews. Operational Risk independently re-performs a "
            "sample of at least 10% of completed reviews each quarter.",
        ]),
        (5, "Reporting", [
            "Completion rates and overdue reviews are reported quarterly to the Operational Risk Committee.",
        ]),
    ],
    "table": [
        ["Metric", "Target", "Escalation trigger"],
        ["Control review completion rate", "At least 95% per quarter", "Below 90% in a quarter"],
        ["Overdue reviews", "None older than 30 days", "Any review overdue by more than 60 days"],
    ],
}

OUTSOURCING = {
    "file": "Outsourcing_Policy.docx",
    "title": "Outsourcing Policy",
    "meta": "Synthetic Bank | Version 1.1 | Effective 1 July 2026 | Owner: Third-Party Risk",
    "sections": [
        (1, "Purpose", [
            "This policy sets the approval and oversight requirements for arrangements where a service "
            "provider performs an activity on behalf of the bank.",
        ]),
        (2, "Material outsourcing approval", [
            "A material outsourcing arrangement must be approved by the Board Risk Committee before the "
            "contract is signed. The business sponsor must submit a risk assessment and an exit plan with "
            "the approval request.",
        ]),
        (3, "Due diligence", [
            "Before approval, Third-Party Risk assesses the provider's financial soundness, information "
            "security, business continuity and use of subcontractors. Material providers are reassessed at "
            "least every 24 months.",
        ]),
        (4, "Data location", [
            "Storing or processing customer data outside Hong Kong requires prior approval from the Data "
            "Protection Officer.",
        ]),
        (5, "Exit planning", [
            "The exit plan for each material outsourcing arrangement must be tested at least every 24 months.",
        ]),
    ],
}

# --------------------------------------------------------------------------- tables

CONTROL_REVIEWS = [
    ("quarter", "business_unit", "reviews_scheduled", "reviews_completed", "overdue_reviews"),
    ("2026-Q1", "Retail Banking", 120, 117, 1),
    ("2026-Q1", "Wealth Management", 80, 74, 4),
    ("2026-Q1", "Corporate Banking", 95, 93, 1),
    ("2026-Q1", "Operations", 140, 131, 6),
    ("2026-Q2", "Retail Banking", 125, 121, 2),
    ("2026-Q2", "Wealth Management", 82, 79, 2),
    ("2026-Q2", "Corporate Banking", 96, 90, 4),
    ("2026-Q2", "Operations", 138, 121, 11),
    ("2026-Q3", "Retail Banking", 128, 125, 1),
    ("2026-Q3", "Wealth Management", 84, 80, 3),
    ("2026-Q3", "Corporate Banking", 98, 96, 1),
    ("2026-Q3", "Operations", 142, 125, 12),
]

COMPLAINTS_TABLE = [
    ("quarter", "product", "complaints_received", "resolved_within_30_days", "escalated"),
    ("2026-Q1", "Credit Cards", 210, 195, 6),
    ("2026-Q1", "Mortgages", 64, 60, 2),
    ("2026-Q1", "Deposits", 88, 85, 1),
    ("2026-Q1", "Insurance", 41, 33, 4),
    ("2026-Q2", "Credit Cards", 225, 207, 7),
    ("2026-Q2", "Mortgages", 70, 61, 3),
    ("2026-Q2", "Deposits", 92, 90, 1),
    ("2026-Q2", "Insurance", 45, 38, 5),
    ("2026-Q3", "Credit Cards", 240, 221, 9),
    ("2026-Q3", "Mortgages", 73, 62, 4),
    ("2026-Q3", "Deposits", 90, 88, 0),
    ("2026-Q3", "Insurance", 52, 43, 6),
]

CDD_REVIEWS = [
    ("quarter", "risk_rating", "reviews_due", "reviews_completed"),
    ("2026-Q1", "High", 310, 305),
    ("2026-Q1", "Medium", 820, 790),
    ("2026-Q1", "Low", 1500, 1420),
    ("2026-Q2", "High", 330, 321),
    ("2026-Q2", "Medium", 840, 800),
    ("2026-Q2", "Low", 1520, 1450),
    ("2026-Q3", "High", 342, 330),
    ("2026-Q3", "Medium", 860, 829),
    ("2026-Q3", "Low", 1490, 1433),
]


# --------------------------------------------------------------------------- minimal PDF writer
# Avoids a reportlab dependency: Helvetica text, A4 pages, simple line layout.


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def write_pdf(path: Path, spec: dict) -> None:
    lines: list[tuple[str, str]] = [("F2", spec["title"]), ("F1", spec["meta"]), ("F1", BANNER), ("F1", "")]
    for number, heading, paragraphs in spec["sections"]:
        lines.append(("F2", f"Section {number} - {heading}"))
        for para in paragraphs:
            lines.extend(("F1", line) for line in textwrap.wrap(para, width=92))
            lines.append(("F1", ""))

    per_page = 48
    pages = [lines[i : i + per_page] for i in range(0, len(lines), per_page)]

    objects: list[bytes] = []
    n_pages = len(pages)
    # Objects: 1 catalog, 2 pages, 3-4 fonts, then (content, page) pairs per page.
    page_ids = [6 + 2 * i for i in range(n_pages)]
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>".encode())
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>")
    for page_lines in pages:
        ops = ["BT", "14 TL", "56 790 Td"]
        for font, text in page_lines:
            size = 12 if font == "F2" else 10
            ops.append(f"/{font} {size} Tf ({_pdf_escape(text)}) Tj T*")
        ops.append("ET")
        stream = "\n".join(ops).encode("latin-1")
        content_id = len(objects) + 1
        objects.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
        objects.append(
            (
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
                f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {content_id} 0 R >>"
            ).encode()
        )

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{off:010d} 00000 n \n".encode() for off in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(bytes(out))


def write_docx(path: Path, spec: dict) -> None:
    doc = Document()
    doc.add_heading(spec["title"], level=0)
    doc.add_paragraph(spec["meta"])
    doc.add_paragraph(BANNER)
    for number, heading, paragraphs in spec["sections"]:
        doc.add_heading(f"{number} {heading}", level=1)
        for para in paragraphs:
            doc.add_paragraph(para)
    if spec.get("table"):
        rows = spec["table"]
        table = doc.add_table(rows=len(rows), cols=len(rows[0]))
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                table.cell(r, c).text = value
    # Fixed core properties keep the output byte-stable between runs.
    doc.core_properties.author = "Synthetic Bank"
    doc.save(str(path))


def write_csv(path: Path, rows: list[tuple]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(rows)


def main() -> None:
    DOC_DIR.mkdir(parents=True, exist_ok=True)
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    write_pdf(DOC_DIR / CDD_POLICY["file"], CDD_POLICY)
    write_pdf(DOC_DIR / COMPLAINTS["file"], COMPLAINTS)
    write_docx(DOC_DIR / CONTROL_STANDARD["file"], CONTROL_STANDARD)
    write_docx(DOC_DIR / OUTSOURCING["file"], OUTSOURCING)
    write_csv(CSV_DIR / "control_reviews.csv", CONTROL_REVIEWS)
    write_csv(CSV_DIR / "complaints.csv", COMPLAINTS_TABLE)
    write_csv(CSV_DIR / "cdd_reviews.csv", CDD_REVIEWS)
    print(f"Wrote sample documents to {DOC_DIR} and tables to {CSV_DIR}")


if __name__ == "__main__":
    main()
