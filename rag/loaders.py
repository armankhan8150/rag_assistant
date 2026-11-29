"""
Document loaders for PDF, DOCX, TXT/MD, and CSV files.
Each loader returns a list of dicts: {text, source, location, file_type}
"""

import os

import pandas as pd


def load_pdf(filepath: str) -> list[dict]:
    """Load a PDF file. Returns one dict per page."""
    from pypdf import PdfReader

    reader = PdfReader(filepath)
    source = os.path.basename(filepath)
    docs = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = text.strip()
        if text:
            docs.append({
                "text": text,
                "source": source,
                "location": f"page {page_num}",
                "file_type": "PDF",
            })
    return docs


def load_docx(filepath: str) -> list[dict]:
    """Load a DOCX file. Returns one dict per paragraph."""
    from docx import Document

    doc = Document(filepath)
    source = os.path.basename(filepath)
    docs = []
    para_num = 0
    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            para_num += 1
            docs.append({
                "text": text,
                "source": source,
                "location": f"paragraph {para_num}",
                "file_type": "DOCX",
            })
    return docs


def load_txt(filepath: str) -> list[dict]:
    """Load a TXT or MD file. Returns the whole file as one doc."""
    source = os.path.basename(filepath)
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read().strip()
    if not text:
        return []
    return [{
        "text": text,
        "source": source,
        "location": "full document",
        "file_type": "TXT/MD",
    }]


def load_csv(filepath: str) -> list[dict]:
    """Load a CSV file. Returns one dict per row (all columns joined as text)."""
    source = os.path.basename(filepath)
    df = pd.read_csv(filepath)
    docs = []
    for row_num, (_, row) in enumerate(df.iterrows(), start=1):
        # Join all columns as "Column: Value" pairs
        parts = [f"{col}: {val}" for col, val in row.items() if str(val).strip()]
        text = " | ".join(parts)
        if text.strip():
            docs.append({
                "text": text,
                "source": source,
                "location": f"row {row_num}",
                "file_type": "CSV",
            })
    return docs


def load_file(filepath: str) -> list[dict]:
    """Dispatch to the right loader based on file extension."""
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".pdf":
        return load_pdf(filepath)
    elif ext == ".docx":
        return load_docx(filepath)
    elif ext in (".txt", ".md"):
        return load_txt(filepath)
    elif ext == ".csv":
        return load_csv(filepath)
    else:
        raise ValueError(f"Unsupported file type: {ext}")
