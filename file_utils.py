"""
file_utils.py
-------------
Extracts plain text from uploaded .txt, .pdf, and .docx files so the
content can be fed into the ML pipeline the same way pasted text is.
"""

import os

ALLOWED_EXTENSIONS = {"txt", "pdf", "docx"}


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def extract_text(filepath: str) -> str:
    ext = filepath.rsplit(".", 1)[1].lower()

    if ext == "txt":
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()

    if ext == "pdf":
        from pypdf import PdfReader

        reader = PdfReader(filepath)
        text_parts = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(text_parts)

    if ext == "docx":
        import docx

        document = docx.Document(filepath)
        return "\n".join(p.text for p in document.paragraphs)

    raise ValueError(f"Unsupported file type: {ext}")
