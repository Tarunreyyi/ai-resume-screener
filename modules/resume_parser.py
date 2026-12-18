# modules/resume_parser.py

import PyPDF2

NO_READABLE_TEXT_MESSAGE = (
    "No readable text could be extracted from the uploaded PDF. "
    "It may be empty or a scanned image."
)


def extract_text_from_pdf(uploaded_file) -> str:
    """
    Extract lowercase text from an uploaded PDF resume.
    Safely skips pages where extract_text() returns None or whitespace,
    and returns a clear message if no readable text is found.
    """
    pdf_reader = PyPDF2.PdfReader(uploaded_file)
    extracted_pages = []

    for page in pdf_reader.pages:
        page_text = page.extract_text()
        if page_text:
            cleaned = page_text.strip()
            if cleaned:
                extracted_pages.append(cleaned)

    full_text = "\n".join(extracted_pages).strip()
    if not full_text:
        return NO_READABLE_TEXT_MESSAGE

    return full_text.lower()


def has_readable_text(extracted_text: str) -> bool:
    """Return True if extracted_text contains actual resume text."""
    return bool(extracted_text and extracted_text.strip() and extracted_text != NO_READABLE_TEXT_MESSAGE)
