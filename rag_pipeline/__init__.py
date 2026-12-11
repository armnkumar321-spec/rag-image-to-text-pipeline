"""Image-to-Text RAG pipeline.

Implemented so far:
    Step 1 - Input data   (scanned PDF / page images)
    Step 2 - Load & Extract (OCR, page number kept)
    Step 3 - Clean        (whitespace, header/footer, page numbers, duplicates, normalization)
"""

__version__ = "0.1.0"
