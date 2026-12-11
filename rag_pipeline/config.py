"""Central configuration. Change values here, not inside the pipeline code."""

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Paths:
    data_dir: Path = PROJECT_ROOT / "data"
    output_dir: Path = PROJECT_ROOT / "output"


@dataclass(frozen=True)
class InputConfig:
    pdf_extensions: tuple = (".pdf",)
    image_extensions: tuple = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp")


@dataclass(frozen=True)
class OCRConfig:
    # "auto"  -> use the PDF's own text layer when it has one, OCR otherwise
    # "ocr"   -> always OCR (what the assignment asks for with scanned PDFs)
    mode: str = "ocr"
    dpi: int = 300                       # render resolution for PDF pages
    language: str = "eng"                # tesseract language code(s), e.g. "eng+hin"
    tesseract_config: str = "--oem 3 --psm 3"
    min_text_layer_chars: int = 50       # "auto" mode: fewer chars than this => treat as scanned
    min_image_width: int = 1500          # small images are upscaled before OCR
    low_confidence_warning: float = 60.0  # warn when mean word confidence is below this


@dataclass(frozen=True)
class CleanConfig:
    edge_lines: int = 3                  # how many top/bottom lines count as header/footer zone
    header_footer_min_ratio: float = 0.5  # line must repeat on >= 50% of pages
    header_footer_min_pages: int = 2     # ...and on at least this many pages
    fuzzy_threshold: float = 0.85        # similarity for "same" header line despite OCR noise
    min_duplicate_paragraph_chars: int = 40  # shorter paragraphs are never removed as duplicates


@dataclass(frozen=True)
class Settings:
    paths: Paths = field(default_factory=Paths)
    inputs: InputConfig = field(default_factory=InputConfig)
    ocr: OCRConfig = field(default_factory=OCRConfig)
    clean: CleanConfig = field(default_factory=CleanConfig)


SETTINGS = Settings()
