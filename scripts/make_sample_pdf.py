"""Create data/sample_scanned.pdf: an IMAGE-ONLY PDF (no text layer), like a real scan.

Every page has a running header, a footer, a page number, wrapped/hyphenated lines,
smart quotes and a ligature - so you can watch each cleaning rule work.

    python scripts/make_sample_pdf.py
"""

import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "sample_scanned.pdf"

PAGES = [
    [
        "1. Introduction to Operating Systems",
        "",
        "An operating system is software that manages computer hard-",
        "ware and provides common services for programs. It acts as",
        "an intermediary between users and the hardware.",
        "",
        "The kernel is the core part of the OS. It handles memory,",
        "processes and devices. Without a kernel, programs would need",
        "to talk to the hardware directly, which is “difficult” and unsafe.",
    ],
    [
        "2. Process Management",
        "",
        "A process is a program in execution. Each process has its own",
        "address space, a program counter and a set of open ﬁles.",
        "",
        "Process states:",
        "- New",
        "- Ready",
        "- Running",
        "- Waiting",
        "- Terminated",
    ],
    [
        "3. CPU Scheduling",
        "",
        "The scheduler decides which ready process runs next on the CPU.",
        "Common algorithms are FCFS, SJF, Priority and Round Robin.",
        "Round Robin gives each process a fixed time quantum.",
        "",
        "The kernel is the core part of the OS. It handles memory,",
        "processes and devices. Without a kernel, programs would need",
        "to talk to the hardware directly, which is “difficult” and unsafe.",
    ],
]


def font(size):
    for name in ("DejaVuSans.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf",
                 "/Library/Fonts/Arial.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_page(lines, page_no, total):
    w, h = 1700, 2200                      # ~A4 at 200 DPI
    img = Image.new("L", (w, h), 245)
    d = ImageDraw.Draw(img)
    small, body = font(30), font(40)

    d.text((140, 90), "Operating Systems - Unit 1 Notes", font=small, fill=60)
    d.text((1180, 90), "AKTU B.Tech CSE", font=small, fill=60)
    d.line((140, 140, w - 140, 140), fill=120, width=2)

    y = 230
    for line in lines:
        d.text((140, y), line, font=body, fill=20)
        y += 70

    d.line((140, h - 190, w - 140, h - 190), fill=120, width=2)
    d.text((140, h - 160), "Confidential - for classroom use only", font=small, fill=60)
    d.text((w // 2 - 60, h - 110), f"Page {page_no} of {total}", font=small, fill=60)

    # scanner feel: slight rotation, blur and noise
    img = img.rotate(random.uniform(-0.6, 0.6), fillcolor=245, resample=Image.BICUBIC)
    img = img.filter(ImageFilter.GaussianBlur(0.6))
    return img.convert("RGB")


def main():
    random.seed(7)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    imgs = [render_page(p, i + 1, len(PAGES)) for i, p in enumerate(PAGES)]
    imgs[0].save(OUT, save_all=True, append_images=imgs[1:], resolution=200)
    print(f"Wrote {OUT}  ({len(imgs)} image-only pages)")


if __name__ == "__main__":
    main()
