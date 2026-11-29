"""PDF pages as pictures, with Poppler's pdfinfo, pdfimages and pdftoppm (poppler-utils, in the image).

The automatic detection looks at the first pages of a PDF, and the chord reading reads a PDF
song sheet page by page. Audiveris reads PDF files itself (PDFBox) and needs none of this.

A page that is one picture (a scan, a screenshot printed to PDF) is rendered at that picture's
own resolution when it is lower than the requested one: enlarging it would blur one-pixel staff
lines and thin letters, while the picture itself is exactly what an image upload would be.
"""
from __future__ import annotations

import math
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

PDFINFO = "pdfinfo"
PDFIMAGES = "pdfimages"
PDFTOPPM = "pdftoppm"
TIMEOUT = 180  # seconds per call
MIN_DPI = 50
MAX_PIXELS = 40_000_000  # a large page is rendered at a lower resolution (Pillow refuses ~179 MP)
PICTURE_COVER = 0.5  # a picture covering this share of both page sides makes the page a picture


class PdfError(RuntimeError):
    pass


@dataclass(frozen=True)
class Page:
    number: int  # 1-based
    width: float  # points
    height: float
    picture_ppi: Optional[float]  # the resolution of the one picture the page is, if it is one


def available() -> bool:
    return all(shutil.which(tool) for tool in (PDFINFO, PDFIMAGES, PDFTOPPM))


def _run(cmd: List[str]) -> str:
    try:
        done = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=TIMEOUT, check=False)
    except FileNotFoundError:
        raise PdfError("no PDF renderer: %s is not installed (poppler-utils)" % cmd[0]) from None
    except subprocess.TimeoutExpired:
        raise PdfError("%s did not finish in %d s" % (cmd[0], TIMEOUT)) from None
    if done.returncode != 0:
        message = done.stderr.decode("utf-8", "replace").strip().splitlines()
        raise PdfError("the PDF cannot be read: %s" % (message[-1] if message else "%s failed" % cmd[0]))
    return done.stdout.decode("utf-8", "replace")


def _range(first: int, last: Optional[int]) -> List[str]:
    return ["-f", str(int(first))] + (["-l", str(int(last))] if last is not None else [])


def page_count(pdf: Path) -> int:
    found = re.search(r"^Pages:\s+(\d+)\s*$", _run([PDFINFO, str(pdf)]), re.MULTILINE)
    if not found or int(found.group(1)) < 1:
        raise PdfError("the PDF has no pages")
    return int(found.group(1))


def parse_page_sizes(info: str) -> Dict[int, Tuple[float, float]]:
    """``pdfinfo -f … -l …``: page number -> (width, height) in points."""
    sizes = {}
    for match in re.finditer(r"^Page\s+(\d+)\s+size:\s+([\d.]+)\s+x\s+([\d.]+)\s+pts", info, re.MULTILINE):
        sizes[int(match.group(1))] = (float(match.group(2)), float(match.group(3)))
    return sizes


def parse_images(listing: str) -> Dict[int, List[Tuple[int, int, float, float]]]:
    """``pdfimages -list``: page number -> [(width px, height px, x-ppi, y-ppi)] of its pictures
    (masks are not pictures of their own)."""
    images: Dict[int, List[Tuple[int, int, float, float]]] = {}
    for line in listing.splitlines():
        fields = line.split()
        if len(fields) < 14 or not fields[0].isdigit() or fields[2] != "image":
            continue
        try:
            images.setdefault(int(fields[0]), []).append(
                (int(fields[3]), int(fields[4]), float(fields[12]), float(fields[13])))
        except ValueError:
            continue
    return images


def picture_ppi(size: Tuple[float, float], pictures: List[Tuple[int, int, float, float]]) -> Optional[float]:
    """The resolution of the page's one picture when it covers the page, else None."""
    if len(pictures) != 1:
        return None
    width_px, height_px, x_ppi, y_ppi = pictures[0]
    if x_ppi <= 0 or y_ppi <= 0:
        return None
    width, height = size
    if width_px / x_ppi * 72 < PICTURE_COVER * width or height_px / y_ppi * 72 < PICTURE_COVER * height:
        return None
    return min(x_ppi, y_ppi)


def pages(pdf: Path, first: int = 1, last: Optional[int] = None) -> List[Page]:
    """Pages ``first``..``last`` (1-based, inclusive; None: to the end) with their size and picture."""
    if last is None:
        last = page_count(pdf)  # pdfinfo lists the size of every page only for a closed range
    sizes = parse_page_sizes(_run([PDFINFO] + _range(first, last) + [str(pdf)]))
    if not sizes:
        raise PdfError("the PDF has no pages")
    images = parse_images(_run([PDFIMAGES, "-list"] + _range(first, last) + [str(pdf)]))
    return [Page(number, *size, picture_ppi(size, images.get(number, []))) for number, size in sorted(sizes.items())]


def render_dpi(page: Page, dpi: int) -> int:
    """``dpi``, or the lower resolution of the picture the page is; a large page gets at most
    MAX_PIXELS pixels."""
    dpi = int(dpi)
    if page.picture_ppi is not None:
        dpi = min(dpi, int(round(page.picture_ppi)))
    square_inches = (page.width / 72) * (page.height / 72)
    if square_inches > 0:
        dpi = min(dpi, int(math.sqrt(MAX_PIXELS / square_inches)))
    return max(MIN_DPI, dpi)


def render(pdf: Path, out_dir: Path, dpi: int, first: int = 1, last: Optional[int] = None,
           check: Optional[Callable[[], None]] = None) -> List[Path]:
    """Pages ``first``..``last`` as PNG files (``page-01.png`` …), in page order. ``check`` is
    called before every page (a cancelled job raises there)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rendered = []
    for page in pages(pdf, first, last):
        if check:
            check()
        target = out_dir / ("page-%02d" % page.number)
        _run([PDFTOPPM, "-png", "-singlefile", "-r", str(render_dpi(page, dpi))] + _range(page.number, page.number)
             + [str(pdf), str(target)])
        if not target.with_suffix(".png").is_file():
            raise PdfError("page %d could not be rendered" % page.number)
        rendered.append(target.with_suffix(".png"))
    return rendered
