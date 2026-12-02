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


Crop = Tuple[float, float, float, float]  # left, top, width, height as fractions of the rendered page


def column_text(pdf: Path, number: int, crop: Crop) -> str:
    """Selectable text in precisely the body crop sent to the vision model."""
    try:
        page = _run([PDFINFO] + _range(number, number) + [str(pdf)])
        if not re.search(r"^Page\s+\d+ rot:\s+0\s*$", page, re.MULTILINE):
            return ""
        width, height = parse_page_sizes(page)[number]
        x, y, w, h = crop
        return _run(["pdftotext"] + _range(number, number) + ["-layout", "-x", str(round(x * width)),
                    "-y", str(round(y * height)), "-W", str(round(w * width)), "-H", str(round(h * height)),
                    str(pdf), "-"]).strip()
    except (PdfError, KeyError):
        return ""


def chord_columns(page: Path, *, rotate: str = "0", lang: Optional[str] = None, auto: bool = False,
                  note: Optional[Callable[[str], None]] = None,
                  regions: Optional[Dict[Path, Crop]] = None) -> List[Path]:
    """Split an upright, two-column song sheet while keeping its full-width heading."""
    import numpy as np
    from PIL import Image
    from pic2chp_core import prepare

    prepared = prepare.upright(page, rotate=rotate, lang=lang)
    image = prepared.image
    probe = image.convert("L")
    probe.thumbnail((1200, 1200))
    ink = np.asarray(probe) < 160
    height, width = ink.shape
    # Look for the whitespace separating the heading from the body, above the first
    # lines in both columns. Limit the search to the upper third to skip verse gaps.
    body = ink.sum(axis=1) >= max(2, width // 150)
    blank = np.flatnonzero(np.diff(np.r_[False, ~body, False]))
    gaps = [(end - start, (start + end) // 2) for start, end in zip(blank[::2], blank[1::2])
            if 0.06 * height <= start and 0.13 * height <= end <= 0.32 * height
            and end - start >= 0.012 * height]
    top = max(gaps)[1] if gaps else 0
    if not top:
        # A compact heading can end higher than the usual title/credits band.
        # Keep a title spanning the gutter on the first image in its entirety.
        early = [(end - start, (start + end) // 2) for start, end in zip(blank[::2], blank[1::2])
                 if 0.06 * height <= start < end <= 0.16 * height and end - start >= 0.009 * height
                 and ink[:start, round(.48 * width):round(.52 * width)].any()]
        top = max(early)[1] if early else 0
    footer_gaps = [(end - start, (start + end) // 2) for start, end in zip(blank[::2], blank[1::2])
                   if 0.70 * height <= start and 0.91 * height <= end <= 0.97 * height
                   and end - start >= 0.025 * height]
    # Use the middle of the body for the gutter. A logo or a short music excerpt near
    # the bottom must not determine where the two lyric columns are separated.
    start, end = round(0.44 * width), round(0.57 * width)
    gutter = ink[top:round(0.68 * height), start:end].sum(axis=0)
    if not gutter.size:
        return [page]
    candidates = np.flatnonzero(gutter == gutter.min()) + start
    split = int(min(candidates, key=lambda x: abs(x - width / 2)))
    if auto:
        margin = max(2, round(.012 * width))
        central = ink[top:round(.77 * height), split - margin:split + margin]
        sides = (ink[top:round(.77 * height), :split], ink[top:round(.77 * height), split:])
        if (not top or not ink[:top, split - margin:split + margin].any()
                or central.any(axis=1).mean() > .025
                or any((side.sum(axis=1) > .018 * width).mean() < .15 for side in sides)):
            return [page]
    if gutter.min() > 0.012 * height or any(
        not side.any() for side in (ink[top:round(0.68 * height), :split],
                                    ink[top:round(0.68 * height), split:])
    ):
        return [page]

    cut_x = round(split * image.width / width)
    cut_y = round(top * image.height / height)
    padding = max(10, image.width // 80)
    footer_y = image.height
    if footer_gaps:
        candidate = round(max(footer_gaps)[1] * image.height / height)
        gap = image.crop((0, candidate - 1, image.width, candidate + 1)).convert("L")
        if gap.getextrema()[0] >= 235:
            footer_y = candidate

    def trim(region):
        bounds = region.convert("L").point(lambda value: 255 if value < 235 else 0).getbbox()
        return region.crop(bounds) if bounds else None

    # Keep detached bottom blocks as they can hold either page furniture or a stanza.
    outputs = []
    for i, (left, right) in enumerate(((0, cut_x), (cut_x, image.width))):
        body = trim(image.crop((left, cut_y, right, footer_y)))
        if body is None:
            return [page]
        footer = trim(image.crop((left, footer_y, right, image.height))) if footer_y < image.height else None
        heading = image.crop((0, 0, image.width, cut_y)) if i == 0 and cut_y else None
        if heading:
            heading.thumbnail((body.width, cut_y), Image.LANCZOS)
        body_top = heading.height + padding if heading else padding
        output_width = max(body.width, footer.width if footer else 0) + 2 * padding
        footer_top = body_top + body.height + padding
        output_height = footer_top + (footer.height + padding if footer else 0)
        output = Image.new("RGB", (output_width, output_height), "white")
        if heading:
            output.paste(heading, (padding, 0))
        output.paste(body, (padding, body_top))
        if footer:
            output.paste(footer, (output_width - padding - footer.width, footer_top))
        outputs.append(output)
    paths = [page.with_name(f"{page.stem}-col-{i + 1}{page.suffix}") for i in range(len(outputs))]
    for path, output in zip(paths, outputs):
        output.save(path)
    if regions is not None and not prepared.rotation:
        x, y = cut_x / image.width, cut_y / image.height
        regions.update({paths[0]: (0, y, x, 1 - y), paths[1]: (x, y, 1 - x, 1 - y)})
    if note:
        for line in prepared.notes:
            note(line)
    return paths
