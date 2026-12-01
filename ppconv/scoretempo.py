"""Recover a printed initial quarter-note tempo from a born-digital score PDF."""
from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
import zipfile
from copy import copy
from pathlib import Path
from typing import Optional, Tuple

from . import pdfpages

MARK = re.compile(r"=\s*([1-9][0-9]{1,2})\s*\Z")


def read_tempo(layout: str) -> Optional[int]:
    page = ET.fromstring(layout).find("page")
    if page is None:
        return None
    opus = {font.get("id") for font in page.findall("fontspec") if font.get("family") == "OpusTextStd"}
    limit = 0.30 * float(page.attrib["height"])
    texts = [("".join(node.itertext()).strip(), node) for node in page.findall("text")
             if float(node.attrib["top"]) < limit]
    found = []
    for text, node in texts:
        inline = MARK.fullmatch(text[1:].strip()) if text.startswith("♩") else None
        if inline:
            found.append(int(inline[1]))
            continue
        if text != "♩" and (text != "q" or node.get("font") not in opus):
            continue
        x = float(node.attrib["left"]) + float(node.attrib["width"])
        y = float(node.attrib["top"])
        for value, neighbour in texts:
            mark = MARK.fullmatch(value)
            if not mark:
                continue
            equals_x = float(neighbour.attrib["left"])
            if not -1 <= equals_x - x <= 6 or abs(float(neighbour.attrib["top"]) - y) > 3:
                continue
            # Poppler can return the dot of a dotted quarter as a separate token.
            # Only the unadorned quarter followed immediately by the equals mark is safe.
            intervening = any(value and other is not node and other is not neighbour
                              and x - 2 <= float(other.attrib["left"]) <= equals_x
                              and abs(float(other.attrib["top"]) - y) <= 8
                              for value, other in texts)
            if not intervening:
                found.append(int(mark[1]))
    return found[0] if len(found) == 1 and 20 <= found[0] <= 300 else None


def _insert(measure: ET.Element, bpm: int) -> None:
    direction = ET.Element("direction", placement="above")
    metronome = ET.SubElement(ET.SubElement(direction, "direction-type"), "metronome")
    ET.SubElement(metronome, "beat-unit").text = "quarter"
    ET.SubElement(metronome, "per-minute").text = str(bpm)
    ET.SubElement(direction, "sound", tempo=str(bpm))
    index = next((i for i, element in enumerate(measure) if element.tag not in ("print", "attributes")), len(measure))
    measure.insert(index, direction)


def recover(pdf: Path, data: bytes) -> Tuple[bytes, Optional[int]]:
    """Return the exported MXL with the printed tempo if Audiveris omitted it."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            manifest = ET.fromstring(archive.read("META-INF/container.xml"))
            rootfile = manifest.find(".//{*}rootfile")
            if rootfile is None:
                return data, None
            path = rootfile.attrib["full-path"]
            root = ET.fromstring(archive.read(path))
            measure = root.find("part/measure")
            if (root.tag != "score-partwise" or measure is None or root.find(".//metronome") is not None
                    or any(sound.get("tempo") for sound in root.iter("sound"))):
                return data, None
            layout = pdfpages._run(["pdftohtml", "-f", "1", "-l", "1", "-xml", "-i", "-zoom", "1",
                                    "-noroundcoord", "-nomerge", "-stdout", str(pdf)])
            bpm = read_tempo(layout)
            if bpm is None:
                return data, None
            _insert(measure, bpm)
            updated = ET.tostring(root, encoding="UTF-8", xml_declaration=True)
            result = io.BytesIO()
            with zipfile.ZipFile(result, "w") as output:
                output.comment = archive.comment
                for entry in archive.infolist():
                    output.writestr(copy(entry), updated if entry.filename == path else archive.read(entry))
        return result.getvalue(), bpm
    except (OSError, ValueError, KeyError, ET.ParseError, zipfile.BadZipFile, pdfpages.PdfError):
        return data, None
