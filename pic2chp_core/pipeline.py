"""One picture through the reading and measuring steps, on a llama-server that already runs.

pp-conv keeps llama-server running between requests (ppconv/llmhost.py) and passes every
picture through here. Pillow is imported only when a picture is actually prepared.
"""
from __future__ import annotations

import io
import json
import time
import zipfile
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

from . import chordpro, geometry, layout, llm, notation, prompts

IMAGE_SUFFIXES = (".bmp", ".gif", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp")
OUT_SUFFIX = ".chp"
OPERATIONS = {"chords": OUT_SUFFIX, "chords-split": ".zip"}
SPLIT_PROMPT = ("\nThe caller wants one file per song. Read the page from top to bottom. "
                "Transcribe every long horizontal divider between songs as the literal "
                "line {new_song} at that exact position, including between untitled songs. "
                "On a ruled sheet only a divider spanning most of the page separates songs. "
                "Keep verses together across a blank line or an underlined lyric. "
                "Omit the page's top and bottom borders.")
COLUMN_PROMPT = (
    "\nThis contains the song title, credits and its left column. Copy that column from top to bottom.",
    "\nThis is the right column of the same song, with no song title. Copy every section from top "
    "to bottom, including the first chord-only section if present. Unlabeled opening lines "
    "continue the preceding column.",
)
COLUMN_RULES = (" Skip printed staff notation, page numbers and logos. Keep song credits even in footers. "
                "Copy chord rows only where the picture shows them. "
                "Leave an empty line after each chord-only passage. Do not output a song separator.")


def resolve_model(args, device: str, models: Dict) -> Dict:
    """Which model to run. ``device`` (gpu/cpu) only selects the default model and quantization."""
    if args.gguf:
        model = Path(args.gguf).expanduser()
        return {"name": model.name, "ref": str(model), "kind": "vlm", "args": [], "prompt": None,
                "preset": None, "quant": None}
    if args.hf:
        return {"name": args.hf, "ref": args.hf, "kind": "vlm", "args": [], "prompt": None,
                "preset": None, "quant": None}
    name = args.model or models["default"][device]
    preset = models["models"].get(name)
    if preset is None:
        raise ValueError("unknown model %r" % name)
    quant = args.quant if args.quant is not None else preset["quant"][device]
    return {"name": name + (":" + quant if quant else ""),
            "ref": preset["hf"] + (":" + quant if quant else ""),
            "kind": preset.get("kind", "vlm"), "args": list(preset.get("args", [])),
            "prompt": preset.get("prompt"), "preset": preset, "quant": quant}


def choose_prompt(args, model: Dict, split: bool) -> str:
    """The prompt file, the fixed prompt of an OCR model, or the built-in prompt of the mode."""
    if args.prompt_file:
        return Path(args.prompt_file).read_text(encoding="utf-8-sig").strip()
    if model["kind"] == "ocr":
        return model["prompt"]
    prompt = layout.PROMPT if args.mode == "boxes" else prompts.BY_MODE[args.mode]
    if split and args.mode != "boxes":
        prompt += SPLIT_PROMPT
    return prompt


def answer_mode(args, model: Dict) -> str:
    """OCR models answer with plain rows: fine for the measuring step, otherwise guess the shape."""
    if args.mode == "hybrid":
        return args.mode
    return "auto" if model["kind"] == "ocr" or args.prompt_file else args.mode


def recognize(server: "llm.Server", src: Path, args, model: Dict, *, prompt: str, split: bool,
              status, note: Callable[[str], None], keep: Optional[Path] = None,
              devices: Sequence[str] = (), reviews: Optional[List[geometry.ChordReview]] = None,
              continued_column: bool = False) -> str:
    """Prepare ``src``, let the model read it and turn the answer into ChordPro text.

    ``status`` takes ``report(percent, stage)`` and ``inference(stage, done, total)`` calls (see
    progress.Progress). ``keep`` receives the intermediate files when given. In hybrid
    mode, supplying ``reviews`` defers ChordPro cleanup so review line numbers stay valid.
    """
    from . import prepare  # needs Pillow

    status.report(12, "prepare-image")
    started = time.time()
    prepared = prepare.prepare(src, rotate=args.rotate, max_side=args.max_side,
                               min_side=args.min_side, lang=args.lang)
    for line in prepared.notes:
        note(line)
    if keep:
        prepared.image.save(keep / (src.stem + ".prepared.png"))
    status.report(20, "prompt")
    reply = server.chat(llm.png_bytes(prepared.image), prompt, max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        progress=status.inference if status.enabled else None)
    status.report(80, "process-result")
    if keep:
        (keep / (src.stem + ".raw.txt")).write_text(reply["text"], encoding="utf-8")
        (keep / (src.stem + ".stats.json")).write_text(json.dumps({
            "model": model["name"], "device": list(devices) or "cpu", "mode": args.mode,
            "seconds": round(reply["seconds"], 1), "finish": reply["finish"],
            "usage": reply["usage"], "timings": reply["timings"],
            "rotation": prepared.rotation, "scale": round(prepared.scale, 3),
            "size": list(prepared.image.size)}, indent=1), encoding="utf-8")
    if reply["finish"] == "length":
        note("warning: the answer hit --max-tokens and is cut off")
        reply["text"] = chordpro.limit_repeated_tail(reply["text"])
    if model["kind"] == "ocr":
        reply["text"] = chordpro.guess_title(chordpro.strip_wrapping(reply["text"]))
    if model["kind"] == "ocr" or args.prompt_file:
        reply["text"] = chordpro.legacy_headings(reply["text"])
    mode = answer_mode(args, model)
    if mode == "hybrid":
        trace = [] if keep else None
        repair_notation = not args.prompt_file and (model["preset"] or {}).get("overlay_format") == "visionpsy"
        answer = (notation.visionpsy_overlay(reply["text"], continued_column=continued_column)
                  if repair_notation else reply["text"])

        def reread(strip):
            text = server.chat(llm.png_bytes(strip), geometry.STRIP_PROMPT, max_tokens=200)["text"]
            return notation.strip_chords(text) if repair_notation else chordpro.strip_wrapping(text)

        text, measured = geometry.refine(
            answer, prepared.image, args.lang, debug=trace,
            reread=reread if model["kind"] == "vlm" and not args.no_reread else None,
            spell=not args.no_spell, split=split, reviews=reviews,
            progress=(lambda row, total:
                      status.report(80 + 17 * row // total, "align-chords")) if status.enabled else None)
        if measured["spelling"]:
            note("%d lyric rows corrected with Tesseract's reading and the dictionary" % measured["spelling"])
        if keep:
            (keep / (src.stem + ".measure.json")).write_text(
                json.dumps(trace, ensure_ascii=False, indent=1), encoding="utf-8")
        if reviews is None:
            text = chordpro.clean(text)
        note("chord rows: %d measured in the picture, %d by the model's columns, %d guessed, "
             "%d dropped (not in the picture), %d read again" % (measured["measured"],
             measured["by_columns"], measured["guessed"], measured["dropped"], measured["reread"]))
    elif mode == "boxes":
        found = layout.parse_boxes(reply["text"])
        if not found:
            raise ValueError("the model returned no usable boxes")
        text = chordpro.clean(layout.boxes_to_chordpro(found))
    else:
        text = chordpro.to_chordpro(reply["text"], mode)
    usage = reply["usage"]
    note("%.0f s (%s prompt + %s answer tokens)" % (
        time.time() - started, usage.get("prompt_tokens", "?"), usage.get("completion_tokens", "?")))
    return text


def finish_reviews(text: str, reviews: Sequence[geometry.ChordReview], note: Callable[[str], None]) -> str:
    if reviews:
        lines = text.split("\n")
        accepted = 0
        for review in reviews:
            replacement = review.replacement()
            if replacement is not None:
                lines[review.line] = replacement
                accepted += 1
        note("LightOnOCR: accepted %d of %d chord strips" % (accepted, len(reviews)))
        text = "\n".join(lines)
    return chordpro.clean(text)


def conversion_bytes(text: str, operation: str) -> bytes:
    """The result of a chord operation: the ChordPro page, or a ZIP with one file per song."""
    songs = chordpro.split_songs(text)
    if not songs:
        raise ValueError("no usable ChordPro text found")
    if operation == "chords":
        return text.encode("utf-8")
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as output:
        for index, song in enumerate(songs, 1):
            output.writestr("song-%02d%s" % (index, OUT_SUFFIX), song.encode("utf-8"))
    return archive.getvalue()
