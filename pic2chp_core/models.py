"""The model catalogue (models.json) and verified, resumable downloads.

``models.json`` pins every file of every preset (name, size, SHA-256, repository revision).
A file is used from the model cache folder; a missing one is downloaded from Hugging Face,
resuming after an interruption, and only moved into place after its SHA-256 matched the pin.
pp-conv's model store (ppconv/models.py) decides when.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence

MODELS_FILE = Path(__file__).with_name("models.json")
HF_URL = "https://huggingface.co/%s/resolve/%s/%s"
HF_API = "https://huggingface.co/api/models/%s"
HF_REPO = re.compile(r"^[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*$")
CHUNK = 1 << 20
RETRIES = 5
PartProgress = Callable[[int, int], None]
# The quantization at the end of a GGUF file name: Q4_K_M, IQ4_XS, UD-Q5_K_XL, BF16, MXFP4_MOE...
QUANT_NAME = re.compile(r"[-_.]((?:UD[-_])?(?:I?Q\d+(?:_[A-Z0-9]+)*|BF16|F16|F32|MXFP4(?:_MOE)?|TQ\d_\d))$", re.I)
SPLIT_NAME = re.compile(r"-\d{5}-of-\d{5}$")
# Preferred default quantizations of a model added by hand, best first.
GPU_QUANTS = ("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M")
CPU_QUANTS = ("Q4_K_M", "Q4_K_S", "IQ4_XS", "Q5_K_M")


class ModelError(RuntimeError):
    pass


class ModelFile(NamedTuple):
    repo: str
    revision: str
    name: str
    size: int
    sha256: str

    @property
    def relpath(self) -> str:
        """Place inside the cache folder; the repository keeps equal names apart."""
        return "%s/%s" % (re.sub(r"[^A-Za-z0-9._-]+", "-", self.repo), self.name)

    @property
    def url(self) -> str:
        return HF_URL % (self.repo, self.revision, self.name)


def load_catalogue() -> Dict:
    path = Path(os.environ.get("PIC2CHP_MODELS_FILE") or MODELS_FILE)
    return json.loads(path.read_text(encoding="utf-8"))


def quantizations(preset: Dict) -> List[str]:
    return list(preset.get("files", {}))


def preset_files(preset: Dict, quant: str) -> List[ModelFile]:
    """The model file and its projector for one quantization of a pinned preset."""
    entry = preset.get("files", {}).get(quant)
    if entry is None:
        raise ModelError("%s has no %s quantization (available: %s)"
                         % (preset.get("label") or preset["hf"], quant, ", ".join(preset.get("files", {})) or "none"))
    files = [entry]
    if preset.get("mmproj"):
        files.append(preset["mmproj"])
    return [ModelFile(preset["hf"], preset["revision"], f["name"], f["size"], f["sha256"]) for f in files]


def _hf_json(url: str, opener=urllib.request.urlopen):
    headers = {"User-Agent": "pp-conv"}
    token = os.environ.get("HF_TOKEN")
    if token:
        headers["Authorization"] = "Bearer " + token
    try:
        with opener(urllib.request.Request(url, headers=headers), timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise ModelError("Hugging Face refused access (HTTP %d): a gated or private repository needs "
                             "HF_TOKEN" % exc.code) from exc
        if exc.code == 404:
            raise ModelError("no such repository on Hugging Face") from exc
        raise ModelError("Hugging Face answered HTTP %d" % exc.code) from exc
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise ModelError("cannot reach Hugging Face: %s" % getattr(exc, "reason", exc)) from exc


def repository_files(repo: str, revision: Optional[str] = None, opener=urllib.request.urlopen):
    """(commit, {file name: {name, size, sha256}}) of the GGUF files at the top of a repository."""
    if not HF_REPO.match(repo or ""):
        raise ModelError("a Hugging Face repository looks like org/name")
    if revision is None:
        revision = _hf_json(HF_API % repo, opener)["sha"]
    tree = _hf_json((HF_API % repo) + "/tree/" + revision, opener)
    files = {}
    for entry in tree if isinstance(tree, list) else []:
        path = entry.get("path") or ""
        digest = (entry.get("lfs") or {}).get("oid")
        if entry.get("type") == "file" and path.lower().endswith(".gguf") and "/" not in path and digest:
            files[path] = {"name": path, "size": int(entry["lfs"]["size"]), "sha256": digest}
    return revision, files


def quant_of(name: str) -> Optional[str]:
    """The quantization a GGUF file name ends with (upper case), or None."""
    stem = name[:-5] if name.lower().endswith(".gguf") else name
    found = QUANT_NAME.search(stem)
    return found.group(1).upper().replace("UD_", "UD-") if found else None


def is_projector(name: str) -> bool:
    return "mmproj" in name.lower()


def pick_quantizations(files: Dict[str, Dict]) -> Dict[str, Dict]:
    """Every single-file quantization of a repository (split files and projectors left out)."""
    found: Dict[str, List[Dict]] = {}
    for name, entry in files.items():
        if is_projector(name) or SPLIT_NAME.search(name[:-5]):
            continue
        quant = quant_of(name)
        if quant:
            found.setdefault(quant, []).append(entry)
    return {quant: entries[0] for quant, entries in sorted(found.items(), key=lambda item: item[1][0]["size"])
            if len(entries) == 1}


def projectors(files: Dict[str, Dict]) -> List[Dict]:
    """The multimodal projectors, the preferred one (half precision) first."""
    found = sorted((f for name, f in files.items() if is_projector(name)), key=lambda f: f["size"])

    def rank(entry: Dict) -> int:
        stem = entry["name"].lower()
        for index, token in enumerate(("f16", "bf16", "q8_0")):
            if re.search(r"(?<![a-z])%s\.gguf$" % token, stem):
                return index
        return 3
    return sorted(found, key=rank)


def default_quants(quants: Sequence[str]) -> Dict[str, str]:
    """The default quantization per device of a model added by hand."""
    def first(preferred: Sequence[str], fallback: str) -> str:
        return next((q for q in preferred if q in quants), fallback)
    ordered = list(quants)  # smallest first
    return {"gpu": first(GPU_QUANTS, ordered[-1]), "cpu": first(CPU_QUANTS, ordered[0])}


def in_cache(models_dir: str, file: ModelFile) -> bool:
    cached = Path(models_dir) / file.relpath
    return cached.is_file() and cached.stat().st_size == file.size


def _sha256_of(path: Path) -> "hashlib._Hash":
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(CHUNK), b""):
            digest.update(block)
    return digest


def download(file: ModelFile, destination: Path, progress: Optional[PartProgress] = None,
             opener=urllib.request.urlopen) -> None:
    """Fetch ``file`` into ``destination`` (resumable, verified, moved into place at the end)."""
    part = destination.with_name(destination.name + ".part")
    destination.parent.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN")
    failure: Optional[Exception] = None
    for attempt in range(RETRIES):
        have = part.stat().st_size if part.is_file() else 0
        if have > file.size:
            part.unlink()
            have = 0
        digest = _sha256_of(part) if have else hashlib.sha256()
        headers = {"User-Agent": "pp-conv"}
        if token:
            headers["Authorization"] = "Bearer " + token
        if have:
            headers["Range"] = "bytes=%d-" % have
        try:
            if have == file.size:
                break
            with opener(urllib.request.Request(file.url, headers=headers), timeout=60) as response:
                if have and response.status != 206:  # the server ignored the range: start over
                    have, digest = 0, hashlib.sha256()
                with open(part, "ab" if have else "wb") as target:
                    while True:
                        block = response.read(CHUNK)
                        if not block:
                            break
                        digest.update(block)
                        target.write(block)
                        have += len(block)
                        if progress:
                            progress(have, file.size)
            if have == file.size:
                break
            failure = ModelError("the connection closed after %d of %d bytes" % (have, file.size))
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403, 404):
                raise ModelError("cannot download %s: HTTP %d (%s)" % (file.name, exc.code, file.url)) from exc
            failure = exc
        except (urllib.error.URLError, OSError, ConnectionError) as exc:
            failure = exc
        time.sleep(min(2 ** attempt, 15))
    else:
        raise ModelError("cannot download %s: %s" % (file.name, failure))
    if _sha256_of(part).hexdigest() != file.sha256:
        part.unlink()
        raise ModelError("%s was damaged on the way (SHA-256 mismatch); try again" % file.name)
    os.replace(part, destination)
