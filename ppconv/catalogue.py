"""The model catalogue: pic2chp's pinned presets plus the models added on the web page.

A model added by hand is any Hugging Face repository with single-file GGUF quantizations and a
multimodal projector (``mmproj``). It is pinned when it is added, exactly like a preset: the
commit that was current, and the name, size and SHA-256 of every file as Hugging Face lists
them; downloads are verified against these. The quantizations of a built-in preset that
models.json does not list can be added the same way (at the preset's pinned commit).

Both are kept in ``<data>/custom-models.json``. Everyone reads the merged catalogue from the
same dict; its ``models`` entry is replaced as a whole on every change, so a reader that is
iterating keeps a consistent picture.
"""
from __future__ import annotations

import copy
import json
import logging
import re
import shlex
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, MutableMapping, Optional

from pic2chp_core import models as chp_store

from .models import ModelError
from .util import write_json

log = logging.getLogger("pp-conv")
MAX_TEXT = 200


class CustomModels:
    def __init__(self, path: Path, catalogue: MutableMapping,
                 lister: Callable = chp_store.repository_files) -> None:
        self.path = Path(path)
        self.catalogue = catalogue
        self.builtin = copy.deepcopy(dict(catalogue["models"]))
        self.lister = lister
        self._lock = threading.Lock()
        self._models: Dict[str, Dict] = {}  # id -> preset
        self._extra: Dict[str, Dict[str, Dict]] = {}  # built-in id -> {quant: file}
        self._load()
        self._merge()

    # ---------------------------------------------------------------------------- storage

    def _load(self) -> None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except (OSError, ValueError) as exc:
            log.warning("added models in %s ignored: %s", self.path, exc)
            return
        promoted = {}
        for name, preset in (data.get("models") or {}).items():
            if not self._valid(preset):
                log.warning("added model %r ignored", name)
                continue
            if name in self.builtin:
                builtin = self.builtin[name]
                if preset["hf"].lower() == builtin["hf"].lower() and preset["revision"] == builtin["revision"]:
                    promoted[name] = preset["files"]
                else:
                    log.warning("added model %r ignored", name)
                continue
            self._models[name] = preset
        saved = data.get("extra") or {}
        for name, builtin in self.builtin.items():
            files = dict(promoted.get(name, {}))
            stored = saved.get(name)
            if isinstance(stored, dict):
                files.update({q: f for q, f in stored.items() if self._valid_file(f)})
            pinned = builtin.get("files") or {}
            pinned_names = {file["name"] for file in pinned.values()}
            if builtin.get("mmproj"):
                pinned_names.add(builtin["mmproj"]["name"])
            extra = {q: f for q, f in files.items() if q not in pinned and f["name"] not in pinned_names}
            if extra:
                self._extra[name] = extra

    @staticmethod
    def _valid_file(entry) -> bool:
        return (isinstance(entry, dict) and isinstance(entry.get("name"), str) and "/" not in entry["name"]
                and not entry["name"].startswith(".") and isinstance(entry.get("size"), int)
                and isinstance(entry.get("sha256"), str))

    def _valid(self, preset) -> bool:
        return (isinstance(preset, dict) and isinstance(preset.get("hf"), str) and isinstance(preset.get("revision"), str)
                and self._valid_file(preset.get("mmproj")) and isinstance(preset.get("files"), dict)
                and bool(preset["files"]) and all(self._valid_file(f) for f in preset["files"].values())
                and isinstance(preset.get("quant"), dict))

    def _save(self) -> None:
        write_json(self.path, {"version": 1, "models": self._models, "extra": self._extra})

    def _merge(self) -> None:
        merged: Dict[str, Dict] = {}
        for name, preset in self.builtin.items():
            extra = self._extra.get(name)
            if extra:
                preset = dict(preset)
                files = dict(extra)
                files.update(preset.get("files") or {})
                preset["files"] = dict(sorted(files.items(), key=lambda item: item[1]["size"]))
                preset["added"] = sorted(q for q in extra if q not in (self.builtin[name].get("files") or {}))
            merged[name] = preset
        for name, preset in self._models.items():
            merged[name] = dict(preset, custom=True)
        self.catalogue["models"] = merged

    # ---------------------------------------------------------------------------- queries

    def is_custom(self, name: str) -> bool:
        return name in self._models

    def _builtin_for(self, repo: str) -> Optional[str]:
        return next((name for name, preset in self.builtin.items() if preset["hf"].lower() == repo.lower()), None)

    def _custom_for(self, repo: str) -> Optional[str]:
        return next((name for name, preset in self._models.items() if preset["hf"].lower() == repo.lower()), None)

    def lookup(self, repo: str) -> Dict:
        """What a repository offers (asks Hugging Face): its quantizations and projectors."""
        repo = (repo or "").strip().strip("/")
        repo = re.sub(r"^https?://huggingface\.co/", "", repo).split(":")[0]
        builtin = self._builtin_for(repo)
        revision = self.builtin[builtin]["revision"] if builtin else None
        same = self.builtin.get(builtin or "") or self._models.get(self._custom_for(repo) or "")
        repo = same["hf"] if same else repo  # Hugging Face's own spelling
        revision, files = self.lister(repo, revision)
        quants = chp_store.pick_quantizations(files)
        projectors = chp_store.projectors(files)
        existing = self.catalogue["models"].get(builtin or self._custom_for(repo) or "", {})
        known = set(existing.get("files") or {}) | {f["name"] for f in (existing.get("files") or {}).values()}
        name = repo.split("/", 1)[1]
        return {"repo": repo, "revision": revision, "builtin": builtin, "custom": self._custom_for(repo),
                "label": re.sub(r"[-_.]gguf$", "", name, flags=re.I),
                "quants": [dict(file, quant=quant, known=quant in known or file["name"] in known)
                           for quant, file in quants.items()],
                "projectors": projectors, "usable": bool(quants) and bool(projectors),
                "problem": None if quants and projectors else (
                    "no multimodal projector (mmproj-*.gguf): pp-conv needs a vision model" if quants
                    else "no single-file GGUF quantization found")}

    # ---------------------------------------------------------------------------- changes

    def _new_id(self, repo: str) -> str:
        base = re.sub(r"[^a-z0-9]+", "-", re.sub(r"[-_.]gguf$", "", repo.split("/", 1)[1], flags=re.I).lower()).strip("-")
        base = base[:48] or "model"
        name, number = base, 2
        while name in self.catalogue["models"]:
            name, number = "%s-%d" % (base, number), number + 1
        return name

    def add(self, repo: str, label: Optional[str] = None, description: Optional[str] = None,
            args: Optional[str] = None, mmproj: Optional[str] = None) -> Dict:
        """Pin a repository (or the missing quantizations of a built-in preset); returns
        ``{"id", "added": [quants]}``."""
        found = self.lookup(repo)
        if found["problem"]:
            raise ModelError("%s: %s" % (found["repo"], found["problem"]))
        quants = {q["quant"]: {k: q[k] for k in ("name", "size", "sha256")} for q in found["quants"]}
        with self._lock:
            if found["builtin"]:
                name = found["builtin"]
                pinned = self.builtin[name].get("files") or {}
                names = {f["name"] for f in pinned.values()}
                extra = {q: f for q, f in quants.items() if q not in pinned and f["name"] not in names}
                self._extra[name] = extra
                added = sorted(extra)
            else:
                try:
                    split = shlex.split(args or "")
                except ValueError as exc:
                    raise ModelError("server arguments: %s" % exc) from None
                projector = next((p for p in found["projectors"] if p["name"] == mmproj), found["projectors"][0]) \
                    if mmproj else found["projectors"][0]
                name = found["custom"] or self._new_id(found["repo"])
                before = self._models.get(name, {})
                self._models[name] = {
                    "label": (label or "").strip()[:MAX_TEXT] or before.get("label") or found["label"],
                    "description": ((description or "").strip()[:MAX_TEXT] or before.get("description")
                                    or "Added from Hugging Face"),
                    "hf": found["repo"], "revision": found["revision"],
                    "quant": chp_store.default_quants(list(quants)), "kind": "vlm", "license": "",
                    "args": split, "mmproj": {k: projector[k] for k in ("name", "size", "sha256")},
                    "files": quants, "addedAt": time.time()}
                added = sorted(quants)
            self._save()
            self._merge()
        return {"id": name, "added": added}

    def remove(self, name: str) -> Dict:
        """Forget an added model (or the added quantizations of a built-in one); returns its preset."""
        with self._lock:
            if name in self._models:
                preset = self._models.pop(name)
            elif name in self._extra:
                preset = dict(self.builtin[name], files=self._extra.pop(name))
            else:
                raise ModelError("%r is not a model added on this page" % name)
            self._save()
            self._merge()
        return preset

    def removable(self, name: str) -> List[str]:
        """The quantizations that removing ``name`` takes away."""
        if name in self._models:
            return list(self._models[name]["files"])
        return list(self._extra.get(name, {}))
