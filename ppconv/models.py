"""Model management: what is installed, downloads with progress, local copies, deletion.

The models are the pinned presets of the catalogue (pic2chp's ``models.json`` and the models
added on the web page, see catalogue.py). Files land in the cache folder exactly where pic2chp
looks for them (``<repo>/<file name>``) and are only used after their SHA-256 matched the pin.
A missing file is copied instead of downloaded when a local folder (``import_dirs``) has it: a
llama.cpp / Hugging Face cache keeps every file as ``models--<org>--<repo>/blobs/<sha256>``,
another pic2chp cache under the same relative path, a plain folder simply by its name.
"""
from __future__ import annotations

import hashlib
import itertools
import logging
import os
import shutil
import threading
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence

from pic2chp_core import models as chp_store

from .options import whisper_models
from .util import Cancelled, Changes, Throttle

log = logging.getLogger("pp-conv")
ModelFile = chp_store.ModelFile
ModelError = chp_store.ModelError
CHUNK = 1 << 20
TASK_MEMORY = 15 * 60  # finished tasks stay visible this long
WHISPER_GROUP = "audio/whisper"
VOCALS_GROUP = "audio/vocals"
VOCALS_PRESET = "htdemucs-ft"


class InUse(ModelError):
    pass


class Task:
    """Downloading (or copying) the files of one quantization of one preset."""

    _ids = itertools.count(1)

    def __init__(self, model: str, quant: str, files: List[ModelFile]):
        self.id = "d%d" % next(self._ids)
        self.model = model
        self.quant = quant
        self.files = files
        self.total = sum(f.size for f in files)
        self.done = 0
        self.state = "queued"  # queued | running | done | failed | cancelled
        self.file = ""
        self.source = ""
        self.error = ""
        self.created = time.time()
        self.started: Optional[float] = None
        self.finished: Optional[float] = None
        self.speed = 0.0
        self.cancel_event = threading.Event()
        self.finished_event = threading.Event()

    @property
    def active(self) -> bool:
        return self.state in ("queued", "running")

    @property
    def fraction(self) -> float:
        return self.done / self.total if self.total else 1.0

    def public(self) -> Dict:
        return {"id": self.id, "model": self.model, "quant": self.quant, "state": self.state,
                "done": self.done, "total": self.total, "percent": round(100 * self.fraction, 1),
                "file": self.file, "source": self.source, "error": self.error, "speed": round(self.speed),
                "created": self.created, "started": self.started, "finished": self.finished}


def copy_verified(source: Path, file: ModelFile, destination: Path,
                  progress: Optional[Callable[[int, int], None]] = None) -> None:
    """Copy a local file into the cache; it only lands there when its size and SHA-256 match."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_name(destination.name + ".part")
    digest = hashlib.sha256()
    done = 0
    try:
        with open(source, "rb") as reader, open(part, "wb") as writer:
            for block in iter(lambda: reader.read(CHUNK), b""):
                digest.update(block)
                writer.write(block)
                done += len(block)
                if progress:
                    progress(done, file.size)
        if done != file.size or digest.hexdigest() != file.sha256:
            raise ModelError("%s does not match the pinned size and SHA-256 of %s" % (source, file.name))
        os.replace(part, destination)
    finally:
        if part.exists():
            part.unlink()


class ModelStore:
    def __init__(self, models_dir: Path, catalogue: Mapping, changes: Changes,
                 import_dirs: Sequence[Path] = (), downloader=chp_store.download) -> None:
        self.models_dir = Path(models_dir)
        self.catalogue = catalogue
        self.changes = changes
        self.import_dirs = [Path(d) for d in import_dirs]
        self.downloader = downloader
        # Called with the cache paths about to be deleted: returns an error message when they
        # are in use and cannot be released (the loaded model), else releases them.
        self.free_files: Callable[[List[Path]], Optional[str]] = lambda paths: None
        self.revision = 1  # changes whenever the set of installed files may have changed
        self._lock = threading.Lock()
        self._tasks: Dict[str, Task] = {}
        self._file_locks: Dict[str, threading.Lock] = {}
        self._audio_in_use: Counter[tuple[str, str]] = Counter()

    # ---------------------------------------------------------------------------- lookup

    def preset(self, model: str) -> Mapping:
        preset = self.catalogue["models"].get(model)
        if preset is None:
            raise ModelError("unknown model %r" % model)
        return preset

    def files(self, model: str, quant: str) -> List[ModelFile]:
        if model == VOCALS_GROUP:
            preset = self.catalogue.get("audio_vocals")
            if not preset or quant != VOCALS_PRESET:
                raise ModelError("unknown vocal separation model %r" % quant)
            return [ModelFile(preset["hf"], preset["revision"], file["name"], file["size"], file["sha256"])
                    for file in preset["files"]]
        if model == WHISPER_GROUP:
            preset = whisper_models(self.catalogue).get(quant)
            if not preset:
                raise ModelError("unknown Whisper model %r" % quant)
            audio = self.catalogue["audio"]
            return [ModelFile(audio["hf"], audio["revision"], preset["name"], preset["size"], preset["sha256"])]
        return chp_store.preset_files(self.preset(model), quant)

    @contextmanager
    def use_audio_model(self, model: str, quant: str):
        """Reserve weights while an audio conversion uses them."""
        key = (model, quant)
        with self._lock:
            self._audio_in_use[key] += 1
        try:
            yield
        finally:
            with self._lock:
                self._audio_in_use[key] -= 1
                if not self._audio_in_use[key]:
                    del self._audio_in_use[key]

    def path(self, file: ModelFile) -> Path:
        return self.models_dir / file.relpath

    def in_cache(self, file: ModelFile) -> bool:
        return chp_store.in_cache(str(self.models_dir), file)

    def installed(self, model: str, quant: str) -> bool:
        return all(self.in_cache(f) for f in self.files(model, quant))

    def installed_state(self) -> Dict[str, List[str]]:
        return {name: [q for q in chp_store.quantizations(preset) if self.installed(name, q)]
                for name, preset in self.catalogue["models"].items()}

    def local_candidates(self, file: ModelFile) -> Iterable[Path]:
        """Where an import folder may hold ``file``: a Hugging Face / llama.cpp cache (blob or
        snapshot), another pp-conv cache, the old flat llama.cpp cache names, a folder named
        after the repository, or simply the file name."""
        org, _, repo = file.repo.partition("/")
        for base in self.import_dirs:
            hub = base / ("models--%s--%s" % (org, repo))
            yield hub / "blobs" / file.sha256
            if (hub / "snapshots").is_dir():
                yield from sorted((hub / "snapshots").glob("*/" + file.name))
            yield base / file.relpath
            yield base / ("%s_%s_%s" % (org, repo, file.name))
            yield base / repo / file.name
            yield base / file.name

    def local_source(self, file: ModelFile) -> Optional[Path]:
        """A file of the right size in an import folder (its SHA-256 is checked while copying)."""
        for candidate in self.local_candidates(file):
            try:
                if candidate.is_file() and candidate.stat().st_size == file.size:
                    return candidate
            except OSError:
                continue
        return None

    def _known_files(self) -> Dict[str, ModelFile]:
        known = {}
        for name, preset in self.catalogue["models"].items():
            for quant in chp_store.quantizations(preset):
                try:
                    for file in self.files(name, quant):
                        known[file.relpath] = file
                except ModelError:
                    continue
        for name in whisper_models(self.catalogue):
            file, = self.files(WHISPER_GROUP, name)
            known[file.relpath] = file
        if self.catalogue.get("audio_vocals"):
            for file in self.files(VOCALS_GROUP, VOCALS_PRESET):
                known[file.relpath] = file
        return known

    # ---------------------------------------------------------------------------- listing

    def _partial(self, file: ModelFile) -> int:
        part = self.path(file).with_name(Path(file.relpath).name + ".part")
        try:
            return part.stat().st_size
        except OSError:
            return 0

    def _task_for(self, model: str, quant: str) -> Optional[Task]:
        found = [t for t in self._tasks.values() if t.model == model and t.quant == quant]
        active = [t for t in found if t.active]
        return (active or sorted(found, key=lambda t: t.created))[-1] if found else None

    def _variant(self, model: str, quant: str, tasks: Sequence[Task]) -> Dict:
        files = self.files(model, quant)
        entries = []
        for file in files:
            installed = self.in_cache(file)
            source = None if installed else self.local_source(file)
            entries.append({"name": file.name, "size": file.size, "installed": installed,
                            "partial": self._partial(file), "local": source is not None,
                            "source": str(source) if source else None})
        missing = [entry for entry in entries if not entry["installed"]]
        task = next((task for task in tasks if task.model == model and task.quant == quant), None)
        return {"quant": quant, "size": sum(file.size for file in files), "installed": not missing,
                "partial": sum(entry["partial"] for entry in entries),
                "local": all(entry["local"] for entry in missing),
                "copyBytes": sum(entry["size"] for entry in missing if entry["local"]),
                "downloadBytes": sum(entry["size"] - entry["partial"] for entry in missing if not entry["local"]),
                "files": entries, "task": task.public() if task else None}

    def listing(self) -> Dict:
        with self._lock:
            self._forget_old_tasks()
            tasks = sorted(self._tasks.values(), key=lambda task: task.created, reverse=True)
        presets = []
        for name, preset in self.catalogue["models"].items():
            quants = []
            for quant in chp_store.quantizations(preset):
                quants.append(dict(self._variant(name, quant, tasks), added=quant in (preset.get("added") or ())))
            presets.append({"id": name, "label": preset.get("label") or name,
                            "description": preset.get("description") or "", "kind": preset.get("kind", "vlm"),
                            "license": preset.get("license") or "", "hf": preset.get("hf"),
                            "revision": preset.get("revision"), "defaultQuant": preset.get("quant"),
                            "custom": bool(preset.get("custom")), "quants": quants})
        try:
            usage = shutil.disk_usage(str(self.models_dir))
            disk = {"total": usage.total, "used": usage.used, "free": usage.free}
        except OSError:
            disk = None
        whisper = [dict(self._variant(WHISPER_GROUP, name, tasks), id=name, label=preset["label"])
                   for name, preset in whisper_models(self.catalogue).items()]
        vocals = self.catalogue.get("audio_vocals")
        separator = (dict(self._variant(VOCALS_GROUP, VOCALS_PRESET, tasks), id=VOCALS_PRESET,
                          label=vocals.get("label", "HTDemucs Fine-tuned")) if vocals else None)
        return {"dir": str(self.models_dir), "disk": disk, "defaults": self.catalogue.get("default"),
                "models": presets, "whisper": whisper, "vocalSeparator": separator, "other": self.other_files(),
                "importDirs": [str(d) for d in self.import_dirs], "tasks": [t.public() for t in tasks],
                "revision": self.revision}

    def other_files(self) -> List[Dict]:
        """Whatever lies in the cache besides the pinned files (unpinned -hf downloads, leftovers)."""
        known = self._known_files()
        known_dirs = {relpath.split("/", 1)[0] for relpath in known}
        found = []
        if not self.models_dir.is_dir():
            return found
        for entry in sorted(self.models_dir.iterdir()):
            if entry.name in known_dirs and entry.is_dir() and not entry.is_symlink():
                for path in sorted(entry.rglob("*")):
                    relpath = path.relative_to(self.models_dir).as_posix()
                    stem = relpath[:-5] if relpath.endswith(".part") else relpath
                    if path.is_file() and stem not in known:
                        found.append(self._entry(path, relpath))
            else:
                found.append(self._entry(entry, entry.name))
        return found

    @staticmethod
    def _entry(path: Path, relpath: str) -> Dict:
        try:
            if path.is_dir() and not path.is_symlink():
                size = sum(p.stat().st_size for p in path.rglob("*") if p.is_file() and not p.is_symlink())
                kind = "folder"
            else:
                size = path.lstat().st_size
                kind = "file"
            modified = path.lstat().st_mtime
        except OSError:
            size, kind, modified = 0, "file", 0
        return {"path": relpath, "kind": kind, "size": size, "modified": modified}

    # ---------------------------------------------------------------------------- downloads

    def _forget_old_tasks(self) -> None:
        now = time.time()
        for key in [k for k, t in self._tasks.items() if t.finished and now - t.finished > TASK_MEMORY]:
            del self._tasks[key]

    def tasks(self) -> List[Dict]:
        with self._lock:
            self._forget_old_tasks()
            return [t.public() for t in sorted(self._tasks.values(), key=lambda t: t.created, reverse=True)]

    def start(self, model: str, quant: str) -> Task:
        """Start downloading a preset quantization (or return the download already running)."""
        files = self.files(model, quant)
        with self._lock:
            running = self._task_for(model, quant)
            if running and running.active:
                return running
            task = Task(model, quant, files)
            self._tasks[task.id] = task
        threading.Thread(target=self._run, args=(task,), name="download-" + task.id, daemon=True).start()
        self.changes.bump()
        return task

    def cancel(self, task_id: str) -> bool:
        with self._lock:
            task = self._tasks.get(task_id)
        if not task or not task.active:
            return False
        task.cancel_event.set()
        return True

    def task(self, task_id: str) -> Optional[Task]:
        with self._lock:
            return self._tasks.get(task_id)

    def _file_lock(self, relpath: str) -> threading.Lock:
        with self._lock:
            return self._file_locks.setdefault(relpath, threading.Lock())

    def _run(self, task: Task) -> None:
        bump = Throttle(0.5)
        task.state, task.started = "running", time.time()
        self.changes.bump()
        base = 0
        try:
            for file in task.files:
                lock = self._file_lock(file.relpath)
                with lock:  # another task may be fetching the shared projector file
                    if task.cancel_event.is_set():
                        raise Cancelled()
                    if not self.in_cache(file):
                        source = self.local_source(file)
                        task.file, task.source = file.name, ("local" if source else "huggingface")
                        began, began_done = time.time(), None

                        def progress(done: int, size: int, base: int = base) -> None:
                            nonlocal began_done
                            if task.cancel_event.is_set():
                                raise Cancelled()
                            if began_done is None:
                                began_done = done
                            task.done = base + done
                            elapsed = time.time() - began
                            if elapsed > 1:
                                task.speed = (done - began_done) / elapsed
                            if bump():
                                self.changes.bump()

                        log.info("%s %s:%s %s", "copying" if source else "downloading", task.model, task.quant,
                                 file.name)
                        if source:
                            copy_verified(source, file, self.path(file), progress)
                        else:
                            self.downloader(file, self.path(file), progress)
                base += file.size
                task.done = base
            task.state = "done"
        except Cancelled:
            task.state = "cancelled"
        except (ModelError, OSError) as exc:
            task.state, task.error = "failed", str(exc)
            log.warning("download %s:%s failed: %s", task.model, task.quant, exc)
        except Exception as exc:  # noqa: BLE001 - a download thread must report, not vanish
            task.state, task.error = "failed", "internal error: %s" % exc
            log.exception("download %s:%s", task.model, task.quant)
        finally:
            task.finished = time.time()
            self.revision += 1
            task.finished_event.set()
            self.changes.bump()

    def ensure(self, model: str, quant: str, *, offline: bool, status, transfer=None) -> List[Path]:
        """The cache paths of a preset for a job, downloading it first when needed.

        ``status`` gets ``report``/``log`` calls and raises Cancelled when the job is cancelled;
        the download itself goes on then (it is listed among the models and can be cancelled there).
        """
        files = self.files(model, quant)
        missing = [f for f in files if not self.in_cache(f)]
        if missing:
            if offline and not all(self.local_source(f) for f in missing):
                if model in (WHISPER_GROUP, VOCALS_GROUP):
                    raise ModelError(f"{missing[0].name} is missing and model downloads are disabled")
                raise ModelError("%s:%s is not installed and downloads are off (offline). "
                                 "Download it on the Models page first." % (model, quant))
            task = self.start(model, quant)
            status.log("%s:%s is not installed: %s %.1f GB" % (
                model, quant, "copying" if all(self.local_source(f) for f in missing) else "downloading",
                sum(f.size for f in missing) / 1e9))
            remaining_in_stage = getattr(status, "remaining_in_stage", None)
            while not task.finished_event.wait(0.5):
                if transfer:
                    transfer(task.done, task.total)
                else:
                    status.report(3 + int(8 * task.fraction), "download-model")
                if remaining_in_stage and task.speed > 0:
                    remaining_in_stage(max(0, task.total - task.done) / task.speed)
            if task.state != "done":
                raise ModelError("%s:%s could not be installed: %s" % (model, quant, task.error or task.state))
        return [self.path(f) for f in files]

    # ---------------------------------------------------------------------------- deletion

    def _busy_with(self, relpaths: Iterable[str]) -> bool:
        wanted = set(relpaths)
        with self._lock:
            return any(t.active and wanted & {f.relpath for f in t.files} for t in self._tasks.values())

    def delete(self, model: str, quant: str) -> List[str]:
        """Remove an installed (or partly downloaded) quantization; the shared projector file
        stays while another quantization of the same model is installed."""
        files = self.files(model, quant)
        main, extra = files[0], files[1:]
        others = [q for q in chp_store.quantizations(self.preset(model)) if q != quant]
        keep_extra = any(self.in_cache(self.files(model, q)[0]) for q in others)
        targets = [main] + ([] if keep_extra else extra)
        if self._busy_with(f.relpath for f in targets):
            raise InUse("%s:%s is being downloaded; cancel the download first" % (model, quant))
        paths = [self.path(f) for f in targets]
        problem = self.free_files(paths)
        if problem:
            raise InUse(problem)
        return self._delete_files(paths)

    def delete_audio_model(self, model: str, quant: str) -> List[str]:
        files = self.files(model, quant)
        with self._lock:
            task = self._task_for(model, quant)
            if self._audio_in_use[model, quant]:
                raise InUse("a conversion is using this audio model")
            if task and task.active:
                raise InUse("this audio model is being downloaded; cancel the download first")
            return self._delete_files([self.path(file) for file in files])

    def _delete_files(self, paths: List[Path]) -> List[str]:
        removed = []
        for path in paths:
            for candidate in (path, path.with_name(path.name + ".part")):
                if candidate.exists():
                    candidate.unlink()
                    removed.append(candidate.relative_to(self.models_dir).as_posix())
            self._prune(path.parent)
        self.revision += 1
        self.changes.bump()
        return removed

    def delete_other(self, relpath: str) -> None:
        listed = {entry["path"]: entry for entry in self.other_files()}
        if relpath not in listed:
            raise ModelError("%r is not an unlisted cache entry" % relpath)
        path = (self.models_dir / relpath)
        problem = self.free_files([path])
        if problem:
            raise InUse(problem)
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()
        self._prune(path.parent)
        self.revision += 1
        self.changes.bump()

    def _prune(self, folder: Path) -> None:
        """Remove empty folders up to (not including) the cache folder."""
        try:
            while folder != self.models_dir and self.models_dir in folder.parents and not any(folder.iterdir()):
                folder.rmdir()
                folder = folder.parent
        except OSError:
            pass

