"""What the machine can run: memory, GPUs, and which model and quantization fits.

The memory a model needs is estimated from its files: the weights and the projector, plus the
context (KV cache) and llama.cpp's work buffers. The estimate is rough on purpose (the
architecture decides the KV cache size); it only has to tell "fits in the GPU" from "spills
into system memory" from "does not run at all". llama-server is started with ``-ngl auto``, so a
model that does not fit in the GPU still runs, partly on the CPU and much slower.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

from pic2chp_core import llm
from pic2chp_core import models as chp_store

GB = 1000 ** 3
MIB = 1024 ** 2
OVERHEAD = 1.0 * GB  # context of 16k tokens and compute buffers
OVERHEAD_SHARE = 0.05
VRAM_USABLE = 0.95  # the driver and the desktop keep some
RAM_USABLE = 0.75  # the service, Audiveris and the system need the rest


def _read_int(path: str) -> Optional[int]:
    try:
        text = Path(path).read_text().strip()
    except OSError:
        return None
    return int(text) if text.isdigit() else None


def memory(meminfo: str = "/proc/meminfo", cgroup: str = "/sys/fs/cgroup") -> Dict[str, Optional[int]]:
    """Total and available system memory in bytes; a container's memory limit counts as total."""
    values: Dict[str, int] = {}
    try:
        for line in Path(meminfo).read_text().splitlines():
            key, _, rest = line.partition(":")
            parts = rest.split()
            if parts and parts[0].isdigit():
                values[key] = int(parts[0]) * 1024
    except OSError:
        pass
    total, available = values.get("MemTotal"), values.get("MemAvailable")
    limit = _read_int(cgroup + "/memory.max") or _read_int(cgroup + "/memory/memory.limit_in_bytes")
    if limit and total and limit < total:
        used = _read_int(cgroup + "/memory.current") or _read_int(cgroup + "/memory/memory.usage_in_bytes")
        total = limit
        available = max(0, limit - used) if used is not None else min(available or limit, limit)
    return {"total": total, "available": available}


def cpu_count() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def describe(devices: Sequence[llm.Device], device_setting: str = "auto",
             ram: Optional[Dict[str, Optional[int]]] = None, cpus: Optional[int] = None) -> Dict:
    """The machine as the model choice sees it: the GPUs a job would use and the system memory."""
    try:
        chosen = llm.select_devices(device_setting or "auto", devices)
    except llm.ServerError:
        chosen = []
    ram = ram if ram is not None else memory()
    return {"gpus": [d._asdict() for d in chosen], "otherGpus": [d._asdict() for d in devices if d not in chosen],
            "vram": sum(d.total_mib for d in chosen) * MIB, "vramFree": sum(d.free_mib for d in chosen) * MIB,
            "ram": ram.get("total"), "ramAvailable": ram.get("available"),
            "cpus": cpus if cpus is not None else cpu_count(), "device": device_setting or "auto"}


def need(sizes: Sequence[int]) -> int:
    """Estimated memory to run a model whose files have these sizes."""
    weights = sum(sizes)
    return int(weights * (1 + OVERHEAD_SHARE) + OVERHEAD)


def fit(required: int, machine: Mapping) -> str:
    """gpu: all in the GPU; mixed: partly in system memory (slow); cpu: no GPU, system memory;
    no: too large; unknown: the memory is not known."""
    vram = machine.get("vram") or 0
    ram = machine.get("ram")
    ram_budget = ram * RAM_USABLE if ram else None
    if vram and required <= vram * VRAM_USABLE:
        return "gpu"
    if ram_budget is None:
        return "mixed" if vram else "unknown"
    if vram:
        return "mixed" if required <= vram * VRAM_USABLE + ram_budget else "no"
    return "cpu" if required <= ram_budget else "no"


def quant_fit(preset: Mapping, quant: str, machine: Mapping) -> Dict:
    files = chp_store.preset_files(dict(preset), quant)
    required = need([f.size for f in files])
    return {"need": required, "fit": fit(required, machine)}


def _candidates(catalogue: Mapping, device: str) -> List[str]:
    listed = (catalogue.get("recommend") or {}).get(device)
    if listed:
        return list(listed)
    name = (catalogue.get("default") or {}).get(device)
    preset = catalogue["models"].get(name or "")
    return ["%s:%s" % (name, preset["quant"][device])] if preset else []


def recommend(catalogue: Mapping, machine: Mapping) -> Optional[Dict]:
    """The first candidate of the catalogue's ``recommend`` list (best first) that fits.

    With a GPU: the first that fits in it entirely; without one (or when none fits): the first of
    the CPU list that fits in system memory.
    """
    attempts = (("gpu", ("gpu",)),) if machine.get("vram") else ()
    for device, accepted in attempts + (("cpu", ("cpu", "mixed", "unknown")),):
        for candidate in _candidates(catalogue, device):
            name, _, quant = candidate.partition(":")
            preset = catalogue["models"].get(name)
            if not preset or quant not in (preset.get("files") or {}):
                continue
            estimate = quant_fit(preset, quant, machine)
            if estimate["fit"] in accepted:
                return {"model": name, "quant": quant, "label": preset.get("label") or name,
                        "on": device, **estimate}
    return None
