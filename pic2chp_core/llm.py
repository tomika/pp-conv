"""Runs llama.cpp's ``llama-server`` for one model and sends pictures to it."""
from __future__ import annotations

import base64
import io
import json
import os
import re
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence


WSL_GPU_LIBS = "/usr/lib/wsl/lib"  # WSL2 GPU passthrough: libcuda.so lives here


class ServerError(RuntimeError):
    pass


def find_server() -> Optional[str]:
    explicit = os.environ.get("PIC2CHP_LLAMA_SERVER")
    if explicit:
        return explicit if Path(explicit).is_file() else None
    return shutil.which("llama-server") or ("/app/llama-server" if Path("/app/llama-server").is_file() else None)


def server_environment(exe: str) -> Dict[str, str]:
    """llama-server loads its backend plugins from its own folder; with WSL2 GPU passthrough
    (Podman's /dev/dxg, wslc and Docker's --gpus) libcuda lives in /usr/lib/wsl/lib."""
    env = dict(os.environ)
    paths = [str(Path(exe).resolve().parent)] + env.get("LD_LIBRARY_PATH", "").split(os.pathsep)
    if Path(WSL_GPU_LIBS).is_dir():
        paths.append(WSL_GPU_LIBS)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(dict.fromkeys(path for path in paths if path))
    return env


class Device(NamedTuple):
    name: str  # llama.cpp's name, e.g. CUDA0 or Vulkan0; what --device takes
    backend: str  # cuda, vulkan, metal, hip, ...
    description: str
    total_mib: int
    free_mib: int


# Which backend serves a GPU that several backends can drive (an NVIDIA card is both
# CUDA and Vulkan): the first of these that is present.
BACKEND_PREFERENCE = ("metal", "cuda", "hip", "vulkan", "sycl", "opencl")
BACKEND_ALIASES = {"rocm": "hip"}
PLUGIN_NAME = re.compile(r"^(?:lib)?ggml-(%s)(?![a-z])" % "|".join(BACKEND_PREFERENCE))


def backend_of(device_name: str) -> str:
    word = re.match(r"[A-Za-z]+", device_name)
    name = word.group(0).lower() if word else device_name.lower()
    return BACKEND_ALIASES.get(name, name)


def parse_devices(listing: str) -> List[Device]:
    """The offload devices of ``llama-server --list-devices`` that have memory of their own."""
    devices = []
    section = listing.partition("Available devices:")[2]
    for line in section.splitlines():
        found = re.match(r"^\s*(\S+?):\s+(.*?)\s+\((\d+) MiB, (\d+) MiB free\)\s*$", line)
        # Some CPU acceleration backends are listed too, with no device memory.
        if found and int(found.group(3)) > 0:
            devices.append(Device(found.group(1), backend_of(found.group(1)), found.group(2),
                                  int(found.group(3)), int(found.group(4))))
    return devices


def list_devices() -> List[Device]:
    """Ask the actual llama-server backends which offload devices they can use."""
    exe = find_server()
    if not exe:
        return []
    try:
        result = subprocess.run([exe, "--list-devices"], capture_output=True, timeout=60,
                                env=server_environment(exe))
    except (OSError, subprocess.TimeoutExpired):
        return []
    if result.returncode:
        return []
    return parse_devices(result.stdout.decode("utf-8", "replace"))


def bundled_backends() -> Optional[List[str]]:
    """GPU backends that ship as plugins beside llama-server; None when it is not found.

    llama.cpp loads each ``ggml-<backend>`` library when it starts and quietly skips one whose
    driver is missing, so this says what the package contains, not what this machine can run.
    """
    exe = find_server()
    if not exe:
        return None
    found = set()
    for file in Path(exe).resolve().parent.iterdir():
        match = PLUGIN_NAME.match(file.name)
        if match:
            found.add(match.group(1))
    return [name for name in BACKEND_PREFERENCE if name in found]


def select_devices(request: str, devices: Sequence[Device]) -> List[Device]:
    """The devices to offload to for ``--device``; an empty list means the CPU.

    ``auto``: the GPUs of the best backend, else the CPU. ``gpu``: the same, but an error without a
    GPU. ``cuda``, ``vulkan``, ...: that backend only (two backends on one card must not both be used).
    """
    if request == "cpu":
        return []
    if request in ("auto", "gpu"):
        for backend in BACKEND_PREFERENCE:
            chosen = [d for d in devices if d.backend == backend]
            if chosen:
                return chosen
        others = sorted({d.backend for d in devices})
        if others:
            return [d for d in devices if d.backend == others[0]]
        if request == "auto":
            return []
        raise ServerError("no GPU found by llama-server (use --device cpu or --device auto)")
    chosen = [d for d in devices if d.backend == request]
    if not chosen:
        present = sorted({d.backend for d in devices})
        raise ServerError("no %s device found by llama-server (found: %s)" % (request, ", ".join(present) or "none"))
    return chosen


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class Server:
    def __init__(self, *, model: str, devices: Sequence[str], ctx: int, threads: Optional[int],
                 extra_args: List[str], log_path: Path, cache_dir: Optional[str] = None,
                 offline: bool = False, mmproj: Optional[str] = None):
        """``model``: "repo:quant" for Hugging Face, or a path to a local .gguf file.

        ``devices``: llama.cpp device names to offload to; none means the CPU only.
        """
        exe = find_server()
        if not exe:
            raise ServerError("llama-server not found (set PIC2CHP_LLAMA_SERVER)")
        self.port = _free_port()
        self.log_path = log_path
        cmd = [exe, "--host", "127.0.0.1", "--port", str(self.port), "-c", str(ctx), "-np", "1"]
        cmd += ["--device", ",".join(devices), "-ngl", "auto"] if devices else ["--device", "none", "-ngl", "0"]
        if Path(model).is_file():
            cmd += ["-m", model]
            if mmproj:
                cmd += ["--mmproj", mmproj]
        else:
            cmd += ["-hf", model]
        if threads:
            cmd += ["-t", str(threads)]
        if offline:
            cmd += ["--offline"]
        cmd += extra_args
        env = server_environment(exe)
        if cache_dir:
            env["LLAMA_CACHE"] = cache_dir
        self.cmd = cmd
        self._log = open(log_path, "w", encoding="utf-8", errors="replace")
        self._log.write("$ " + " ".join(cmd) + "\n")
        self._log.flush()
        try:
            self.proc = subprocess.Popen(cmd, stdout=self._log, stderr=subprocess.STDOUT,
                                         env=env)
        except OSError as exc:
            self._log.close()
            raise ServerError("could not start llama-server: %s" % exc) from exc

    def _tail(self, lines: int = 25) -> str:
        try:
            text = self.log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        return "\n".join(text.splitlines()[-lines:])

    def wait_ready(self, timeout: float = 3600.0, progress=None) -> float:
        """Blocks until the model is loaded (the first run downloads it)."""
        start = time.time()
        last_note = start
        while True:
            if self.proc.poll() is not None:
                raise ServerError("llama-server exited with code %s:\n%s" % (self.proc.returncode, self._tail()))
            try:
                with urllib.request.urlopen("http://127.0.0.1:%d/health" % self.port, timeout=5) as resp:
                    if resp.status == 200:
                        return time.time() - start
            except (urllib.error.URLError, OSError):
                pass
            if time.time() - start > timeout:
                self.stop()
                raise ServerError("llama-server did not become ready in %ds:\n%s" % (timeout, self._tail()))
            if progress and time.time() - last_note > 30:
                last_note = time.time()
                progress("still loading/downloading the model (%ds)" % (last_note - start))
            time.sleep(0.5)

    def chat(self, image_png: Optional[bytes], prompt: str, *, system: Optional[str] = None, schema=None,
             max_tokens: int = 4096, temperature: float = 0.0, timeout: float = 1800.0,
             progress=None) -> Dict:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        if image_png is None:
            messages.append({"role": "user", "content": prompt})
        else:
            url = "data:image/png;base64," + base64.b64encode(image_png).decode("ascii")
            messages.append({"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": prompt},
            ]})
        payload = {"messages": messages, "temperature": temperature, "max_tokens": max_tokens,
                   "cache_prompt": False}
        if schema:
            payload["response_format"] = {"type": "json_schema", "json_schema": {"name": "sections", "schema": schema}}
        if progress:
            payload.update(stream=True, return_progress=True, timings_per_token=True,
                           stream_options={"include_usage": True})
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % self.port, data=body,
                                         headers={"Content-Type": "application/json"})
        start = time.time()
        try:
            with urllib.request.urlopen(request, timeout=timeout) as resp:
                if progress:
                    result = _stream_reply(resp, progress, max_tokens)
                    result["seconds"] = time.time() - start
                    return result
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise ServerError("llama-server HTTP %s: %s" % (exc.code, exc.read().decode("utf-8", "replace")[:2000]))
        except (urllib.error.URLError, OSError) as exc:
            raise ServerError("llama-server request failed: %s\n%s" % (exc, self._tail()))
        choice = data["choices"][0]
        return {
            "text": choice["message"].get("content") or "",
            "finish": choice.get("finish_reason"),
            "seconds": time.time() - start,
            "usage": data.get("usage", {}),
            "timings": data.get("timings", {}),
        }

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self._log.close()

    def __enter__(self) -> "Server":
        return self

    def __exit__(self, *exc) -> None:
        self.stop()


def png_bytes(image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _stream_reply(response, progress, max_tokens: int) -> Dict:
    """Read llama-server's SSE delta stream, including its separate final usage event."""
    parts = []
    finish = None
    usage = {}
    timings = {}
    for raw in response:
        if not raw.startswith(b"data:"):
            continue
        data = raw[5:].strip()
        if data == b"[DONE]":
            if finish is None:
                break
            return {"text": "".join(parts), "finish": finish, "usage": usage, "timings": timings}
        event = json.loads(data)
        if event.get("error"):
            raise ServerError("llama-server: %s" % event["error"])
        prompt = event.get("prompt_progress") or {}
        if prompt.get("total"):
            progress("prompt", prompt["processed"], prompt["total"])
        timings = event.get("timings") or timings
        if timings.get("predicted_n"):
            progress("generate", timings["predicted_n"], max_tokens)
        usage = event.get("usage") or usage
        for choice in event.get("choices", []):
            delta = choice.get("delta") or {}
            if delta.get("content"):
                parts.append(delta["content"])
            finish = choice.get("finish_reason") or finish
    raise ServerError("llama-server stopped streaming before the answer was complete")

