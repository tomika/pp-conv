#!/usr/bin/env python3
"""Download the pinned third-party files listed in deps.json and verify their SHA-256.

    python3 packaging/fetch.py --dest DIR --platform linux-x86_64 audiveris tessdata-hun ...

Used by the Dockerfile. Prints the local path of each file. Files already present with the
right hash are not downloaded again; with PP_BUILD_OFFLINE=1 nothing is downloaded at all.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

DEPS = Path(__file__).resolve().with_name("deps.json")


def entry(name: str, platform: str) -> dict:
    try:
        files = json.loads(DEPS.read_text(encoding="utf-8"))["artifacts"][name]["files"]
    except KeyError:
        raise SystemExit("deps.json has no artifact %r" % name)
    found = files.get(platform) or files.get("any")
    if not found:
        raise SystemExit("deps.json: %s has no file for %s" % (name, platform))
    return found


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def registry_token(url: str) -> str:
    """The anonymous pull token a layer of a public ghcr.io image needs; "" for other URLs."""
    parts = urllib.parse.urlsplit(url)
    if parts.netloc != "ghcr.io" or "/blobs/" not in parts.path:
        return ""
    repository = parts.path[len("/v2/"):].partition("/blobs/")[0]
    address = "https://ghcr.io/token?scope=repository:%s:pull" % repository
    with urllib.request.urlopen(address, timeout=120) as response:
        return json.load(response)["token"]


def fetch(name: str, platform: str, dest: Path) -> Path:
    """Return the verified local copy of artifact ``name`` for ``platform``."""
    pinned = entry(name, platform)
    filename = urllib.parse.unquote(pinned["url"].rsplit("/", 1)[1])
    target = dest / filename
    if target.is_file() and sha256(target) == pinned["sha256"]:
        return target
    if os.environ.get("PP_BUILD_OFFLINE") == "1":
        raise SystemExit("Offline build needs a verified cached file: %s" % target)
    dest.mkdir(parents=True, exist_ok=True)
    print("fetch: %s" % pinned["url"], file=sys.stderr, flush=True)
    request = urllib.request.Request(pinned["url"], headers={"User-Agent": "pp-conv-build"})
    token = registry_token(pinned["url"])
    if token:  # not for the storage server the registry redirects to
        request.add_unredirected_header("Authorization", "Bearer " + token)
    with tempfile.TemporaryDirectory(dir=dest) as work:
        part = Path(work) / filename
        with urllib.request.urlopen(request, timeout=120) as response, part.open("wb") as out:
            shutil.copyfileobj(response, out, 1 << 20)
        actual = sha256(part)
        if actual != pinned["sha256"]:
            raise SystemExit("SHA-256 mismatch for %s\n  expected %s\n  actual   %s"
                             % (pinned["url"], pinned["sha256"], actual))
        os.replace(part, target)
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="+", help="artifact names from deps.json")
    parser.add_argument("--dest", required=True, help="download folder")
    parser.add_argument("--platform", default="any", help="e.g. linux-x86_64 (default: any)")
    args = parser.parse_args()
    for name in args.names:
        print(fetch(name, args.platform, Path(args.dest)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
