"""Resumable Hugging Face dataset downloader (plain urllib).

  python tools/download_hf.py <repo> <dest_dir> <path-or-prefix> [<path-or-prefix> ...] [--jobs N]

Each argument selects files whose repo path equals it or starts with it. Files are written as <dest>/<path>.part
and resumed with HTTP Range requests after an interruption; finished files keep their size check.
"""

import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def tree(repo):
    url = f"https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true&limit=1000"
    while url:
        with urllib.request.urlopen(url, timeout=60) as r:
            yield from json.load(r)
            m = re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get("Link", ""))
            url = m.group(1) if m else None


def fetch(repo, path, size, dst: Path, log):
    if dst.exists() and dst.stat().st_size == size:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{urllib.request.quote(path)}"
    for attempt in range(200):
        have = part.stat().st_size if part.exists() else 0
        if have >= size:
            break
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
            with urllib.request.urlopen(req, timeout=120) as r, open(part, "ab" if have else "wb") as f:
                if have and r.status != 206:  # server ignored the range: start over
                    f.truncate(0)
                t0, n = time.time(), 0
                while chunk := r.read(4 << 20):
                    f.write(chunk)
                    n += len(chunk)
                    if time.time() - t0 > 60:
                        log(f"{path}: {(have + n) / 1e9:.1f}/{size / 1e9:.1f} GB, {n / (time.time() - t0) / 1e6:.0f} MB/s")
                        have, n, t0 = have + n, 0, time.time()
        except OSError as e:
            log(f"{path}: retry {attempt} after {type(e).__name__}")
            time.sleep(min(60, 5 * (attempt + 1)))
    part.replace(dst)
    log(f"{path}: done")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    jobs = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--jobs=")), 4))
    repo, dest, sel = args[0], Path(args[1]), args[2:]
    files = [f for f in tree(repo) if f.get("type") == "file" and any(f["path"] == s or f["path"].startswith(s) for s in sel)]
    print(f"{len(files)} files, {sum(f.get('size', 0) for f in files) / 1e9:.1f} GB -> {dest}", flush=True)

    def log(m):
        print(time.strftime("%H:%M:%S"), m, flush=True)

    with ThreadPoolExecutor(jobs) as ex:
        list(ex.map(lambda f: fetch(repo, f["path"], f.get("size", 0), dest / f["path"], log), files))
    print("all done", flush=True)


if __name__ == "__main__":
    main()
