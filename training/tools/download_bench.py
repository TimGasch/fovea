"""Download public grounding benchmarks (ScreenSpot-v2, ScreenSpot-Pro) from Hugging Face into data/bench/.

Plain urllib (no extra packages); the tree listing is paginated via the Link header. Existing files with
the right size are skipped, so the script can be re-run after an interruption.
"""

import json
import re
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SETS = {"screenspot_v2": "OS-Copilot/ScreenSpot-v2", "screenspot_pro": "likaixin/ScreenSpot-Pro"}
ROOT = Path("data/bench")


def tree(repo):
    url = f"https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true&limit=1000"
    while url:
        with urllib.request.urlopen(url, timeout=60) as r:
            yield from json.load(r)
            m = re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get("Link", ""))
            url = m.group(1) if m else None


def fetch(repo, path, size, dst, tries=5):
    for k in range(tries):
        try:
            return _fetch(repo, path, size, dst)
        except OSError as e:  # timeouts / resets: retry
            if k == tries - 1:
                raise
            print("  retry", path, type(e).__name__, flush=True)


def _fetch(repo, path, size, dst):
    if dst.exists() and dst.stat().st_size == size:
        return 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{urllib.request.quote(path)}"
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.replace(dst)
    return size


def main():
    for name, repo in SETS.items():
        files = [f for f in tree(repo) if f.get("type") == "file"
                 and not f["path"].endswith((".DS_Store", ".html", ".gitattributes"))]
        total = sum(f.get("size", 0) for f in files)
        print(f"{name}: {len(files)} files, {total / 1e9:.2f} GB", flush=True)
        with ThreadPoolExecutor(6) as ex:
            done = 0
            for k, n in enumerate(ex.map(lambda f: fetch(repo, f["path"], f.get("size", 0), ROOT / name / f["path"]), files), 1):
                done += n
                if k % 200 == 0:
                    print(f"  {k}/{len(files)} files, {done / 1e9:.2f} GB", flush=True)
        for z in (ROOT / name).glob("*.zip"):
            out = ROOT / name / z.stem
            if not out.exists():
                print("  unzip", z.name, flush=True)
                zipfile.ZipFile(z).extractall(out)
        print(f"{name} done", flush=True)


if __name__ == "__main__":
    sys.exit(main())
