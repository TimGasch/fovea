import json

def _names(path):
    return {line.strip().replace("\\", "/").split("/")[-1].casefold()
            for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()}


def validate_windows(folder, allowed, held):
    """Check actual cached rows, even when the source manifests have since changed."""
    import numpy as np

    # train_names.txt is the full OS-Atlas Windows name list (it *contains* the 400 hold names; the builder
    # tools/build_osatlas_win.py drops hold names when writing train rows). So the lists are not disjoint by
    # design; what matters is that no cached train row is a held-out screenshot.
    if not allowed or not held or not held <= allowed:
        raise ValueError("Invalid Windows name lists (empty, or hold names missing from the full list)")
    offsets = np.load(folder / "meta_off.npy", mmap_mode="r")
    blob = np.load(folder / "meta_blob.npy", mmap_mode="r")
    count = 0
    for start, stop in zip(offsets[:-1], offsets[1:]):
        row = json.loads(bytes(blob[start:stop]))
        if row["split"] != "train":
            continue
        name = row["png"].replace("\\", "/").split("/")[-1].casefold()
        if name not in allowed or name in held:
            raise ValueError("A win2 training row is outside train_names.txt or held out")
        count += 1
    if not count:
        raise ValueError("No win2 training rows")
    return count


