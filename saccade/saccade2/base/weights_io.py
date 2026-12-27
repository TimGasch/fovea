"""Reads the safetensors files of this repository (no pickle)."""
import json
from safetensors import safe_open


def load(path, **_):
    out = {}
    with safe_open(str(path), "pt") as f:
        out.update(json.loads((f.metadata() or {}).get("extra", "{}")))
        for key in f.keys():
            group, name = key.split("/", 1)
            (out.setdefault(group, {}) if group != "-" else out)[name] = f.get_tensor(key)
    return out
