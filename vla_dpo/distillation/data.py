"""Deterministic artifact I/O shared by English BC preparation and training."""
import hashlib
import json
SEED = 32903

def put(path, value):
    data = json.dumps(
        value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
    )
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(data + "\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
        return h.hexdigest()
