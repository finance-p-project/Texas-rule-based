"""Verify the common engine is unmodified, pinned to the upstream PR #12 code."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[1]
ENGINE_COMMIT="5bd68f7836511b18dda26f8630dfd72d0eb4bb0f"
def check_engine():
    m=json.loads((ROOT/"engine_manifest.json").read_text())
    for name,expect in m["git_blobs"].items():
        b=(ROOT/name).read_bytes()
        got=hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()
        if got!=expect:raise RuntimeError(f"Engine changed: {name}. Use the agreed upstream version.")
    return m["commit"]
