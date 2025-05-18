"""Check the raw downloads against the trades used for the reported results.

The hash is over the decompressed JSON lines in their stored order, so it is
independent of the gzip headers but pins the row order that the segmentation
fit depends on.
"""
import gzip
import hashlib
import sys
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "raw"
EXPECTED = {
    "PRES-2024-DJT.jsonl.gz": "41a57ba656cadc61db5b0635970496d3487a8bb67fbc9af5628ca6ac7aedc361",
    "PRES-2024-KH.jsonl.gz": "2455cadb66a6142013f29b6314648e1114b9192ec17de220f0d4d4868478b1c0",
}


def digest(path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        lines = [line.rstrip("\n") for line in fh]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


if __name__ == "__main__":
    bad = 0
    for name, want in EXPECTED.items():
        got = digest(RAW / name)
        print(f"{name}: {'ok' if got == want else 'DIFFERENT ' + got}")
        bad += got != want
    if bad:
        print("Raw trades differ from those used for the reported results.", file=sys.stderr)
        sys.exit(1)
