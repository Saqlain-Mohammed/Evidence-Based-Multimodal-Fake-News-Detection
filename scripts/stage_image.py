"""Stage noncommercial V6 weights into the deployment bundle without tracking them."""
from hashlib import file_digest
from pathlib import Path
from shutil import copyfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/public/image-v5/detectra.onnx"
DEST = ROOT / "models/public/image_ai/detectra.onnx"
EXPECTED = "b5bd0fd699469b721b00f6a5626a2616b2b0a34283eece124d90451147ab7fc6"

if __name__ == "__main__":
    with SOURCE.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != EXPECTED:
            raise SystemExit("Unexpected Detectra checkpoint")
    copyfile(SOURCE, DEST)
    print("Verified and staged Detectra for ClaimVen V6.")
