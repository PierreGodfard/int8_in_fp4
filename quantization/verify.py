"""Verify local files against the frozen model using only the standard library."""
import argparse
import hashlib
import json
from pathlib import Path

PINS = json.loads(Path(__file__).with_name("pins.json").read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_file(path, digest):
    if sha(path) != digest:
        raise ValueError(f"Unexpected file contents in {path}")


def check_source(checkpoint):
    for name, digest in PINS["sources"].items():
        check_file(checkpoint / name, digest)


def check_fit(folder):
    for name in ("calibration", "bos"):
        check_file(folder / (name + ".json"), PINS[name])


def check_model(folder):
    manifest = folder / "manifest.json"
    check_file(manifest, PINS["sp_manifest"])
    for name, digest in json.loads(manifest.read_text()).items():
        check_file(folder / name, digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    check_model(parser.parse_args().model)
    print("Verified the frozen integer manifest and all tensors.")
