"""Exercise the frozen model checks with tiny temporary files, without PyTorch."""
import ast
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "quantization"))
import verify
from rebuild import build


def rejected(func, *args):
    try:
        func(*args)
    except ValueError:
        return
    raise AssertionError("Changed input accepted")


def test():
    for source in (ROOT / "src").glob("*/format_s/model.py"):
        assignments = [n.value.value for n in ast.parse(source.read_text()).body
                       if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                       and n.targets[0].id == "MANIFEST"]
        assert assignments == [verify.PINS["sp_manifest"]], source
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        tensor = folder / "small.npy"
        tensor.write_bytes(b"test payload")
        manifest = folder / "manifest.json"
        manifest.write_text(json.dumps({tensor.name: verify.sha(tensor)}))
        rejected(verify.check_model, folder)
        verify.PINS = dict(verify.PINS, sp_manifest=verify.sha(manifest))
        verify.check_model(folder)
        tensor.write_bytes(b"changed")
        rejected(verify.check_model, folder)
        manifest.write_text(json.dumps({tensor.name: verify.sha(tensor)}))
        rejected(verify.check_model, folder)
        (folder / "calibration.json").write_text("{}")
        rejected(build, folder, folder, folder / "output")
        assert not (folder / "output").exists()
    print("Verified engine manifest pins and rejection of altered tensors, manifests and scales.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Checks require Python without -O")
    test()
