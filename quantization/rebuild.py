"""Build the exact integer tensors from an authorized BF16 checkpoint and fitted scales."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify import PINS, check_source, check_fit, check_model, check_file, sha


def build(checkpoint, fit, output):
    check_fit(fit)
    check_source(checkpoint)

    import numpy as np
    import torch
    from checkpoint import Checkpoint
    from enrol import enrol, canonical, write_params
    from prime import overlay

    torch.set_num_threads(4)
    calibration = json.loads((fit / "calibration.json").read_text())
    bos = json.loads((fit / "bos.json").read_text())
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent, prefix=".quantize-") as tmp:
        stage = Path(tmp) / "model"
        enrol(Checkpoint(checkpoint), calibration, stage, 131072,
              residual_fraction=10, bos_fit=bos)
        manifest = stage / "manifest.json"
        check_file(manifest, PINS["s_manifest"])
        hashes = json.loads(manifest.read_text())
        for name in hashes:
            if name.endswith(".npz") and name != "shared.npz":
                with np.load(stage / name, allow_pickle=False) as archive:
                    params = overlay(dict(archive), "prime")
                write_params(stage / name, params)
                hashes[name] = sha(stage / name)
        manifest.write_bytes(canonical(hashes))
        check_model(stage)
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)
    print("Verified integer model", output, PINS["sp_manifest"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Local BF16 directory")
    parser.add_argument("fit", type=Path, help="Directory containing calibration.json and bos.json")
    parser.add_argument("output", type=Path, help="New ST_MODEL_DIR")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory.")
    build(args.checkpoint, args.fit, args.output)
