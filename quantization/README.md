# Rebuilding the integer checkpoint

The serving engines take the same integer model. This directory contains the code that converts Llama 3.1 8B Instruct from BF16 to that model. The [expected hashes](pins.json) identify the exact source files, fitted scales, intermediate manifest and final manifest. Keep checkpoint files and calibration data outside the repository.

**If you have the integer checkpoint already**, run the following from the repository root with Python 3.11 or newer. This check reads the manifest and every listed file using only the standard library.

```bash
python3 -IB quantization/verify.py "$ST_MODEL_DIR"
```

Then continue with [the serving instructions](../REPRODUCE.md#3-supply-the-assets-and-build-the-exact-services).

## Convert from BF16

Set the following absolute paths in your shell.

| Variable | Contents |
|---|---|
| `BF16_MODEL` | Authorized local [BF16 snapshot](https://huggingface.co/NousResearch/Meta-Llama-3.1-8B-Instruct/tree/d10aef7999a2b5ba950ab3974312feeedbfe0b77) with the config, index and four weight shards listed in [pins.json](pins.json). |
| `FIT` | Private directory containing the frozen `calibration.json` and `bos.json` files. For the procedure to regenerate these, see below. |
| `ST_MODEL_DIR` | New directory for the integer model on a filesystem with space for the converted tensors. |

Use the [recorded environment](../REPRODUCE.md#2-prepare-one-gpu) with NumPy, PyTorch and safetensors. The conversion with existing scales runs on the CPU. It reads local inputs only.

```bash
set -euo pipefail
umask 077
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
python3 -IBu quantization/rebuild.py "$BF16_MODEL" "$FIT" "$ST_MODEL_DIR"
python3 -IB quantization/verify.py "$ST_MODEL_DIR"
```

[Enrollment](enrol.py) rotates and quantizes the weights, chooses the per-row shifts and writes the integer lookup tables. After checking this intermediate model, the [coefficient reduction](prime.py) removes redundant powers of two and applies the frozen precision rule. The builder moves the output into place only after checking the final manifest and tensors. Both serving engines check that same identity. The later [GPU plan search](../calibration/) only selects kernels for these tensors.

## Optional scale fitting

The release includes the fitting recipe. It excludes the calibration text, rendered tokens, fitted values and model assets. Use an empty private working directory and a local copy of the exact tokenizer including the chat template. The commands below require the dataset sources in [materialise_v1.py](materialise_v1.py) to be available at their recorded revisions. The first step reads those external datasets through Hugging Face Hub. Run it before enabling offline mode, with PyArrow and huggingface_hub installed. The second step uses Transformers and NumPy. The last step requires CUDA and sufficient GPU memory for a full layer over the calibration corpus.

```bash
set -euo pipefail
umask 077
ROOT="$PWD"
FIT="$(mktemp -d)"
(cd "$FIT" && python3 -IB "$ROOT/quantization/materialise_v1.py")
python3 -IB quantization/render.py "$EXACT_TOKENIZER" "$FIT"
python3 -IBu quantization/fit.py "$BF16_MODEL" "$FIT"
```

[Rendering](render.py) checks the text digest and applies the fixed template date. [Fitting](fit.py) uses FP32 for the independent calibration sequences, excluding position zero from the ordinary scales. [Position zero](bos_profile.py) gets a separate refinement. Use the resulting `FIT` directory in the conversion commands above.

The scripts check the frozen hashes at each stage. Changes in libraries, GPU reductions, tokenizer behavior or archive serialization can cause a mismatch. A fresh fit is an experiment until its hashes agree. The release was checked offline against the original arithmetic and recorded digests. The full refit from external datasets has not been repeated with these packaged entry points.
