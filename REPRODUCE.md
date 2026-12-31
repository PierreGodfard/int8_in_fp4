# Reproducing the B300 study

**To check the reported numbers, start with the released CSVs.** You can recompute the selection, batch means and multipliers without a GPU. A fresh speed measurement also requires the frozen integer weights, which are outside this release. [The measurement guide](MEASUREMENTS.md) defines the clocks, inputs, baseline and acceptance checks.

## 1. Replay the published results offline

Run from the repository root with Python 3.11 or newer. The checks and table generation use the Python standard library. Use a clean copy if you want to compare regenerated files against the originals.

```sh
sha256sum --check --quiet SHA256SUMS
make check
make edge
make tables
make paper
```

[The comparison code](paper/matched.py) reads [all observed batch times](results/observations.csv). It reconstructs the finalists, excludes draw zero as warm-up, and computes the [main table](results/matched.csv), [launch-order comparison](results/orders.csv) and [HTTP phases](results/phases.csv). The [profile data](results/profiles.csv) record separate traced requests. The public data allow numerical replay. Raw server logs, complete GPU traces and private model inputs stay outside the release.

The PDF target uses pdfLaTeX and latexmk with shell escape disabled. Its TeX dependencies include newtx text and math, Inconsolata, TikZ, microtype, titlesec, booktabs, caption, enumitem, fancyhdr and hyperref. The generated tables are also included for direct compilation from `paper/`.

## 2. Prepare one GPU

Use Bash on Linux x86-64 with a fresh writable run directory and one idle NVIDIA B300 visible to both PyTorch and `nvidia-smi`. Use the Python, CUDA compiler and headers in [the vLLM container](https://hub.docker.com/r/vllm/vllm-openai). The recorded environment was `vllm/vllm-openai:v0.32.0`, host driver 595.112.07, CUDA 13.0, nvcc 13.0.88, cuBLASLt 13.1.1, PyTorch 2.13.0+cu130 and FlashInfer 0.7.0.post1 [R]. Container tags can move. The activity profiler also needs g++, the matching CUPTI library and headers, and permission to collect CUDA activities.

Run the remaining commands from the release root in the same shell. If you need to download the dataset for step 3, build the stream in a separate data-preparation environment before enabling offline mode here.

```bash
set -euo pipefail
umask 077
ROOT="$PWD"
RUN="$(mktemp -d)"
export RUN
source src/fp4/env.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 PREFILL501=bounded
export PLANS517="$RUN/plans"
nvidia-smi -L
nvcc --version
python3 -IBu calibration/calibrate517.py "$PLANS517"
```

Calibration uses synthetic signed inputs. It checks exact reconstruction before writing `plans.json` and `finished`. The plans bind to this device, compiled binary, libraries and source hashes. Keep one completed calibration for all exact FP4 calls and profiles. Different runs can select different plans. The [shape registry](calibration/served-shapes.json) is fixed across workloads.

For optional attention tests without a checkpoint, run the following separately from the serving campaign.

```bash
python3 -IBu tests/stress_hi525.py "$RUN/stress"
python3 -IBu tests/edgehi525.py "$RUN/edge-high"
python3 -IBu tests/edge525.py "$RUN/edge"
```

## 3. Supply the assets and build the exact services

Set these variables to absolute paths to authorized local copies. For `ST_MODEL_DIR`, use an existing frozen integer checkpoint or follow the [quantization and rebuild instructions](quantization/README.md) before starting the serving run. The package includes the conversion code and expected hashes. You supply the model and calibration assets.

| Variable | Contents |
|---|---|
| `FP8_MODEL` | Local [NVIDIA Llama 3.1 8B Instruct FP8 snapshot](https://huggingface.co/nvidia/Llama-3.1-8B-Instruct-FP8/tree/42d9515ebd69eea3a87351d079c671c3c5ff0a31) at revision `42d9515ebd69eea3a87351d079c671c3c5ff0a31`. The [stock manifest](bench/stock_files.json) pins nine files. |
| `ST_MODEL_DIR` | Frozen integer enrollment directory. SHA-256 of `manifest.json` must be `2d54cffb707d13960b41391b4e720f222d525ec98be8236839765f03ae0f8145`. The integer model checks the files against this manifest. |
| `EXACT_TOKENIZER` | Local tokenizer directory for the integer model. SHA-256 of `tokenizer.json` is `79e3e522635f3171300913bb421464a87de6222182a0570b9b2ccba2a964b2b4`. The stock tokenizer has different file contents. |
| `DATA` | Directory with `stream.npy` and `stream.json`. SHA-256 of the raw little-endian INT32 token array is `1b912bb2783903d18f69407294dc3e6aafbffa9b99553c7285c6dfc05a869f17`. |

To reconstruct the token stream if needed, use [the builder](bench/prompts.py) with the exact tokenizer, NumPy, PyArrow, huggingface_hub and Transformers. It reads the [PG-19 test split](https://huggingface.co/datasets/emozilla/pg19-test/tree/c5e39bf32e33f9111323aa68d7d9000d22722035) at revision `c5e39bf32e33f9111323aa68d7d9000d22722035`. The serving tests draw from books whose zero-based index is divisible by five.

```bash
python3 -IB bench/prompts.py build --tokenizer-dir "$EXACT_TOKENIZER" --out "$DATA"
```

Back in the GPU shell, prepare the native control and both FP4 candidates. The names of these directories identify their source manifests. The build verifies the files, links the exact tokenizer and compiles the selector. The engines compile other libraries on demand.

```bash
export ST_MODEL_DIR
for engine in native fp4 pilot-537; do
  python3 -IB scripts/prepare.py --arch sm_103 --engine "$engine" \
    --tokenizer "$EXACT_TOKENIZER" --output "$RUN/trees/$engine"
done
```

## 4. Measure all eight cases

Keep port 8302 free on the loopback interface. Use a dedicated machine with trusted clients. The [HTTP launcher](bench/matched/http/campaign.py) and [cold launcher](bench/matched/cold/campaign.py) expect one GPU, the same absolute asset paths and sibling output directories. Each requires a future Unix timestamp for its deadline. Adjust the example time allowance to your environment. This deadline stops benchmark work. Manage the lifetime of your own machine separately.

```bash
DRIVERS="$ROOT/bench/matched"
REC="$RUN/records"
deadline=$(date -u -d '+4 hours' +%s)
common=(--release "$ROOT" --trees "$RUN/trees" --model "$FP8_MODEL"
        --stream "$DATA/stream.npy" --deadline "$deadline")

for task in P2 P3 P4; do
  python3 -IBu "$DRIVERS/http/campaign.py" "${common[@]}" \
    --group "$task" --phase both --output "$REC/http"
done
python3 -IBu "$DRIVERS/cold/campaign.py" "${common[@]}" --output "$REC/cold"
```

Add `--dry-run` to each launcher to print an illustrative schedule without starting any GPU process. The actual finalists depend on screening results. Run P2 first. It creates the checked FlashInfer tuning files that the other tasks need. Keep the directories and all logs in place. A repeat invocation verifies completed visits before continuing. Inspect interruptions before using the HTTP launcher's `--retry` option, which preserves incomplete attempts.

### What to verify in the logs

* **Stock.** Use the pinned vLLM defaults for HTTP. The recorded V1 engine used the V2 model runner. The standalone worker sets `VLLM_USE_V2_MODEL_RUNNER=0` and `VLLM_ENABLE_V1_MULTIPROCESSING=0` to intercept the final hidden state in process. Its [worker adapter](bench/prefill.py) depends on private interfaces in vLLM 0.32.0.
* **Configuration.** The launcher derives the complete `vllm serve` arguments from [the base flags](bench/groups.json) and [the matched overrides](bench/matched/http/campaign.py). Only P4 enables prefix caching. Stock always uses a 16,384-token maximum context, FlashInfer with query quantization disabled, ModelOpt FP8, FP8 E4M3 KV storage, throughput mode and `FULL_DECODE_ONLY` graphs. [The settings table](MEASUREMENTS.md#how-the-configurations-were-chosen) gives the three scheduler configurations.
* **Tuning.** In each setting, verify one untimed P2 startup that saved the FlashInfer file and explicit loads with unchanged content and count in the timed processes. The worker copies the original file to a private directory under vLLM's natural key. All three settings loaded their P2 copies in this study. On a worker key miss the launcher retains that startup as an untimed tune and requires a verified restart. A changed HTTP key fails validation.
* **Confirmation.** Check the same device, inputs, native receipts and clipping counters, prefix credits and no unresolved audits. For C16384 also check final normalized states and all populated KV hashes against native. Preserve the complete run, including every warm-up, screening draw and confirmation call.

Replay your own logs on a CPU with the original source tree. Both commands reject discrepancies. The HTTP summary is in each task's `results.json`. The cold summary is in `cold/report.json`. Recover the native worker mean from the three timed calls per batch in `cold/confirm-native/measure.jsonl`.

```bash
python3 -IBS "$DRIVERS/http/campaign.py" --audit --group all \
  --release "$ROOT" --output "$REC/http"
python3 -IBS "$DRIVERS/cold/check.py" "$REC/cold"
```

## 5. Trace the selected FP4 model

Use the same GPU, plans and model trees. The [profiler](bench/matched/profile/run_profile.py) reads fixed development fixtures for batch eight. The commands below select the winning FP4 tree from each HTTP result. P2 traces prompt processing through the first output. P3 traces generation after the first output. Keep the output directories fresh.

```bash
for task in P2 P3; do
  arm=$(python3 -IBS -c 'import json,sys; print(json.load(open(sys.argv[1]))["8"]["fp4"])' \
    "$REC/http/$task/results.json")
  python3 -IBu "$DRIVERS/profile/run_profile.py" --task "$task" \
    --bench "$ROOT/bench" --tree "$RUN/trees/$arm" \
    --stream "$DATA/stream.npy" --output "$REC/profile/$task"
done
python3 -IBS "$DRIVERS/profile/analysis541.py" "$REC/profile/P2" "$REC/profile/P3"
```

The final command recomputes `summary.json` from the collected records on a CPU. Both published traces used CUPTI with memory copies and memory fills enabled. Keep `record.json`, `symbols.tsv` and `spans.bin.gz` together. If the profiler falls back to event markers, retain `events.json` and identify the method explicitly. That fallback samples decode steps and cannot reproduce the full operation breakdown.

## Earlier experiments

[The result dictionary](results/README.md) identifies separate archives. [The original panel](bench/panel.py) and [restart comparison](bench/sensitivity.py) address earlier HTTP measurements. [The direct-call analysis](paper/pilots.py) covers an earlier engine-only experiment. Their timing records never enter this comparison. The earlier [fidelity tests](results/quality.csv) can be checked from their released summaries. Repeating the performance commands does not re-evaluate model quality.

## 6. Matched B200 comparison in Appendix L

For offline replay, run `make tables`. The [B200 analysis](paper/b200.py) verifies the confirmation batches against [the B300 input hashes](results/observations.csv) and regenerates [the B200 results](results/b200-matched.csv) and the tables in Section 2.4 and Appendix L from [the per-call file](results/b200-observations.csv).

For a new run use a separate B200 with the same container and authorized assets as in Sections 2 and 3. Set the four absolute asset paths from the table in Section 3. The B200 benchmark uses only the native integer control and FP8 vLLM. It needs no FP4 plan calibration. The two screening and confirmation draw schedules match the B300 HTTP study. The [launcher](bench/matched/b200/campaign.py) verifies the confirmation inputs and native receipts, seeds and clipping totals against [the original B300 control](bench/matched/b200/confirmation.json).

```bash
set -euo pipefail
umask 077
ROOT="$PWD"
RUN="$(mktemp -d)"
source src/native/env.sh
export ST_MODEL_DIR OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 PREFILL501=bounded
python3 -IB scripts/prepare.py --engine native --arch sm_100 \
  --tokenizer "$EXACT_TOKENIZER" --output "$RUN/trees/native"
launcher=bench/matched/b200/campaign.py
python3 -IBu "$launcher" --release "$ROOT" --trees "$RUN/trees" \
  --model "$FP8_MODEL" --stream "$DATA/stream.npy" --group all \
  --deadline "$(date -u -d '+2 hours' +%s)" --output "$RUN/http"
python3 -IBS "$launcher" --release "$ROOT" --output "$RUN/http" --audit
```

Run the audit on the retained directory tree with its original filenames and JSON records. The dry run, deadline, offload and cleanup considerations in Section 4 apply here too. The launcher requires the stock backend to report SM100. See [the device-specific settings](MEASUREMENTS.md#matched-b200-comparison).
