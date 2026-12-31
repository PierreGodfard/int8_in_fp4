# What the B300 timings measure

[Serving and prefill results](results/matched.csv) · [Every batch](results/observations.csv) · [Reproduction commands](REPRODUCE.md)

One B300 ran the entire comparison. **1× is the lowest confirmed mean time of the two tuned FP8 vLLM finalists for that row.** A ratio of 2× means twice the elapsed time per batch. All services processed the same prompt IDs and output lengths. Native INT8 and the FP4 implementation executed the same frozen integer model. FP8 vLLM served a different quantization of Llama 3.1 8B and supplied the timing reference.

## Workloads

| Task | Sequences per batch | Prompt tokens per sequence | Output per sequence | Clock |
|---|---:|---:|---|---|
| P2 · Long prompt | 8, 32 | 15,872 | 512 greedy tokens | HTTP |
| P3 · Long generation | 8, 32 | 1,000 | 4,000 sampled tokens | HTTP |
| P4 · Cached follow-up | 8, 32 | 15,000 primed + 900 new | 250 sampled tokens | HTTP |
| C16384 · Cold prefill | 1, 8 | 16,384 | None | Worker |

Batch size counts the prompts submitted together. A scheduler can divide them across several GPU steps. For example, cold prefill at batch eight covers 131,072 input tokens [D]. The 32,768-token vLLM setting processes two of those prompts at a time. The reported seconds cover all eight.

### HTTP service

The [client](bench/client.py) sends one local, nonstreaming `POST /v1/completions` with the full list of prompts and waits for the last response byte. No concurrent client adds new work. Timing includes the connection, transfer, scheduling, model, output text conversion, response construction and transfer back to the client. The integer services also produce receipts. Input preparation, client JSON encoding, response parsing, validation and metrics collection fall outside the timer. Server startup, tuning, priming and warm-up never enter the reported means.

* **Selection of output tokens.** All services ignore early stopping at EOS. Greedy requests use temperature zero. Sampled requests specify temperature one, `top_p=1`, `top_k=-1` and `min_p=0`. Stock vLLM receives one seed per batch. The two integer services receive matching per-sequence seeds. The FP8 checkpoint can produce different replies.
* **Caching.** P4 primes each sequence before measurement. Every timed request still sends all 15,900 IDs. The integer engine reused 15,000 positions and vLLM credited 14,992 per sequence [M], the number of complete 16-token blocks. Checks reject unexpected prefix reuse elsewhere and stock preemption.
* **Phases.** [The phase table](results/phases.csv) uses the same confirmed integer requests as the HTTP totals. CUDA events bracket prefill through first-token selection, then decode for the remaining tokens. Subtracting the two intervals from HTTP time leaves request handling, data movement and other work outside the events. This remainder cannot be attributed entirely to the network. Stock vLLM supplied whole-request clocks only.
* **Equality.** The [HTTP campaign](bench/matched/http/campaign.py) checks exact screening requests against [native references](bench/matched/http/reference541.json) and both confirmation launches against fresh native runs, including warm-ups. Checks cover request and seed hashes, token receipts, semantic clipping counts and zero unresolved audits. HTTP receipts do not expose every internal cache byte.

### Standalone prefill

Cold means **no prompt state can be reused**. The worker has already loaded its weights and warmed its kernels. The [forward benchmark](bench/prefill.py) starts with prepared host inputs and reserved cache storage. A synchronized host timer covers input transfer, internal batching, embeddings, all 32 layers, cache writes, normalization and gathering the final hidden vector for each prompt on the GPU. It excludes HTTP, external scheduling, tokenization, vocabulary projection, sampling, decode and validation. The separate CUDA event clock is diagnostic. Compare worker times only within C16384.

The integer implementation processes the first position in wide precision, followed by seven chunks of 2,048 positions and two final chunks of 1,535 and 512. Each chunk uses groups of up to four sequences. The isolated vLLM worker receives prepared request descriptors, writes separate cache blocks and intercepts the vocabulary projection before it runs. The driver forbids sampling and checks the processed row counts, output shape and finite values.

The [worker audit](bench/matched/cold/check.py) compares the final normalized integer states, digests of all initialized key and value bytes in each layer and clipping counts to native INT8 for the same draws. It also checks that no decode work was counted. These checks establish agreement on the tested inputs. The arithmetic assumptions for exact reconstruction are in [the contract](CONTRACT.md).

## How the configurations were chosen

The integer model and calibration registry stayed fixed. A single synthetic calibration selected FP4 plans for [186 registered shapes](results/matched-shapes.csv). The scheduler search varied three vLLM settings. The sequence limit and maximum CUDA graph capture size were equal within each setting.

| Setting | Maximum scheduled tokens | Sequence and capture limit | GPU memory fraction |
|---|---:|---:|---:|
| Standard | 32,768 | 1,024 | 0.95 |
| Compact | 32,768 | 64 | 0.85 |
| Wide | 65,536 | 64 | 0.85 |

All vLLM processes used the same 16,384-token context ceiling, ModelOpt FP8 weights, FlashInfer with BF16 queries, FP8 E4M3 KV storage, throughput mode and full decode-only CUDA graphs. HTTP used the V1 engine with the V2 model runner. The standalone benchmark used the V1 model runner to access the forward pass directly.

Each setting had its own untimed FlashInfer tuning process before its first P2 measurement. Fresh serving processes loaded [the saved settings](results/tuning.csv) on the same GPU. P3 and P4 reused the P2 files. C16384 loaded private copies under the same vLLM cache keys. This reuse concerns kernel choices only. Every measured vLLM process had to log a verified load with unchanged file contents and configuration counts and no uncovered FP8 matrix-multiplication warnings.

1. **Screen.** At each workload and batch size, measure both exact FP4 builds and all three vLLM settings. Warm up once per launch and batch size, then time three draws. Advance the FP4 build and two vLLM settings with the lowest respective mean times. The build named `pilot-537` in the source won all eight screens [D].
2. **Confirm.** Use new draw keys. Run each finalist in two fresh launches, reversing the order of services and, where applicable, batch sizes. Each launch warms up once per batch size and times the same three confirmation draws. This gives six observations per finalist on three distinct timed batches. A separate native control runs once with three timed draws.
3. **Report.** Pool all six observations of each finalist. Divide the integer service mean by the smaller vLLM mean using unrounded times. The vLLM denominator is selected on the confirmation observations themselves. [Both vLLM means and the two orders](results/orders.csv) show sensitivity to that choice. The comparison establishes the fastest measured setting among the finalists. It cannot establish a global optimum.

Prompts come from development books in the PG-19 test split. The HTTP keys `dev-498-v1` and `dev-541-confirm-v1` produce different batches but may draw overlapping text. The standalone schedule uses `dev-c16384-v1` with disjoint windows across stages and loads. Engines and confirmation launches intentionally repeat the same inputs.

## Where time goes inside the FP4 model

[Two diagnostic profiles](results/profiles.csv) cover P2 prefill and P3 decode at batch eight. Each used a separate development request, replayed once without tracing and once with CUDA activity tracing after warm-up. These calls never enter the HTTP ratios. The traced interval covers the complete phase, including all 3,999 post-prefill decode steps for P3 [D]. Compare `traced_s` with `clean_s` to gauge instrumentation cost.

* **Component** groups adjacent work in the model. Core attention excludes query, key, value and output projections. The MLP includes gate/up and down projections with their associated activation and other fused work.
* **Operation** groups the same time by kernel type. Identifiable vendor matrix kernels include any fused work within them. Decode kernels that combine packed integer dot products and reductions are separate. These durations do not measure tensor-core utilization.

Each view partitions the same traced phase. Use one view at a time. The [classifier](bench/matched/profile/analysis541.py) counts overlapping intervals once and leaves time without a recorded activity unassigned.

## Historical data

The [earlier HTTP panel](results/selected.csv), [restart study](results/restart-comparison.csv) and [direct engine calls](results/direct.csv) remain available for historical analysis. Their timings do not enter the single-device comparison. In particular, the earlier C15872 request generated one token over HTTP. C16384 ends before token selection. The [quality results](results/quality.csv) come from earlier fidelity experiments on the frozen model.

## Matched B200 comparison

Appendix L repeats the [HTTP measurements](results/b200-observations.csv) for the three batch-eight requests on one B200. The FP8 checkpoint, integer enrollment, vLLM version, context limit, token budgets, sequence and graph caps, cache policy, clocks, input hashes and sampling settings match the B300 study. We reserved slots for the single batch size of eight in the B200 cached service. B300 had both loads and reserved 32 slots. We checked the native seeds, receipts and semantic clipping totals on the same batches across GPUs.

The B200 has less GPU memory. Earlier runs with Standard at a memory utilization fraction of 0.95 reported fallback to default tactics during FlashInfer tuning. To leave room for the tuning workspace, we used 0.80 for Standard and Compact and 0.75 for Wide. Each setting had its own fresh tuning process on the B200. The [tuning summary](results/b200-tuning.csv) reports the number of saved choices, their file hashes and restart counts. The launcher checks for explicit tuning out-of-memory fallbacks and requires all timed vLLM processes to load the expected file with no changes or uncovered FP8 matrix operations.

Only vLLM enters this screen. The two lowest screening means for each task advance to confirmation. Each finalist repeats the same three timed draws in two launches, reversing service order. We divide the native three-call mean by the smaller of the two six-call vLLM means. [The summary](results/b200-matched.csv) gives both finalists and their order-specific means. All denominators are local to one GPU. Both devices used driver 595.112.07. Hosts, memory allocation and kernel choices can contribute to changes across GPUs. The B200 finalists differed by 0.01% for long prompts, 0.32% for long generation and 0.52% for cached follow-ups, relative to the faster setting [D]. Their ranking reversed between launches on the first two workloads.
