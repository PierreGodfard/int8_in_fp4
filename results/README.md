# Reading the measurements

## The single-device comparison

Start with [matched.csv](matched.csv). All eight rows use one B300 and one frozen integer model. P2, P3 and P4 are HTTP times through the full reply, at batches 8 and 32. C16384 is worker time for the prompt alone at batches 1 and 8. The [methods](../MEASUREMENTS.md) describe the two clocks, sampling, prefix credits and equality checks. One second here means one second for the whole batch.

| File | What to look for |
|---|---|
| [observations.csv](observations.csv) | One row per batch [M]. Draw 0 is warm-up. Draws 1–3 enter their stage's mean. Launch 0 is the screen or native witness. Confirmation launches 1 and 2 repeat the same draws in reversed service order. The input digest identifies matched batches. Blank clock fields were unavailable. |
| [matched.csv](matched.csv) | The [paper](../paper/report.pdf) uses these confirmation means and ratios [D]. `vllm_setting` is the faster confirmed setting and `fp4_build` the lowest-mean FP4 build in screening. Fields ending in `_s` are seconds, `_x` ratios to FP8 vLLM. `native_over_fp4` divides native time by FP4 time. |
| [orders.csv](orders.csv) | Both vLLM finalist means and FP4/vLLM per order with the selected setting held fixed [D]. |
| [phases.csv](phases.csv) | The exact services’ HTTP, prefill, decode and residual times [D]. The latter split into handler time outside the device intervals and HTTP time outside the handler. Both can include clock effects. |
| [profiles.csv](profiles.csv) | Separate batch-eight traces, with total clean and profiled duration, kernel seconds and shares [D]. Group by task and axis. Component and operation each partition the whole phase. |
| [tuning.csv](tuning.csv) | Counts and file digests [M] for the settings each task reloaded. The original tuning processes used P2. |
| [matched-shapes.csv](matched-shapes.csv) | Six or nine digit products for each of the 186 synthetic calibration shapes on the measured device [M]. |

[Table generation](../paper/matched.py) reconstructs the comparison. [Offline tests](../tests/matched.py) check the data and reject altered schedules and records. The case sample is small. Screening and confirmation draw from the same development books. The fastest tested setting may change on another device or another input set.

## B200 controls in Appendix L

| File | Contents |
|---|---|
| [b200-observations.csv](b200-observations.csv) | All B200 HTTP calls at batch eight [M]. Draw 0 is the excluded warm-up. Each task has three stock screening visits, a native confirmation visit and two confirmation visits per stock finalist. The task, stage and draw identify the same prompt batch across devices. |
| [b200-matched.csv](b200-matched.csv) | Local batch means in seconds, selected vLLM setting, time ratios, runner-up and both order-specific means [D]. The suffixes 1 and 2 identify the two launch orders. |
| [b200-tuning.csv](b200-tuning.csv) | B200 scheduling limits, memory fraction, saved tactic count, file digest and verified restart count per setting [M/D]. |

[Methods](../MEASUREMENTS.md#matched-b200-comparison) · [B200 analysis](../paper/b200.py) · [Reproduction](../REPRODUCE.md)

## Earlier B200 controls

[b200-http.csv](b200-http.csv) preserves three historical runs without the restart search. Their ratios do not enter Appendix L. Historical card 3 also appears as series C in [http.csv](http.csv).

## Archived performance studies

None of these timing measurements enters the comparison above. [selected.csv](selected.csv) and [restart-comparison.csv](restart-comparison.csv) were earlier cross-device summaries. [http-phases.csv](http-phases.csv) gives their integer phase times. The old C15872 test returned a token over HTTP. [decode-trace.csv](decode-trace.csv) measured isolated synthetic decode kernels, separately from the whole-model profiles.

### Source records

[HTTP repetitions](http.csv) contain one warm-up and three measured values per visit and case. [All means](means.csv) retain the original service and hardware identifiers for audit. The warm-up is always excluded. `visit` identifies the process within a series. Each process can run several workload cases.

| Series | Hardware | Recorded services |
|---|---|---|
| A | B300 | FP8 vLLM, native INT8, exact FP4 and selected mixed controls |
| B | Second B300 | FP8 vLLM and both exact FP4 HTTP implementations |
| C | B200 | Architectural controls including native INT8 |
| R | Third B300 | Stock-only restarts on matching inputs |

The mixed control uses native attention. The two FP4 implementations in B use the same arithmetic. Their identifiers `fp4` and `previous` refer to the source manifests. [Earlier precision controls](earlier.csv) are separate diagnostic measurements.

[Stock records](vllm.csv) list individual launches. `budget` gives scheduled tokens per iteration. `fresh` starts with an empty tuning directory and `saved` reuses the file. `loaded`, `written` and `warnings` count configurations and missing-coverage messages per process, repeated across P2 batch sizes. The archived `stock_s` column pools the timed saved calls for the 32,768-token budget. This budget won both P2 cases and was the only eligible P3 budget. Raw service logs with machine and request identifiers are excluded.

### Earlier direct measurements

[direct.csv](direct.csv) selects the fastest whole-call mean per task in the final paired full-model experiment. Each task uses six synchronized measurements at batch eight. There is no vLLM multiplier because these calls bypassed HTTP. [pilot.csv](pilot.csv) retains both direct experiments on different devices [M]. Each visit is one call. Warm-ups have round and draw zero. Rounds 1–3 use three batches and rounds 4–6 reuse those batches in reverse service order. The P4 submission timer is inside wall time. The two event intervals omit submission.

[Isolated operators](pilot-operators.csv) record seven synthetic timings per case and order in milliseconds [M]. These samples use different data and a different GPU. They cannot be added to estimate full-model times.

## Fidelity measurements

These are archived short-context test results from the integer-model design phase. The frozen model-manifest digest is the same as in [the reproduction guide](../REPRODUCE.md). The H100 controls used BF16 vLLM and FP8 vLLM with FlashInfer. The restart study measured latency only.

| File | Contents |
|---|---|
| [quality.csv](quality.csv) | PG-19 mean negative log-likelihood in nats per target, mean four-way KL from BF16 in nats per complete MMLU question, and correct-answer counts on both the complete subset and full test [D]. |
| [quality-books.csv](quality-books.csv) | Mean loss by book, each with six windows and 6,138 scored targets. The earlier 5-bit and 6-bit keys used a different calibration. All three integer runs used 4-bit values [D]. |
| [key-widths.json](key-widths.json) | Earlier five- and six-bit key comparison, with four-bit values. Includes all-question accuracy counts, mean KL from BF16 on the complete subset, paired upper bounds on the KL differences against FP8, the two-sided McNemar comparison between widths and the digest of the score audit [D]. |
| [quality-stats.json](quality-stats.json) | Paired one-sided 95% bootstrap upper bounds relative to FP8, discordant answer counts, one-sided McNemar probability and provenance digests [D]. |

Both paper tables use all 14,042 questions for accuracy. KL uses only the 14,027 with four finite answer scores from each stock control, including the default FP8 control. The default control only affects subset selection. Appendix K gives the complete-subset accuracies for comparison with earlier reports, scoring method, treatment of unavailable answers, resampling and limitations.

For fidelity, the public package contains aggregates only. It verifies prose means, accuracy arithmetic and both exact paired accuracy tests. The original per-question score vectors and bootstrap draws are unavailable in the package, so the archived KL means and bounds cannot all be independently recomputed from these files.
