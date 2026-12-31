# Serving round-once INT8 models with FP4 tensor cores

**How this work was produced.** OpenAI’s GPT-6 models in Codex, including Astra 6.3 and Sol, developed the software, ran the experiments and drafted the report. Anthropic’s Claude Opus 5.6 contributed writing and revisions. Claude Opus and Claude Fable also helped review the experimental design and findings.

**Pierre Godfard** set the research objectives and provided feedback and guidance on the report.

[Read the paper](paper/report.pdf) · [LaTeX source](paper/report.tex) · [Reproduce the study](REPRODUCE.md) · [Timing data](results/) · [Arithmetic contract](CONTRACT.md)

**Can an NVIDIA B300 serve an INT8 model faster without changing a single output bit?** For eight long prompts, native INT8 took **32.54 s**, exact emulation on FP4 tensor cores took **10.07 s**, and tuned FP8 vLLM took **4.98 s** [D]. Across the three batch-eight workloads, emulation gave a **3.18–4.15× speedup** over native INT8 [D]. Every tested reply matched native INT8 bit for bit.

We quantized Llama 3.1 8B Instruct for INT8 performance and fidelity to BF16 without retraining. Then we froze the integer arithmetic. Peak INT8 throughput fell by a factor of 24 from B200 to Blackwell Ultra B300 [R, paper §2.4]. This study asks how much of that serving performance we can recover on the B300. Designing a different quantization around FP4 remains open.

## Try it locally

With Python 3.11+ and Make, run the following from the repository root. The offline checks and table generation use only the Python standard library.

```sh
make check     # Check arithmetic, source manifests, benchmark selection and measurements
make edge      # Run the larger attention fixtures on CPU
make tables    # Regenerate the report tables from recorded data
make paper     # Also rebuild the PDF with latexmk and pdfLaTeX
```

For the software environment, optional GPU checks and full serving runs, see [Reproducing the study](REPRODUCE.md). The [quantization code](quantization/) can rebuild the frozen model from authorized inputs. Weights, fitted parameters, tokenizers and datasets are excluded.

## Why keep the integer model?

In each projection, we multiply INT8 weights and activations, sum the products exactly in INT32, then rescale and round once. A zero-knowledge prover can reuse the exact product with [Thaler’s matrix multiplication protocol, Theorem 3 and §8.2.2](https://arxiv.org/pdf/1304.3812#page=38) without multiplying the matrices again. Rounding can be checked separately. The [fast variant of FlashProve v2, §2](https://www.anthropic.com/research/progress-on-flashprove) also uses integer quantization, with 10-bit weights. This repository implements and times the serving side only.

## How FP4 tensor cores recover the same sum

Write a signed byte as `a + 7b + 28c`. For example, `45 = 3 + 7·2 + 28·1`. Each digit is twice a representable FP4 value. Multiplying two such expressions gives nine digit products. For the six-product method, we choose digits whose pairwise differences also fit. Each symmetric pair then needs just one extra product beyond the three diagonal products. The server chooses between the two implementations for each matrix shape. It reconstructs the integer sum before rounding. [Sections 4–6](paper/report.pdf) give the identities, bounds and attention arithmetic.

| Operation | Long prefill | Long-context decoding |
|---|---|---|
| MLP and attention projections | FP4 tensor cores | FP4 tensor cores |
| Attention scores and weighted values | FP4 tensor cores | Conventional integer arithmetic units |

During decoding each sequence supplies just one new query per head. That leaves few rows to fill a matrix tile. The [decode kernel](src/pilot-537/format_s/decode_501.cu) uses integer dot-product instructions for those two attention operations.

## One B300, one frozen integer model

**FP4 emulation took 1.42–2.14× the time of tuned FP8 vLLM for complete replies [D].** FP8 serves a different quantization and supplies the timing reference. The reported times exclude proof generation and the cost to save intermediate products for a prover.

### Full replies

One request submits the whole batch to the local server. The clock ends at the last response byte. Entries are mean seconds per batch and multiples of the selected vLLM mean [D]. Smaller is faster.

| Task · tokens per sequence | Batch | FP8 vLLM | Native INT8 | Exact FP4 |
|---|---:|---:|---:|---:|
| Long prompt · 15,872 in, 512 greedy out | 8 | 4.9793 (1.00×) | 32.5393 (6.53×) | **10.0706 (2.02×)** |
| Long prompt · 15,872 in, 512 greedy out | 32 | 15.6907 (1.00×) | 99.2829 (6.33×) | **33.5132 (2.14×)** |
| Long generation · 1,000 in, 4,000 sampled out | 8 | 13.2785 (1.00×) | 79.9725 (6.02×) | **19.2803 (1.45×)** |
| Long generation · 1,000 in, 4,000 sampled out | 32 | 18.9081 (1.00×) | 88.0458 (4.66×) | **26.8639 (1.42×)** |
| Follow-up · 15,000 primed, 900 new, 250 sampled out | 8 | 1.5479 (1.00×) | 7.3236 (4.73×) | **2.3004 (1.49×)** |
| Follow-up · 15,000 primed, 900 new, 250 sampled out | 32 | 4.0631 (1.00×) | 14.5810 (3.59×) | **6.0139 (1.48×)** |

### Cold prefill alone

The model is warm and the prompt cache is empty. The clock covers a worker forward pass for 16,384 tokens per prompt, ending before vocabulary projection. There is no HTTP request and no generated token.

| Batch | FP8 vLLM | Native INT8 | Exact FP4 |
|---:|---:|---:|---:|
| 1 | 0.3248 (1.00×) | 3.0048 (9.25×) | **1.0008 (3.08×)** |
| 8 | 2.5228 (1.00×) | 22.0774 (8.75×) | **6.9577 (2.76×)** |

**How we chose.** We screened two FP4 implementations and three vLLM settings per case. One FP4 and two vLLM finalists ran twice in reversed order on the same three confirmation draws. Each row uses the lower of the two vLLM confirmation means as 1×. Native INT8 ran once on those three draws. Every measured vLLM launch loaded saved FlashInfer kernel choices. No startup, tuning, prefix priming or warm-up time enters the means. Seven of eight vLLM finalist pairs were within 1% [D].

**Where time goes.** At batch eight, prefill took 65.6% of the long-prompt FP4 request. Decode took 98.1% of long generation and 73.1% of the cached follow-up [D]. Separate profiles attribute 70.8% of traced long-prompt prefill to attention including its projections, and 50.8% of traced long-generation decode to the MLP [D]. Appendix D separates these shares from the time spent in library matrix kernels.

[Main table](results/matched.csv) · [All batch observations](results/observations.csv) · [Two launch orders](results/orders.csv) · [Phase times](results/phases.csv) · [GPU profiles](results/profiles.csv) · [Methods](MEASUREMENTS.md)

## Native INT8 on B200

We repeated the three batch-eight HTTP tests on one B200. Native INT8 produced the same replies on both devices. Each GPU has its own tuned FP8 denominator. We used the same scheduler search and left more memory for FlashInfer tuning on B200. The table gives seconds per batch and ratios to the selected B200 baseline [D].

| Task | B200 vLLM setting | FP8 vLLM | Native INT8 |
|---|---|---:|---:|
| Long prompt | Wide | 5.2910 (1.00×) | 8.6708 (1.64×) |
| Long generation | Compact | 13.5842 (1.00×) | 19.7105 (1.45×) |
| Cached follow-up | Standard | 1.7837 (1.00×) | 2.5419 (1.43×) |

[B200 results](results/b200-matched.csv) · [Every call](results/b200-observations.csv) · [Method](MEASUREMENTS.md#matched-b200-comparison)

## Quality before FP4 emulation

The integer model uses eight-bit queries, six-bit keys, four-bit values and 11-bit unnormalized attention weights. Ordinary cache storage drops from 64 to 40 KiB per token compared with byte keys and values [D]. Keeping the scales fixed across positions lets the computation sum integer products before applying a common scale.

The [quality evaluation](results/quality.csv) used the same frozen integer model. Lower perplexity means the model assigned higher probability to the observed text on average. Perplexity is the exponential of the mean next-token log loss [D].

| Model | PG-19 sample perplexity ↓ | Zero-shot MMLU accuracy ↑ |
|---|---:|---:|
| BF16 reference | 11.30 | 68.44% |
| FP8 reference | 11.48 | 67.87% |
| Frozen integer model | 11.36 | 67.57% |

Accuracy uses all 14,042 questions [D]. Section 3 and Appendix K also compare answer distributions on the 14,027 questions with complete scores. The [earlier cache comparison](results/key-widths.json) used four-bit values in both models. Five-bit keys saved 10% of the payload but missed the study’s upper bounds on both loss and KL. We retained six-bit keys. These short-context tests do not establish quality on long prompts.

## Source map

| Path | Contents |
|---|---|
| [src/pilot-537](src/pilot-537) | The FP4 implementation selected in every reported case. Prepare with `--engine pilot-537`. |
| [src/fp4](src/fp4) | Base of the selected implementation and second FP4 screening candidate. |
| [src/native](src/native) | Native INT8 control for timing and equality. |
| [previous](src/previous), [pilot-attn](src/pilot-attn), [pilot-536](src/pilot-536) | Earlier experimental alternatives retained for replay of archived studies. |
| [quantization](quantization/) | From BF16 to the frozen integer checkpoint, including scale fitting and verification. |
| [calibration](calibration) | Same-device plan search with synthetic matrices, independent holdouts and integer checks. |
| [tests](tests) | Scalar reference, full-range tests, attention edge cases, and the 186-shape plan record [D]. |
| [bench](bench) | Token windows, adapters, client and [matched experiment launchers](bench/matched). |
| [paper](paper/) | LaTeX source, references, table generators, generated tables and compiled PDF. |
| [results](results) | Per-call times, profile partitions, quality evidence and separate historical data. |

For worked examples start with [the scalar checks](tests/arithmetic.py). The selected source tree combines the shared files in `src/fp4` with the changes in `src/pilot-537` via [the preparation script](scripts/prepare.py). The core projection code is [fast508.cu](src/fp4/kernel/fast508.cu), the long prefill code is [attn525.cu](src/pilot-537/kernel/attn525.cu) and the long decode code is [decode_501.cu](src/pilot-537/format_s/decode_501.cu). The projection encoding follows [Hayashi et al., AWE, §VI-A, p. 7](https://arxiv.org/pdf/2609.24519#page=7).

## Scope and dependencies

* A B200 or B300 with a compatible CUDA stack is needed for the synthetic GPU tests. The full current panel was measured on B300.
* Model weights, the integer enrollment, tokenizers, token streams, plans and compiled libraries are excluded. The [reproduction guide](REPRODUCE.md) distinguishes tests anyone can run with synthetic inputs from serving runs that require separate assets.
* Both exact engines verify the same frozen integer checkpoint. Use an authorized copy or [rebuild and verify it](quantization/README.md). GPU plan calibration never changes those weights.
* The finite arithmetic is exact under the stated device accumulation conditions. The tests check bit equality on the exercised paths. Opaque library reductions and incomplete instruction coverage limit stronger claims.
* Read [the active contract](CONTRACT.md) before using the source trees. The historical `SERVING-SPEC.md` is preserved byte for byte because its hash enters the receipt. Its final sampling rule predates the sampler used here.

Numbers marked [M] are measured, [D] computed from data or code and [R] taken from a configuration or source. The work is exploratory.

## License

The original software, including the scripts that generate the tables, and its accompanying documentation are available under the [MIT License](LICENSE).

We dedicate the original report, its LaTeX source and figures, and the published experimental data to the public domain under [CC0 1.0 Universal](paper/CC0-1.0.txt). You can reuse them without attribution. If you cite the results, please link to the commit you used so readers can find the same measurements.

Third-party works, model weights, tokenizers, datasets and dependencies remain subject to their respective terms.
