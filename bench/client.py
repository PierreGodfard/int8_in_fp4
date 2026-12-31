#!/usr/bin/env python3
"""Time closed batches against an active local service."""

import argparse
import asyncio
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
from itertools import accumulate
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.request
import uuid


FIXED = {
    'C15872': (15872, 1, (0,)),
    'C512': (512, 1, (0,)),
    "W1": (512, 512, (0, 1)),
    "W2": (1024, 256, (0,)),
    "W3": (5000, 500, (0,)),
    "W4": (1000, 4000, (0,)),
    "W5": (1000, 1000, (0,)),
    "W6": (16000, 256, (0,)),
    "W7": (500, 8000, (0,)),
    "P1": (1024, 256, (1,)),
    "P2": (15872, 512, (0,)),
    "P3": (1000, 4000, (1,)),
    "P5": (512, 512, (0, 1)),
}
PREFIX, SUFFIX, CACHED_REPLY = 15000, 900, 250
CHOICES = tuple(FIXED) + ("P4", "W8", "P6")
VISITS = (("warm", 0), ("timed", 0), ("timed", 1), ("timed", 2))
CACHE_HITS = re.compile(r"^vllm:prefix_cache_hits_total(?:\{.*\})?\s+(\S+)", re.M)
RECEIPT = re.compile(r"[0-9a-f]{64}")


def encode(value):
    return json.dumps(value, separators=(",", ":")).encode()


def digest(value):
    return hashlib.sha256(encode(value)).hexdigest()


def seed(key, index=0):
    return int.from_bytes(hashlib.sha256(encode([key, index])).digest()[:8], "little") >> 1


def completion(prompt, reply, mode, random_seed, ignore_eos=True):
    body = dict(model="m", prompt=prompt, max_tokens=reply, temperature=mode,
                ignore_eos=ignore_eos, stream=False)
    if mode:
        body.update(top_p=1, top_k=-1, min_p=0, seed=random_seed)
    return body


def validate(result, count, prompt, reply, ignore_eos=True):
    choices = result["choices"]
    if [row["index"] for row in choices] != list(range(count)):
        raise ValueError(f"expected {count} ordered completion choices")
    usage = result["usage"]
    if usage["prompt_tokens"] != count * prompt:
        raise ValueError(f"prompt usage {usage['prompt_tokens']} != {count * prompt}")
    reasons = [row["finish_reason"] for row in choices]
    tokens = usage["completion_tokens"]
    if ignore_eos:
        if any(reason != "length" for reason in reasons) or tokens != count * reply:
            raise ValueError(f"expected {count} completions of {reply} tokens, got {tokens}")
    elif not (count == 1 and reasons[0] in ("length", "stop") and 0 < tokens <= reply
              and (reasons[0] != "length" or tokens == reply)):
        raise ValueError(f"invalid EOS-enabled completion ({reasons}, {tokens}/{reply})")
    return usage, reasons


def receipt_digest(result, count):
    receipts = result.get("st_receipts")
    if (not isinstance(receipts, list) or len(receipts) != count
            or any(not isinstance(value, str) or not RECEIPT.fullmatch(value)
                   for value in receipts)):
        raise ValueError(f"expected {count} candidate serving receipts")
    return digest(receipts)


class Corpus:
    def __init__(self, harness, path, trial):
        sys.path.insert(0, str(harness.resolve()))
        from prompts import Pool, load_stream, seed_bytes

        self.stream, self.metadata = load_stream(path)
        self.seed = seed_bytes(trial)
        self.pool_type = Pool
        self.pools = {}
        self.used = set()

    def draw(self, length, count, key, exclude_bos=False, distinct_head=None):
        if length not in self.pools:
            self.pools[length] = self.pool_type(self.stream, self.metadata, length, "dev")
        pool = self.pools[length]
        prompts, windows = [], []
        for window in pool.draw(self.seed, key):
            ids = pool.prompt(window)[int(exclude_bos):]
            signature = digest(ids)
            head = tuple(ids[:16])
            if signature in self.used or (distinct_head is not None and head in distinct_head):
                continue
            self.used.add(signature)
            if distinct_head is not None:
                distinct_head.add(head)
            prompts.append(ids)
            windows.append(window)
            if len(prompts) == count:
                return prompts, windows
        raise ValueError(f"insufficient distinct corpus prompts for {key}, length {length}")


class Panel:
    def __init__(self, args, rec):
        self.args = args
        self.rec = rec
        self.run_id = uuid.uuid4().hex
        self.corpus = Corpus(args.harness, args.stream, args.trial)
        self.failed = False

    def request(self, path, body=None, request_id=None):
        headers = {"Content-Type": "application/json"} if body is not None else {}
        if request_id:
            headers["X-ST-Request-Id"] = request_id
        req = urllib.request.Request(self.args.url.rstrip("/") + path, data=body, headers=headers)
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.args.timeout) as response:
                raw = response.read()
                end = time.perf_counter()
        except urllib.error.HTTPError as exc:
            with exc:
                excerpt = exc.read(300).decode(errors="replace")
            raise RuntimeError(f"HTTP {exc.code}: {excerpt}") from exc
        return raw, start, end

    def json_request(self, path, body=None):
        raw, _, _ = self.request(path, None if body is None else encode(body))
        return json.loads(raw)

    def append(self, row):
        row = dict(utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), tier="exploratory",
                   run=self.run_id, trial=self.args.trial, side=self.args.side,
                   label=self.args.label, corpus_sha256=self.corpus.metadata["sha256"], **row)
        binding = json.loads(os.environ["BINDING504"])
        if set(binding) != {"campaign_run", "visit_id", "server_pid", "gpu_uuid", "sources_sha256"}:
            raise ValueError("incomplete 504 visit binding")
        row.update(binding)
        with (self.rec / "panel.jsonl").open("ab") as out:
            out.write(encode(row) + b"\n")
            out.flush()
            os.fsync(out.fileno())
        print(json.dumps({k: v for k, v in row.items() if k != "detail"}), flush=True)

    def key(self, shape, *parts):
        return "|".join(map(str, (self.args.trial, shape, *parts)))

    @contextmanager
    def group(self, shape, **dimensions):
        try:
            yield
        except Exception as exc:
            self.failed = True
            self.append(dict(shape=shape, kind="error", ok=False, **dimensions,
                             error=f"{type(exc).__name__}: {exc}"))

    def hits(self):
        if self.args.side == "candidate":
            return self.json_request("/st/info")["reused"]
        raw, _, _ = self.request("/metrics")
        values = list(map(float, CACHE_HITS.findall(raw.decode())))
        if not values or any(not math.isfinite(value) or value < 0 for value in values):
            raise ValueError("stock prefix_cache_hits_total unavailable")
        return sum(values)

    def audit(self, row):
        if self.args.side != "candidate":
            return
        info = self.json_request("/st/info")
        row["audit"] = info.get("audit", info).get("unresolved")
        if row["audit"] != 0:
            raise ValueError(f"candidate unresolved audit is {row['audit']!r}")
        row["server_s"] = info["server_s"]
        row["setup_bytes"] = info.get("setup_bytes")
        row["counts"] = info["audit"]
        row["engine_identity"] = {key: info[key] for key in
                                  ("manifest_digest", "kernel_digest", "gpu", "key_bits")
                                  if key in info}
        if "cached" in info:
            row["phases"] = info["cached"]
            row["closed"] = info.get("closed501", 0)
            row["queries"] = info["queries"]
            row["hits"] = info["hits"]
            if row["closed"] <= 0:
                raise ValueError("P4 did not use the registered closed-batch path")
        if "phases" in info:
            row["phases"] = dict(clock="event", **info["phases"])
            row["setup_bytes"] = info["setup_bytes"]
            row["prefix_hit_tokens"] = info["prefix_cache_hits"]
            if info["prefix_cache_enabled"] or row["prefix_hit_tokens"]:
                raise ValueError("unexpected prefix reuse on a fixed batch")

    def batch(self, shape, c, p, o, mode, kind, rep, prefixes=None, windows=None, handles=None,
              suffix_heads=None):
        key = self.key(shape, mode, c, kind, rep)
        row = dict(shape=shape, c=c, p=p, o=o, mode=mode, kind=kind, rep=rep, ok=False)
        try:
            cached = prefixes is not None
            if cached:
                suffixes, suffix_windows = self.corpus.draw(
                    SUFFIX + 1, c, key, exclude_bos=True, distinct_head=suffix_heads)
                prompts = [prefix + suffix for prefix, suffix in zip(prefixes, suffixes)]
                windows = [windows, suffix_windows]
            else:
                prompts, windows = self.corpus.draw(p, c, key)
            body = completion(prompts, o, mode, seed(key))
            row["windows"] = digest(windows)
            row["input_sha256"] = digest(body)
            if handles is not None:
                body["st_prefix_handles"] = handles
            if mode and self.args.side == "candidate":
                body["st_seeds"] = [seed(key, index + 1) for index in range(c)]
            seed_data = body.get("st_seeds", body.get("seed"))
            row["seed_sha256"] = digest(seed_data)
            row["seed_policy"] = ("exact_per_request" if "st_seeds" in body else
                                  "stock_batch_seed" if "seed" in body else "greedy")
            row["canonical_request_sha256"] = digest({name: value for name, value in body.items()
                                                       if name != "st_prefix_handles"})
            payload = encode(body)
            before = self.hits() if cached else None
            raw, sent, done = self.request("/v1/completions", payload, key)
            row["s"] = done - sent
            result = json.loads(raw)
            row["usage"], _ = validate(result, c, p, o)
            row["response_sha256"] = hashlib.sha256(raw).hexdigest()
            if self.args.side == "candidate":
                row["receipts_sha256"] = receipt_digest(result, c)
            self.audit(row)
            if not cached and self.args.side == "stock":
                raw_metrics, _, _ = self.request("/metrics")
                hits = CACHE_HITS.findall(raw_metrics.decode())
                row["prefix_hit_tokens"] = sum(map(float, hits)) if hits else None
                if row["prefix_hit_tokens"]:
                    raise ValueError("unexpected stock prefix reuse on a fixed batch")
            if cached:
                minimum = c * (PREFIX // 16) * 16
                deadline = time.monotonic() + 15
                while True:
                    row["hit_tokens"] = self.hits() - before
                    if row["hit_tokens"] >= minimum:
                        break
                    if time.monotonic() >= deadline:
                        raise RuntimeError(f"prefix hits {row['hit_tokens']} below {minimum}")
                    time.sleep(0.5)
            if self.args.side == "stock":
                try:
                    metrics, _, _ = self.request("/metrics")
                except (OSError, RuntimeError) as exc:
                    row["stock_metrics_error"] = f"{type(exc).__name__}: {exc}"
                else:
                    names = r"^vllm:[^ {]*(?:preempt|prefix_cache|cache_usage|prompt_tokens|scheduled)[^ {]*[{ ]"
                    row["stock_metrics"] = [line for line in metrics.decode().splitlines()
                                            if re.search(names, line)]
            row["ok"] = True
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self.append(row)

    def cached(self, shape, c):
        prefixes, windows = self.corpus.draw(PREFIX, c, self.key(shape, c, "prime"),
                                             distinct_head=set())
        handles = None
        if self.args.side == "candidate":
            handles = self.json_request("/st/prime", dict(prompt=prefixes))["handles"]
        else:
            result = self.json_request("/v1/completions", completion(prefixes, 1, 0, 0))
            validate(result, c, PREFIX, 1)
        try:
            if self.args.side == "candidate" and (len(handles) != c or len(set(handles)) != c):
                raise RuntimeError(f"expected {c} unique cache handles")
            suffix_heads = set()
            for kind, rep in VISITS:
                self.batch(shape, c, PREFIX + SUFFIX, CACHED_REPLY, 1, kind, rep, prefixes,
                           windows, handles, suffix_heads)
        finally:
            if handles:
                self.json_request("/st/release", dict(handles=handles))

    async def open_loop(self, payloads, lengths, offsets, key):
        import aiohttp

        timeout = aiohttp.ClientTimeout(total=self.args.timeout)
        async with aiohttp.ClientSession(timeout=timeout,
                                         connector=aiohttp.TCPConnector(limit=0)) as session:
            start = time.perf_counter()

            async def send(index, offset):
                p, o = lengths[index]
                detail = dict(row=index, target=offset, p=p, o=o)
                await asyncio.sleep(max(0, start + offset - time.perf_counter()))
                headers = {"Content-Type": "application/json", "X-ST-Request-Id": f"{key}.{index}"}
                try:
                    detail["sent"] = time.perf_counter() - start
                    async with session.post(self.args.url.rstrip("/") + "/v1/completions",
                                            data=payloads[index], headers=headers) as response:
                        raw = await response.read()
                        detail["done"] = time.perf_counter() - start
                        if response.status != 200:
                            excerpt = raw[:300].decode(errors="replace")
                            raise RuntimeError(f"HTTP {response.status}: {excerpt}")
                    result = json.loads(raw)
                    usage, reasons = validate(result, 1, p, o, ignore_eos=False)
                    detail.update(count=usage["completion_tokens"], reason=reasons[0])
                    if self.args.side == "candidate":
                        detail["receipts_sha256"] = receipt_digest(result, 1)
                except Exception as exc:
                    detail["error"] = f"{type(exc).__name__}: {exc}"
                return detail

            return await asyncio.gather(*(send(i, offset) for i, offset in enumerate(offsets)))

    def mixed(self, rate, trace, kind, rep):
        key = self.key("P6", rate, kind, rep)
        row = dict(shape="P6", mode=1, rate=rate, c=64, kind=kind, rep=rep, ok=False,
                   source_sha256=trace["sha256"])
        try:
            gaps = trace["gap_seconds"]
            exact_rate = str(rate) in gaps
            offsets = list(accumulate(gaps[str(rate)] if exact_rate
                                      else (value * 2 / rate for value in gaps["2"])))
            lengths = [(p, o) for _, p, o in trace["rows"]]
            row["arrivals_sha256"] = digest(offsets)
            bodies, windows = [], []
            for i, (p, o) in enumerate(lengths):
                prompts, selected = self.corpus.draw(p, 1, f"{key}.{i}")
                bodies.append(completion(prompts[0], o, 1, seed(key, i), ignore_eos=False))
                windows.extend(selected)
            row["windows"] = digest(windows)
            row["input_sha256"] = digest(bodies)
            before = self.hits()
            results = asyncio.run(self.open_loop(list(map(encode, bodies)), lengths, offsets, key))
            row["detail"] = results
            if any("error" in item for item in results):
                raise RuntimeError("one or more mixed trace requests failed; see detail")
            row["s"] = max(item["done"] for item in results)
            row["completion_tokens"] = sum(item["count"] for item in results)
            row["prefix_hit_tokens"] = self.hits() - before
            self.audit(row)
            arrivals = sorted(item["sent"] for item in results)
            quarter, last = arrivals[len(arrivals) // 4], arrivals[-1]
            duration = last - quarter
            row["offered_rps"] = (len(arrivals) - 1 - len(arrivals) // 4) / duration
            row["departure_rps"] = sum(quarter < item["done"] <= last for item in results) / duration
            row["sustainable"] = row["departure_rps"] >= 0.9 * row["offered_rps"]
            row["ok"] = True
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self.append(row)

    def run(self, shape):
        if shape == "P6":
            trace = load_trace(self.args.trace)
            frozen_rates = [rate for rate in (2, 8) if rate in self.args.rates]
            for rate in frozen_rates + sorted(set(self.args.rates) - set(frozen_rates)):
                with self.group(shape, rate=rate, mode=1):
                    for kind, rep in VISITS:
                        self.mixed(rate, trace, kind, rep)
            return
        levels = sorted(set(self.args.levels), key=lambda c: (c != 8, c))
        if shape in ("P4", "W8"):
            for c in levels:
                self.corpus.used.clear()
                with self.group(shape, c=c, mode=1):
                    self.cached(shape, c)
            return
        p, o, modes = FIXED[shape]
        if self.args.mode != "all":
            modes = (int(self.args.mode == "sampled"),)
        for mode in modes:
            for c in levels:
                self.corpus.used.clear()
                with self.group(shape, c=c, mode=mode):
                    for kind, rep in VISITS:
                        self.batch(shape, c, p, o, mode, kind, rep)


def load_trace(path):
    trace = json.loads(path.read_text())
    rows = trace["rows"]
    if (len(rows) != 64 or len({index for index, _, _ in rows}) != 64
            or any(min(p, o) < 1 or p + o > 16384 for _, p, o in rows)):
        raise ValueError("expected 64 unique, positive-length Azure rows within the context cap")
    for rate in ("2", "8"):
        gaps = trace["gap_seconds"][rate]
        if len(gaps) != len(rows) or gaps[0] != 0 or any(
                not math.isfinite(v) or v <= 0 for v in gaps[1:]):
            raise ValueError(f"invalid arrival trace at nominal rate {rate}")
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("side", choices=("stock", "candidate"))
    parser.add_argument("shapes", choices=CHOICES, nargs="+")
    parser.add_argument("--label", help="result arm name, defaults to side")
    parser.add_argument("--levels", type=int, nargs="+", default=[8])
    parser.add_argument("--rates", type=int, nargs="+", default=[2, 8])
    parser.add_argument("--mode", choices=("all", "greedy", "sampled"), default="all",
                        help="override the registered decoding mode for fixed shapes")
    parser.add_argument("--url", default="http://127.0.0.1:8302")
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--harness", type=Path, default=Path("standard-tests/harness"))
    parser.add_argument("--stream", type=Path, default=Path("stream.npy"))
    parser.add_argument("--trace", type=Path, default=Path("mixed-trace.json"))
    parser.add_argument("--trial", default="dev-498-v1",
                        help="shared input draw tag for all matched arms")
    args = parser.parse_args()
    if not os.environ.get("REC"):
        parser.error("set REC to the persistent result directory")
    if (min(args.levels) < 1 or min(args.rates) < 1
            or not math.isfinite(args.timeout) or args.timeout <= 0):
        parser.error("levels, rates and timeout must be positive")
    if len(args.shapes) != len(set(args.shapes)):
        parser.error("each workload may occur once per invocation")
    if not args.trial.startswith("dev-") or not args.trial.isascii():
        parser.error("use an ASCII development draw tag beginning with dev-")
    args.label = args.label or args.side
    rec = Path(os.environ["REC"])
    rec.mkdir(parents=True, exist_ok=True)
    panel = Panel(args, rec)
    for shape in args.shapes:
        panel.corpus.used.clear()
        with panel.group(shape):
            panel.run(shape)
    return int(panel.failed)


if __name__ == "__main__":
    sys.exit(main())
