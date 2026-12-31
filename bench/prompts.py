"""Prompts of SPEC v1 section 3.2: PG-19 books, development/official split, windows every 256 tokens inside a book,
draws keyed by (workload, stage, level or block).

Build the token stream once on the pod (downloads the pinned dataset without a token; tokenizer from a local directory):
    python3 prompts.py build --tokenizer-dir /path/to/checkpoint --out /root/st-data
writes stream.npy (int32 LE, books concatenated in dataset order) and stream.json (length, sha256, book lengths, shard hashes).
Encodings (ASCII): key = "<W>|<A or B>|<level or block>"; a draw sorts the eligible windows (b, j) of the pool by
SHA256(seed || "|" || key || "|" || b || "|" || j); window (b, j) = tokens [256 j, 256 j + P - 1) of book b."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np

REPO, REV, BOS, STRIDE = "emozilla/pg19-test", "c5e39bf32e33f9111323aa68d7d9000d22722035", 128000, 256


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build(tokenizer_dir, out):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    import pyarrow.parquet as pq
    root = Path(snapshot_download(REPO, repo_type="dataset", revision=REV, allow_patterns=["*.parquet"]))
    files = sorted(root.rglob("*.parquet"))  # dataset order = sorted shard names, rows in file order
    tok = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    parts, books = [], []
    for f in files:
        for text in pq.read_table(f, columns=["text"]).column("text").to_pylist():
            ids = tok(text, add_special_tokens=False).input_ids
            books.append(len(ids))
            parts.append(np.asarray(ids, dtype="<i4"))
    stream = np.concatenate(parts).astype("<i4")
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    np.save(out / "stream.npy", stream)
    meta = dict(source=REPO, revision=REV, files={str(f.relative_to(root)): sha256_file(f) for f in files},
                tokenizer_dir=str(tokenizer_dir), n_books=len(books), book_lengths=books, length=int(stream.size),
                sha256=hashlib.sha256(stream.tobytes()).hexdigest())
    (out / "stream.json").write_text(json.dumps(meta, indent=1))
    print("books", len(books), "tokens", stream.size, "sha256", meta["sha256"])


def load_stream(path):
    """Load stream.npy and check it against the length and SHA-256 in the stream.json beside it."""
    path = Path(path)
    s = np.load(path).astype("<i4", copy=False)
    meta = json.loads(path.with_suffix(".json").read_text())
    got = hashlib.sha256(s.tobytes()).hexdigest()
    if got != meta["sha256"] or s.size != meta["length"] or sum(meta["book_lengths"]) != s.size:
        raise ValueError(f"stream {path}: sha256 {got} length {s.size} differ from stream.json")
    return s, meta


def seed_bytes(tag):
    """'dev-...' -> its ASCII bytes; otherwise the 64 hex digits of a 32-byte beacon seed."""
    if tag.startswith("dev-"):
        return tag.encode("ascii")
    b = bytes.fromhex(tag)
    if len(b) != 32:
        raise ValueError("a test seed has 32 bytes")
    return b


class Pool:
    """Eligible windows of one prompt length in the development (b % 5 == 0) or official books."""

    def __init__(self, stream, meta, P, pool):
        assert pool in ("dev", "official")
        self.S, self.P, self.pool = stream, P, pool
        lens = meta["book_lengths"]
        self.off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        self.win = [(b, j) for b, L in enumerate(lens) if (b % 5 == 0) == (pool == "dev")
                    for j in range(0, max(0, (L - (P - 1)) // STRIDE + 1) if L >= P - 1 else 0)]

    def sha256(self):
        return hashlib.sha256("".join(f"{b},{j}\n" for b, j in self.win).encode()).hexdigest()

    def draw(self, seed, key):
        pre = seed + b"|" + key.encode() + b"|"
        return sorted(self.win, key=lambda w: hashlib.sha256(pre + f"{w[0]}|{w[1]}".encode()).digest())

    def prompt(self, w):
        s = int(self.off[w[0]]) + STRIDE * w[1]
        return [BOS] + self.S[s:s + self.P - 1].tolist()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--tokenizer-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    build(a.tokenizer_dir, a.out)
