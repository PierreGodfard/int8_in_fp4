"""Build the independent calibration sample from pinned dataset revisions.
Run in an empty private directory. See README.md for the required packages.

Outputs (in the current directory):
  calibration_v1.jsonl              the default set (~176 sequences)
  calibration_v1.jsonl.sha256       its SHA-256, in `sha256sum` format
  calibration_v1_small.jsonl        the deterministic ~5k-token subset (18 seq.)
  calibration_v1_small.jsonl.sha256

Record format (one JSON object per line, keys sorted, UTF-8, ensure_ascii=False):
  id, source, kind, chat, messages | text, max_tokens      (required fields)
  bucket, rank                                             (extra, informative)

Selection rule (identical for every bucket):
  1. Read the pinned file(s) of the source in file order, row by row.
  2. A row is ELIGIBLE for a bucket if it satisfies the bucket's stated
     filter (length in characters, language, number of turns, ...).
  3. Stop reading once every bucket fed by that source holds at least
     POOL_TARGET eligible rows, or after SCAN_CAP rows (whichever first);
     the decision is taken after each row, so the pool does not depend on
     batch sizes.
  4. Within each bucket, sort the eligible rows by
        sha256( SALT + "|" + bucket + "|" + stable_id )  (hex, ascending)
     after dropping duplicates (same key), and take the first n.
  No item is ever picked by hand.
"""

import gzip
import hashlib
import io
import json
import sys

try:
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem, hf_hub_download
except ImportError as e:  # pragma: no cover
    sys.exit(f"Missing dependency ({e}). Install with: pip install huggingface_hub pyarrow")

SALT = "llama-calib-v1-2026-12-09"
POOL_TARGET = 200          # eligible rows wanted per bucket before stopping
SCAN_CAP = 400_000         # hard cap on rows read per source

# --------------------------------------------------------------------------
# Pinned sources (dataset id, commit sha).
# --------------------------------------------------------------------------
REV = {
    "allenai/WildChat-1M":                 "7d6490e462285cf85d91eabea0f9a954fbddcd1f",
    "HuggingFaceTB/smoltalk":              "5feaf2fd3ffca7c237fc38d1861bc30365d48ffa",
    "databricks/databricks-dolly-15k":     "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a",
    "glaiveai/glaive-function-calling-v2": "e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac",
    "codeparrot/github-code-clean":        "c48d40f9e70f0196f8236901ee35807f7d6c44c0",
    "HuggingFaceFW/fineweb-edu":           "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
    "HuggingFaceFW/fineweb":               "9bb295ddab0e05d785b879661af7260fed5140fc",
    "HuggingFaceTB/finemath":              "e92b25a616738fe95dc186b64dfb19f9c8525594",
    "manu/project_gutenberg":              "164853d214065df26a630ee1ab91a0c39e461caf",
    "HuggingFaceFW/fineweb-2":             "af9c13333eb981300149d5ca60a8e9d659b276b9",
}

FS = HfFileSystem(token=False)
API = HfApi(token=False)


def die(msg):
    sys.exit("ERROR: " + msg)


def hkey(bucket, sid):
    return hashlib.sha256(f"{SALT}|{bucket}|{sid}".encode("utf-8")).hexdigest()


def need(row, field, src):
    """Return row[field] or stop with a clear error naming the source."""
    if not isinstance(row, dict) or field not in row:
        keys = sorted(row.keys()) if isinstance(row, dict) else type(row).__name__
        die(f"{src}: expected field '{field}' not found; row has {keys}")
    return row[field]


def hf_path(repo, path):
    return f"datasets/{repo}@{REV[repo]}/{path}"


def list_files(repo, prefix):
    files = API.list_repo_files(repo, repo_type="dataset", revision=REV[repo])
    out = sorted(f for f in files if f.startswith(prefix))
    if not out:
        die(f"{repo}@{REV[repo]}: no file under '{prefix}'")
    return out


def iter_parquet(repo, files, columns):
    """Yield rows (dicts) of the given parquet files in order, reading only
    the requested columns and only the row groups actually consumed."""
    for f in files:
        with FS.open(hf_path(repo, f), "rb") as fh:
            pf = pq.ParquetFile(fh)
            have = set(pf.schema_arrow.names)
            missing = [c for c in columns if c not in have]
            if missing:
                die(f"{repo}/{f}: missing columns {missing}; has {sorted(have)}")
            for batch in pf.iter_batches(batch_size=256, columns=columns):
                for row in batch.to_pylist():
                    yield row


def collect(src, rows, buckets):
    """buckets: dict name -> (n, fn(row) -> None | (stable_id, record_dict)).
    Implements steps 1-4 of the selection rule. Returns name -> list."""
    pools = {b: {} for b in buckets}
    scanned = 0
    for row in rows:
        scanned += 1
        for b, (_, fn) in buckets.items():
            if len(pools[b]) >= POOL_TARGET:
                continue  # pool for this bucket already full
            r = fn(row)
            if r is not None:
                sid, rec = r
                pools[b].setdefault(str(sid), rec)  # first occurrence wins
        if all(len(p) >= POOL_TARGET for p in pools.values()) or scanned >= SCAN_CAP:
            break
    out = {}
    for b, (n, _) in buckets.items():
        p = pools[b]
        if len(p) < n:
            die(f"{src}: bucket {b} has only {len(p)} eligible rows after {scanned} rows (need {n})")
        chosen = sorted(p.items(), key=lambda kv: hkey(b, kv[0]))[:n]
        out[b] = [(sid, rec) for sid, rec in chosen]
    print(f"  {src}: scanned {scanned} rows; " +
          ", ".join(f"{b}:{len(pools[b])}" for b in buckets), file=sys.stderr)
    return out


RECORDS = []


def emit(src, kind, bucket, picks, max_tokens):
    for rank, (sid, rec) in enumerate(picks):
        o = {"id": f"{bucket}/{sid}", "source": f"{src}@{REV[src]}", "kind": kind,
             "bucket": bucket, "rank": rank, "max_tokens": max_tokens}
        o.update(rec)  # supplies chat + messages | text
        RECORDS.append(o)


# --------------------------------------------------------------------------
# 1. WildChat-1M: real user conversations, no system prompt.
# --------------------------------------------------------------------------
def wildchat():
    src = "allenai/WildChat-1M"
    files = ["data/train-00000-of-00014.parquet"]
    cols = ["conversation_hash", "conversation", "language", "toxic", "redacted", "turn"]

    def msgs(row):
        conv = need(row, "conversation", src)
        out = []
        for i, t in enumerate(conv):
            role, content = need(t, "role", src), need(t, "content", src)
            if role != ("user" if i % 2 == 0 else "assistant") or not content or not content.strip():
                return None
            out.append({"role": role, "content": content})
        if len(out) < 2 or out[-1]["role"] != "assistant":
            return None
        return out

    def make(english, long_):
        def fn(row):
            if need(row, "toxic", src) or need(row, "redacted", src):
                return None
            if (need(row, "language", src) == "English") != english:
                return None
            turn = need(row, "turn", src)
            m = msgs(row)
            if m is None:
                return None
            chars = sum(len(x["content"]) for x in m)
            if long_:
                ok = turn >= 3 and 8_000 <= chars <= 200_000
            else:
                ok = turn == 1 and 100 <= chars <= 3_000
            if not ok:
                return None
            # dedupe key: hash of first user message (WildChat repeats prompts)
            sid = hashlib.sha256(m[0]["content"].encode("utf-8")).hexdigest()[:16]
            return sid, {"chat": True, "messages": m}
        return fn

    got = collect(src, iter_parquet(src, files, cols), {
        "wc_short_en": (12, make(True, False)),
        "wc_short_xx": (12, make(False, False)),
        "wc_long_en": (5, make(True, True)),
        "wc_long_xx": (5, make(False, True)),
    })
    emit(src, "chat_short", "wc_short_en", got["wc_short_en"], 1024)
    emit(src, "chat_short_multilingual", "wc_short_xx", got["wc_short_xx"], 1024)
    emit(src, "chat_long_multiturn", "wc_long_en", got["wc_long_en"], 4096)
    emit(src, "chat_long_multiturn_multilingual", "wc_long_xx", got["wc_long_xx"], 4096)


# --------------------------------------------------------------------------
# 2. smoltalk systemchats-30k: chats WITH a system prompt.
# --------------------------------------------------------------------------
def systemchats():
    src = "HuggingFaceTB/smoltalk"
    files = list_files(src, "data/systemchats-30k/train-")
    idx = [0]

    def rows():
        for r in iter_parquet(src, files, ["messages"]):
            r["_i"] = idx[0]
            idx[0] += 1
            yield r

    def fn(row):
        m = need(row, "messages", src)
        out = []
        for t in m:
            role, content = need(t, "role", src), need(t, "content", src)
            if role not in ("system", "user", "assistant") or not content:
                return None
            out.append({"role": role, "content": content})
        if not out or out[0]["role"] != "system" or out[-1]["role"] != "assistant":
            return None
        if not 300 <= sum(len(x["content"]) for x in out) <= 20_000:
            return None
        return f"row{row['_i']}", {"chat": True, "messages": out}

    got = collect(src, rows(), {"sys_chat": (16, fn)})
    emit(src, "chat_with_system_prompt", "sys_chat", got["sys_chat"], 1536)


# --------------------------------------------------------------------------
# 3. Dolly-15k: short human-written questions / instructions with context.
# --------------------------------------------------------------------------
def dolly():
    src = "databricks/databricks-dolly-15k"
    p = hf_hub_download(src, "databricks-dolly-15k.jsonl", repo_type="dataset",
                        revision=REV[src], token=False)

    def rows():
        with open(p, encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                if line.strip():
                    r = json.loads(line)
                    r["_i"] = i
                    yield r

    def qa(row):
        if need(row, "category", src) not in ("open_qa", "general_qa"):
            return None
        q, a = need(row, "instruction", src).strip(), need(row, "response", src).strip()
        if need(row, "context", src).strip() or not (10 <= len(q) <= 300) or not (20 <= len(a) <= 2000):
            return None
        return f"line{row['_i']}", {"chat": True, "messages": [
            {"role": "user", "content": q}, {"role": "assistant", "content": a}]}

    def ctx(row):
        if need(row, "category", src) not in ("closed_qa", "information_extraction", "summarization"):
            return None
        q, c, a = (need(row, k, src).strip() for k in ("instruction", "context", "response"))
        if not q or not a or not (500 <= len(c) <= 4000):
            return None
        return f"line{row['_i']}", {"chat": True, "messages": [
            {"role": "user", "content": f"{q}\n\n{c}"}, {"role": "assistant", "content": a}]}

    got = collect(src, rows(), {"qa_short": (24, qa), "instr_context": (8, ctx)})
    emit(src, "short_factual_question", "qa_short", got["qa_short"], 512)
    emit(src, "instruction_with_context", "instr_context", got["instr_context"], 1024)


# --------------------------------------------------------------------------
# 4. Glaive function calling v2: system prompt with JSON schemas, tool calls,
#    JSON tool responses (structured data inside a chat).
# --------------------------------------------------------------------------
def glaive():
    src = "glaiveai/glaive-function-calling-v2"
    p = hf_hub_download(src, "glaive-function-calling-v2.json", repo_type="dataset",
                        revision=REV[src], token=False)
    with open(p, encoding="utf-8") as fh:
        raw = fh.read()
    try:
        data = json.loads(raw)            # a top-level JSON array ...
    except json.JSONDecodeError:
        data = [json.loads(l) for l in raw.splitlines() if l.strip()]  # ... or JSON lines
    if not isinstance(data, list):
        die(f"{src}: unexpected top-level JSON type {type(data).__name__}")

    MARKS = [("USER:", "user"), ("ASSISTANT:", "assistant"), ("FUNCTION RESPONSE:", "ipython")]

    def parse(chat):
        # Split "USER: ... ASSISTANT: ... FUNCTION RESPONSE: ..." into turns.
        out, pos = [], 0
        while True:
            hits = [(chat.find(m, pos), m, r) for m, r in MARKS]
            hits = [h for h in hits if h[0] >= 0]
            if not hits:
                break
            i, m, r = min(hits)
            if out:
                out[-1]["content"] = chat[pos:i]
            out.append({"role": r, "content": ""})
            pos = i + len(m)
        if not out:
            return None
        out[-1]["content"] = chat[pos:]
        for t in out:
            t["content"] = t["content"].replace("<|endoftext|>", "").strip()
            if not t["content"]:
                return None
        return out

    def rows():
        for i, r in enumerate(data):
            r = dict(r)
            r["_i"] = i
            yield r

    def fn(row):
        sysm = need(row, "system", src).strip()
        if sysm.startswith("SYSTEM:"):
            sysm = sysm[len("SYSTEM:"):].strip()
        turns = parse(need(row, "chat", src))
        if not turns or "{" not in sysm or turns[0]["role"] != "user":
            return None
        if not any(t["role"] == "ipython" for t in turns):  # keep rows with a real tool call
            return None
        if turns[-1]["role"] != "assistant":
            return None
        if not 800 <= len(sysm) + sum(len(t["content"]) for t in turns) <= 12_000:
            return None
        return f"row{row['_i']}", {"chat": True,
                                   "messages": [{"role": "system", "content": sysm}] + turns}

    got = collect(src, rows(), {"tool_json": (12, fn)})
    emit(src, "tool_use_json_chat", "tool_json", got["tool_json"], 1536)


# --------------------------------------------------------------------------
# 5. Source code, 15 languages (github-code-clean, first shard).
# --------------------------------------------------------------------------
CODE_N = {"Python": 3, "JavaScript": 2, "Java": 2, "C++": 2, "TypeScript": 1, "C": 1,
          "C#": 1, "GO": 1, "Rust": 1, "PHP": 1, "Shell": 1, "SQL": 1, "HTML": 1,
          "Markdown": 1, "Ruby": 1}


def code():
    src = "codeparrot/github-code-clean"
    files = ["data/train-00000-of-00880.parquet"]
    seen = set()

    def make(lang):
        def fn(row):
            lg = need(row, "language", src)
            seen.add(lg)
            if lg != lang:
                return None
            c, path = need(row, "code", src), need(row, "path", src)
            if not 1_000 <= len(c) <= 40_000:
                return None
            low = path.lower()
            if any(s in low for s in ("node_modules/", "vendor/", ".min.", "/dist/", "generated")):
                return None
            if max(len(l) for l in c.splitlines()) > 400:  # skip minified / data blobs
                return None
            return f"{need(row, 'repo_name', src)}/{path}", {"chat": False, "text": c}
        return fn

    buckets = {f"code_{l}": (n, make(l)) for l, n in CODE_N.items()}
    rows = iter_parquet(src, files, ["code", "repo_name", "path", "language"])
    try:
        got = collect(src, rows, buckets)
    except SystemExit:
        print(f"  language values seen in {src}: {sorted(seen)}", file=sys.stderr)
        raise
    for l in CODE_N:
        emit(src, "source_code", f"code_{l}", got[f"code_{l}"], 1536)


# --------------------------------------------------------------------------
# 6. Web prose: FineWeb-Edu (expository, long contexts) and FineWeb (general).
# --------------------------------------------------------------------------
def web():
    src = "HuggingFaceFW/fineweb-edu"
    rows = iter_parquet(src, ["sample/10BT/000_00000.parquet"], ["id", "text"])

    def make(lo, hi):
        def fn(row):
            t = need(row, "text", src)
            return (need(row, "id", src), {"chat": False, "text": t}) if lo <= len(t) <= hi else None
        return fn

    got = collect(src, rows, {"edu_long": (6, make(20_000, 400_000)),
                              "edu_med": (6, make(2_000, 12_000))})
    emit(src, "long_document_expository", "edu_long", got["edu_long"], 4096)
    emit(src, "expository_prose", "edu_med", got["edu_med"], 1024)

    src = "HuggingFaceFW/fineweb"
    rows = iter_parquet(src, ["sample/10BT/000_00000.parquet"], ["id", "text"])
    got = collect(src, rows, {"web_general": (12, lambda r: (
        (need(r, "id", src), {"chat": False, "text": r["text"]})
        if 400 <= len(need(r, "text", src)) <= 8_000 else None))})
    emit(src, "general_web_text", "web_general", got["web_general"], 1024)


# --------------------------------------------------------------------------
# 7. Mathematics (FineMath-3plus): LaTeX-heavy web maths.
# --------------------------------------------------------------------------
def math():
    src = "HuggingFaceTB/finemath"
    rows = iter_parquet(src, ["finemath-3plus/train-00000-of-00128.parquet"], ["url", "text"])
    got = collect(src, rows, {"math": (10, lambda r: (
        (need(r, "url", src), {"chat": False, "text": r["text"]})
        if 3_000 <= len(need(r, "text", src)) <= 100_000 else None))})
    emit(src, "mathematics", "math", got["math"], 2048)


# --------------------------------------------------------------------------
# 8. Narrative prose: Project Gutenberg books (excerpt from 30% into the book,
#    so that the Gutenberg licence header is skipped).
# --------------------------------------------------------------------------
GUT = {"en": ("data/en-00000-of-00052-7cda8f63c262acf8.parquet", 2),
       "fr": ("data/fr-00000-of-00005-a475c3836a0ce5b5.parquet", 1),
       "de": ("data/de-00000-of-00003-f8e581c008ccc7f2.parquet", 1)}


def fiction():
    src = "manu/project_gutenberg"
    for lang, (f, n) in GUT.items():
        def fn(row):
            t = need(row, "text", src)
            if len(t) < 150_000:
                return None
            start = t.find("\n\n", int(0.3 * len(t)))
            if start < 0:
                return None
            return need(row, "id", src), {"chat": False, "text": t[start + 2:start + 2 + 40_000]}
        got = collect(src, iter_parquet(src, [f], ["id", "text"]), {f"fiction_{lang}": (n, fn)})
        emit(src, "narrative_prose_long", f"fiction_{lang}", got[f"fiction_{lang}"], 4096)


# --------------------------------------------------------------------------
# 9. Other natural languages: FineWeb-2, 12 languages x 2 documents.
# --------------------------------------------------------------------------
LANGS = ["deu_Latn", "fra_Latn", "spa_Latn", "ita_Latn", "por_Latn", "hin_Deva",
         "tha_Thai", "cmn_Hani", "jpn_Jpan", "kor_Hang", "rus_Cyrl", "arb_Arab"]


def multilingual():
    src = "HuggingFaceFW/fineweb-2"
    for lang in LANGS:
        first = list_files(src, f"data/{lang}/train/")[0]  # lexicographically first shard
        rows = iter_parquet(src, [first], ["id", "text"])
        b = f"multi_{lang}"
        got = collect(src, rows, {b: (2, lambda r: (
            (need(r, "id", src), {"chat": False, "text": r["text"]})
            if 1_000 <= len(need(r, "text", src)) <= 20_000 else None))})
        emit(src, "multilingual_web_text", b, got[b], 768)


# --------------------------------------------------------------------------
# Small (~5k token) subset: rank-0 item of these buckets, max_tokens reduced.
# --------------------------------------------------------------------------
SMALL = {"wc_short_en": 256, "wc_short_xx": 256, "wc_long_en": 512, "wc_long_xx": 256,
         "sys_chat": 256, "qa_short": 256, "instr_context": 256, "tool_json": 256,
         "code_Python": 256, "code_JavaScript": 256, "edu_long": 1024, "edu_med": 256,
         "web_general": 256, "math": 256, "fiction_en": 256, "multi_cmn_Hani": 256,
         "multi_rus_Cyrl": 256, "multi_deu_Latn": 256}


def write(path, recs):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    with open(path + ".sha256", "w") as fh:
        fh.write(f"{h}  {path}\n")
    print(f"wrote {path}: {len(recs)} records, sha256 {h}", file=sys.stderr)


def main():
    for step in (wildchat, systemchats, dolly, glaive, code, web, math, fiction, multilingual):
        print(f"[{step.__name__}]", file=sys.stderr)
        step()
    for r in RECORDS:  # final schema check
        for k in ("id", "source", "kind", "chat", "max_tokens"):
            if k not in r:
                die(f"record {r.get('id')} lacks '{k}'")
        if r["chat"] != ("messages" in r) or ("text" in r) == r["chat"]:
            die(f"record {r['id']}: chat flag inconsistent with messages/text")
    ids = [r["id"] for r in RECORDS]
    if len(ids) != len(set(ids)):
        die("duplicate ids")
    write("calibration_v1.jsonl", RECORDS)
    small = []
    for r in RECORDS:
        if r["rank"] == 0 and r["bucket"] in SMALL:
            s = dict(r)
            s["max_tokens"] = SMALL[r["bucket"]]
            small.append(s)
    if len(small) != len(SMALL):
        die("small subset incomplete")
    write("calibration_v1_small.jsonl", small)


if __name__ == "__main__":
    main()
