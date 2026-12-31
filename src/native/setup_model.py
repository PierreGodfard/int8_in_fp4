"""Load the tokenizer pinned alongside the integer model."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def tokenizer():
    from transformers import AutoTokenizer
    checkpoint = ROOT/'tokenizer'
    path = checkpoint/'tokenizer.json'
    data = path.read_bytes()
    blob = hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()
    if blob != '5cc5f00a5b203e90a27a3bd60d1ec393b07971e8':
        raise ValueError(f'Unexpected checkpoint tokenizer: {blob}')
    return AutoTokenizer.from_pretrained(str(checkpoint),local_files_only=True,use_fast=True)
