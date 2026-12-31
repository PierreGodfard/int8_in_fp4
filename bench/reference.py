"""Use the full pool of timed requests from each eligible FlashInfer restart."""
from collections import defaultdict
import math
from statistics import mean


def saved_calls(rows):
    calls = defaultdict(list)
    for row in rows:
        if row['state'] != 'saved' or int(row['budget']) != 32768:
            continue
        if int(row['loaded']) <= 0 or int(row['written']) != 0:
            raise ValueError('A saved visit must load an existing tuning file without writing one')
        key = row['task'], int(row['batch'])
        for i in (1, 2, 3):
            value = float(row[f'rep{i}_s'])
            if not math.isfinite(value) or value <= 0:
                raise ValueError('Invalid reference time')
            calls[key].append(value)
    return dict(calls)


def normalize_visits(rows):
    """Attach the same reference to every visit, including fresh diagnostics."""
    refs = {k: mean(vals) for k, vals in saved_calls(rows).items()}
    for row in rows:
        key = row['task'], int(row['batch'])
        if key not in refs:
            raise ValueError(f'No saved 32768-token reference for {key}')
        row['stock_s'] = refs[key]
        row['vs_vllm'] = float(row['mean_s']) / refs[key]
