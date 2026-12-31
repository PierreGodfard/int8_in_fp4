"""Offline checks of the single-device timing tables and diagnostic traces."""
from collections import Counter, defaultdict
import json
from math import isclose
from pathlib import Path
import re
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paper import matched


def timing(rows):
    summaries, orders, phases = matched.reduce_calls(rows)
    for name, table in [('matched', summaries), ('orders', orders), ('phases', phases)]:
        for row, saved in zip(table, matched.read(name), strict=True):
            assert {key: str(v) for key, v in row.items()} == saved, name
    assert (len(rows), len(summaries), len(phases)) == (392, 8, 12)
    for r, order in zip(summaries, orders, strict=True):
        case = [x for x in rows if x['task'] == r['task'] and int(x['batch']) == r['batch']
                and x['draw'] != '0']

        def seconds(arm, stage='confirm', launch=None):
            times = [float(x['elapsed_s']) for x in case if x['configuration'] == arm
                     and x['stage'] == stage and (launch is None or int(x['launch']) == launch)]
            assert len(times) == (6 if stage == 'confirm' and arm != 'native' and launch is None else 3)
            return mean(times)

        def screen(arm):
            return seconds(arm, 'screen')

        finalists = sorted(('standard', 'compact', 'wide'), key=screen)[:2]
        v, other = sorted(finalists, key=seconds)
        f = min(matched.FP, key=screen)
        assert (v, other, f) == (r['vllm_setting'], order['other'], r['fp4_build'])
        assert seconds(other) == order['other_s'] and r['vllm_x'] == 1
        for key, arm in [('vllm', v), ('native', 'native'), ('fp4', f)]:
            assert r[key + '_s'] == seconds(arm)
            assert isclose(r[key + '_x'], seconds(arm) / seconds(v))
        for i in (1, 2):
            assert isclose(order[f'fp4_{i}_x'], seconds(f, launch=i) / seconds(v, launch=i))
    for p in phases:
        assert p['task'] != 'C16384'
        total = sum(p[k + '_s'] for k in ('prefill', 'decode', 'handler_other', 'outside_handler'))
        assert isclose(total, p['http_s'])
        assert isclose(p['prefill_pct'] + p['decode_pct'] + p['other_pct'], 100)
    return {(r['task'], r['batch']): r['fp4_build'] for r in summaries}


def profiles(builds):
    groups = defaultdict(dict)
    clocks = {}
    for row in matched.read('profiles'):
        task, axis, label = row['task'], row['axis'], row['category']
        assert row['method'] == 'cupti' and row['batch'] == '8'
        assert row['configuration'] == builds[task, 8]
        assert row['phase'] == {'P2': 'prefill', 'P3': 'decode'}[task]
        clean, traced = float(row['clean_s']), float(row['traced_s'])
        assert clean > 0 and traced > 0 and clocks.setdefault(task, (clean, traced)) == (clean, traced)
        seconds = float(row['seconds'])
        assert seconds >= 0 and isclose(100 * seconds / traced, float(row['percent']))
        assert label not in groups[task, axis]
        groups[task, axis][label] = seconds
    assert len(groups) == 4
    for task in ('P2', 'P3'):
        component, operation = groups[task, 'component'], groups[task, 'operation']
        assert {'core', 'qkv', 'o', 'gate_up', 'down'} <= component.keys()
        assert 'vendor_gemm' in operation
        for group in (component, operation):
            assert isclose(sum(group.values()), clocks[task][1])
        for category in ('uncovered', 'overlap'):
            assert component[category] == operation[category]


def controls():
    shapes = matched.read('matched-shapes')
    registry = json.loads((ROOT / 'calibration/served-shapes.json').read_text())
    assert [[int(r[k]) for k in 'MKN'] for r in shapes] == registry
    assert Counter(r['products'] for r in shapes) == {'6': 140, '9': 46}
    tuning = matched.read('tuning')
    assert len(tuning) == 12 and len({x['sha256'] for x in tuning}) == 3
    for name, count in [('standard', 92), ('compact', 92), ('wide', 96)]:
        group = [x for x in tuning if x['configuration'] == name]
        assert {x['task'] for x in group} == {'P2', 'P3', 'P4', 'C16384'}
        digest, = {x['sha256'] for x in group}
        assert re.fullmatch('[0-9a-f]{64}', digest) and all(int(x['saved']) == count for x in group)


def reject_changes(rows):
    def reject(changed):
        try:
            matched.reduce_calls(changed)
        except ValueError:
            return
        raise AssertionError('Altered evidence accepted')

    reject(rows + rows[:1])
    reject(rows[1:])
    # The surviving finalists must agree with the ranking from the screen.
    reject([dict(r, elapsed_s='1000') if r['stage'] == 'screen'
            and r['configuration'] == 'standard' else r for r in rows])
    for change in [dict(elapsed_s='nan'), dict(input_sha256='0' * 64),
                   dict(worker_event_s='1'), dict(launch='2')]:
        reject([dict(rows[0], **change), *rows[1:]])


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Checks require Python without -O')
    observations = matched.read('observations')
    profiles(timing(observations))
    controls()
    reject_changes(observations)
    print('Verified eight cases, launch orders, phase totals, profile partitions and tuning records.')
