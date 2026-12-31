"""Extra test for 526 E1. Enable both PV banks and retain saturation cases."""
import argparse, sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parent))
import edge525 as e
def one():
    case=e.odd_fixture()
    for key in case.k0[4:]:
        key[0]=-1024
    return case
def verify():
    case=one()
    truth,clips,checks=e.reference(case)
    e.verify_scalar(case,truth)
    for h in range(4,8):
        vals=[partials for *_,pv in checks[h]['rows'].values() for partials in pv]
        assert all(any(row[d]!=0 for row in vals) for d in range(4))
    print(e.information(case,truth,clips))
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='--cpu':verify()
    else:
        e.fixtures=lambda:[one()]
        e.run(SimpleNamespace(out=Path(sys.argv[1]),mode='eightt',cpu=False))
