from ownership import ROOT, owned, check

RAW = ROOT/'data/D01'
OUT = ROOT/'artifacts/experiments/D01'
CODE = ROOT/'danseo'

def guard():
    check()
    for base in [RAW,OUT,CODE,ROOT/'config']:
        owned(base)
        if base.exists():
            for p in base.rglob('*'):
                owned(p,base)

def child(base,name):
    if base not in (RAW,OUT,CODE) or not name or '/' in name or '\\' in name or ':' in name or '..' in name:
        raise ValueError('path')
    return owned(base/name,base)
