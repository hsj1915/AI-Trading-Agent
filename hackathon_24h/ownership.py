"""Reject cross-edition paths before running a model or creating artifacts."""
import os, sys
from pathlib import Path

ROOT = Path(__file__).absolute().parent
BOUND = Path(r'C:\AI_Trading_Agent\hackathon_24h')

def owned(path, base=ROOT):
    path = Path(path).absolute()
    if not path.is_relative_to(base) or not path.resolve().is_relative_to(base):
        raise ValueError("path outside edition")
    for p in [path,*path.parents]:
        if p.is_symlink() or p.is_junction() or (p.is_file() and p.stat().st_nlink>1):
            raise ValueError("linked path")
        if p==base: break
    return path

def check(exe=None,model=None):
    if ROOT!=BOUND or ROOT.resolve()!=BOUND or Path.cwd()!=ROOT:
        raise RuntimeError("incorrect working directory")
    expected=ROOT/'.venv/Scripts/python.exe'
    if owned(exe or sys.executable)!=expected or Path(sys.prefix)!=ROOT/'.venv':
        raise ValueError("incorrect python")
    if model is not None: owned(model,ROOT/'artifacts/models')
    for n in ('data','config','src','artifacts','local','tests'):
        owned(ROOT/n)
    return True
