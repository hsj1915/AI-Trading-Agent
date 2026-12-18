"""Use stable triangular substitution for long correlated sequences."""
import q9.device as device
from .triangular import install
from .fp32 import *
if __name__=='__main__':
    guard()
    hashes=[sha(ROOT/'q7eval'/f) for f in ['fp32.py','triangular.py','train9.py']]
    p=owned(OUT/'triangular.json')
    if p.exists():assert train.read(p.name)==hashes
    else:train.save(p.name,hashes)
    device.install=install
    train.network=stable
    train.launch()
