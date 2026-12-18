"""Same A08 protocol, with backfilled historical pages for the three capped issuers."""
import sys
from actions import paths
from router import execute

def main(task,name):
    if not __debug__ or task not in ('run','verify') or name=='A08':raise ValueError('run|verify new_id')
    paths(name)
    from src import feeds08
    previous=feeds08.FOLDERS
    try:
        feeds08.FOLDERS=previous+('tail_A08',)
        execute(name,task=='verify')
    finally:
        feeds08.FOLDERS=previous

if __name__=='__main__':main(*sys.argv[1:])
