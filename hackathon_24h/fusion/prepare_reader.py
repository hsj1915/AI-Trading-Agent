"""Convert a local chronological disclosure CSV for q7.train on a fresh checkout."""
import csv
import json
from datetime import datetime
from q7.guard import ROOT, OUT, LORA, verify, sha, owned

def split(records, cutoff):
    def date(s):
        if len(s) != 8 or not s.isdigit():
            raise ValueError("Expected YYYYMMDD")
        return datetime.strptime(s, "%Y%m%d")
    limit = date(cutoff)
    train, test, seen, texts = [], [], set(), set()
    for r in records:
        key, text, target = (r[k].strip() for k in ('id','text','target'))
        normalized = ''.join(text.split())
        if not key or not text or key in seen or normalized in texts or target not in ('A','B','C'):
            raise ValueError('Invalid or duplicate disclosure')
        seen.add(key)
        texts.add(normalized)
        rows = train if date(r['day']) < limit else test
        rows.append(dict(key=key, date=r['day'], task='sales', choices='ABC', target=target,
                         prompt='매출액 당기와 전기를 비교하라. A 증가 B 감소 C 불명확. 열 순서는 당기, 전기, 전기대비다.\n'+text))
    if not train or not test:
        raise ValueError('Need data on both sides of cutoff')
    return {'train.json':train, 'test.json':test, 'inputs.json':{}}

def main(cutoff):
    verify()
    if any(OUT.iterdir()) or any(LORA.iterdir()):
        raise FileExistsError("Nonempty D03 run or adapter directory. Existing runs are immutable.")
    src = owned(ROOT/'data'/'sales.csv')
    with src.open(encoding='utf-8-sig', newline='') as f:
        tables = split(csv.DictReader(f), cutoff)
    files = [src, owned(ROOT/'fusion/prepare_reader.py')]
    for name, rows in tables.items():
        path = owned(OUT/name)
        with path.open('x', encoding='utf8') as f:
            json.dump(rows, f, ensure_ascii=False)
        files.append(path)
    with owned(OUT/'manifest.json').open('x', encoding='utf8') as f:
        json.dump({str(p.relative_to(ROOT)):sha(p) for p in files}, f)
    print('train:', len(tables['train.json']), 'test:', len(tables['test.json']))

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('cutoff')
    main(parser.parse_args().cutoff)
