import unittest, json
from q7.samples import *
from q9.guard import OUT
from q9.train import read
from q7.device import exclusive
from unittest.mock import patch
from danseo.evidence import visible
class Protocol(unittest.TestCase):
    def test_paths(self):
        for k in ('base','adapter','lib'):
            self.assertRaises(ValueError,verify,**{k:ROOT/'other'})
        for op in ('is_symlink','is_junction'):
            with patch('pathlib.Path.'+op,return_value=True):
                self.assertRaises(ValueError,verify)
    def test_separation(self):
        a,b=read('train.json'),read('test.json')
        self.assertFalse({x['key'] for x in a}&{x['key'] for x in b})
        self.assertFalse({x['prompt'] for x in a}&{x['prompt'] for x in b})
        self.assertTrue(all(x['date']<'20261030' for x in a))
        self.assertTrue(all(x['date']<'20260601' for x in a if x['task'] in ['계약금액','매출액']))
        self.assertFalse({x['key'] for x in a}&{x['source_id'] for x in fetch()['docs'][:3]})
    def test_amount(self):
        self.assertEqual(fact('정정전 | 정정후\n계약금액 | 10,200 | 3,000')[2],'B')
        self.assertEqual(fact('정정전 | 정정후\n계약금액 | 9,200 | 10,000')[2],'A')
        self.assertIsNone(fact('정정전 | 정정후\n계약금액 | - | 10,000'))
    def test_order(self):
        p=read('inputs.json')
        for k,x in p.items():
            if not k.endswith('/24/0'):continue
            other=p[k[:-1]+'1']
            codes=list(x['options'].values())
            self.assertEqual(codes[1:]+codes[:1],list(other['options'].values()))
            self.assertEqual(x['choices'],other['choices'])
    def test_rolling(self):
        rows=fetch()
        days=sorted(k for k in rows if k.isdigit())
        self.assertEqual(len(days),34)
        p=read('inputs.json')
        for d in days:
            earlier=[x for x in rows['docs'] if x['published_at']<d]
            news=visible(earlier,d)
            self.assertEqual(news,visible(rows['docs'],d))
            for s in (24,30):
                c=rows[d]['plan']['codes']
                f=rows[d]['F'][str(s)]
                self.assertEqual(p[f'{d}/{s}/0']['prompt'],market_text(c,f,news))
    def test_manifest(self):
        for f,h in read('manifest.json').items():self.assertEqual(sha(ROOT/f),h)
    def test_decisions(self):
        p=read('inputs.json')
        for label in ('base','lora'):
            file=OUT/(label+'.jsonl')
            records=[json.loads(s) for s in file.read_text('utf8').splitlines()]
            keys={r['id'] for r in records}
            self.assertEqual(len(keys),len(records))
            self.assertTrue(all(k in keys for k in p if '/24/' in k and len(k.split('/')[-1])==1))
            for row in records:
                k=row['id']
                x=read('test.json')[int(k.split('/')[1])] if k.startswith('fact') else p[k]
                self.assertEqual(x['choices'][row['logits'].index(max(row['logits']))],row['answer'])
if __name__=='__main__':unittest.main()
