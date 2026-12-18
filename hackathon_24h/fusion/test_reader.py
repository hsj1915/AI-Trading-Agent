import unittest
from fusion.prepare_reader import split

class ReaderTest(unittest.TestCase):
    def test_boundary_and_duplicates(self):
        examples = [dict(id='a', day='20260301', text='100 | 80', target='A'),
                    dict(id='b', day='20260401', text='90 | 95', target='B')]
        tables = split(examples, '20260401')
        self.assertEqual([x['key'] for x in tables['train.json']], ['a'])
        self.assertEqual([x['key'] for x in tables['test.json']], ['b'])
        self.assertEqual(tables['inputs.json'], {})
        with self.assertRaises(ValueError):
            split(examples + [dict(examples[0],id='c',day='20260402')], '20260401')
