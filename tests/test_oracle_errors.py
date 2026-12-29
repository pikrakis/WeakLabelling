"""Check error assignments, threshold boundaries and inspection exports."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from inspect_oracle_errors import prediction_row, write_reports


class OracleErrorTests(unittest.TestCase):
    def test_errors_and_exports(self):
        rows = []
        for index, (labels, score, outcome) in enumerate([
                (['Dog'], .9, 'TP'), ([], .8, 'FP'), (['Dog'], .2, 'FN'),
                ([], .1, 'TN'), (['Dog'], .5, 'TP'), ([], .95, 'FP')]):
            record = dict(filename=f'hash__{index}.wav', path=f'/bank/{index}.wav',
                          group=f'source:{index}', labels=labels)
            row = prediction_row(record, score, 'Dog', .5)
            self.assertEqual(row['outcome'], outcome)
            rows.append(row)
        with tempfile.TemporaryDirectory() as work:
            summary = write_reports(rows, work, dict(target_class='Dog'))
            self.assertEqual([summary[k] for k in ('TP', 'FP', 'FN', 'TN')], [2, 2, 1, 1])
            root = Path(work)
            self.assertEqual((root/'false_positives.txt').read_text(), '/bank/5.wav\n/bank/1.wav\n')
            self.assertEqual((root/'false_negatives.txt').read_text(), '/bank/2.wav\n')
            with (root/'false_negatives.tsv').open() as stream:
                exported = list(csv.DictReader(stream, delimiter='\t'))
            self.assertEqual(exported[0]['filename'], '2.wav')
            self.assertEqual(exported[0]['manifest_filename'], 'hash__2.wav')
            self.assertEqual(json.loads((root/'summary.json').read_text())['FN'], 1)
            write_reports([rows[0]], work, {})
            self.assertEqual((root/'false_positives.txt').read_text(), '')


if __name__ == '__main__':
    unittest.main()
