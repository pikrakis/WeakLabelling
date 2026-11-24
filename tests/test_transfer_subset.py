import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('prepare_transfer',
    Path(__file__).resolve().parents[1] / 'deployment/prepare_sounds_transfer.py')
transfer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(transfer)


class TransferSelectionTests(unittest.TestCase):
    def test_selection_covers_classes_and_is_reproducible_without_duplicates(self):
        records = [dict(filename=f'{i}.wav',labels=[label])
                   for i,label in enumerate(transfer.LABELS * 4)]
        selected = transfer.select(records, 25, 2, 42)
        self.assertEqual(len(selected),25)
        self.assertEqual(len({r['filename'] for r in selected}),25)
        for label in transfer.LABELS:
            self.assertGreaterEqual(sum(label in r['labels'] for r in selected),2)
        self.assertEqual(selected,transfer.select(records,25,2,42))

    def test_video_key_excludes_different_segments_of_same_video(self):
        self.assertEqual(transfer.video_key('Yabcdefghijk_0.000_10.000.wav'),
                         transfer.video_key('Yabcdefghijk_20.000_30.000.wav'))
