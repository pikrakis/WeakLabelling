import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import soundfile as sf

from clip_classifier.data import LABELS, add_training_sources


class AdditionalSourceTests(unittest.TestCase):
    def test_union_labels_deduplication_and_validation_video_exclusion(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            weak='Yabcdefghijk_0.000_10.000.wav'
            validation_name='Ylmnopqrstuv_0.000_10.000.wav'
            overlap='Ylmnopqrstuv_10.000_20.000.wav'
            novel='YABCDEFGHIJK_0.000_10.000.wav'
            for filename in [weak,overlap,novel,'0.wav']:
                (root/filename).touch()
            train=[dict(filename=weak,path=str(root/weak),target=[1.]+[0.]*9)]
            validation=[dict(filename=validation_name,path=str(root/validation_name),target=[0.]*10)]
            real=root/'real.tsv'
            real.write_text('filename\tonset\toffset\tevent_label\n'+
                f'{weak}\t0\t1\tDog\n{overlap}\t0\t1\tCat\n'+
                f'{novel}\t0\t1\tDog\n{novel}\t1\t2\tSpeech\nmissing.wav\t0\t1\tCat\n')
            synthetic=root/'synthetic.tsv'
            synthetic.write_text('filename\tonset\toffset\tevent_label\n0.wav\t0\t1\tCat\n0.wav\t1\t2\tCat\n')
            for use_real,use_synthetic in [(False,False),(True,False),(False,True),(True,True)]:
                sources=[]
                if use_real:sources.append(('strong_real',real,root))
                if use_synthetic:sources.append(('synthetic',synthetic,root))
                merged,heldout,reports=add_training_sources(train,validation,sources)
                self.assertEqual(len(merged),1+int(use_real)+int(use_synthetic))
                self.assertEqual(heldout[0]['filename'],validation_name)
                self.assertEqual(merged[0]['target'],train[0]['target'])
                if use_real:
                    added=next(r for r in merged if r['source']=='strong_real')
                    self.assertEqual(sum(added['target']),2)
                    self.assertEqual(reports['strong_real']['excluded_validation_overlap'],[overlap])
                    self.assertEqual(reports['strong_real']['excluded_training_duplicate'],[weak])
                    self.assertEqual(reports['strong_real']['missing'],['missing.wav'])
                if use_synthetic:
                    self.assertEqual(sum(next(r for r in merged if r['source']=='synthetic')['target']),1)

    def test_missing_requested_source_is_not_silently_ignored(self):
        with self.assertRaisesRegex(ValueError,'requested but'):
            add_training_sources([],[],[('synthetic','/no/such/metadata.tsv','/no/such/audio')])

    def test_combined_training_and_resume_reuse_saved_sources(self):
        repository=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for filename in ['weak0.wav','weak1.wav','val.wav','real.wav','synth.wav']:
                sf.write(root/filename,.1*np.sin(2*np.pi*220*np.arange(4000)/16000),16000)
            (root/'weak.tsv').write_text('filename\tevent_labels\nweak0.wav\tSpeech\nweak1.wav\tDog\n')
            (root/'val.tsv').write_text('filename\tevent_labels\nval.wav\tSpeech\n')
            (root/'real.tsv').write_text('filename\tonset\toffset\tevent_label\nreal.wav\t0\t.1\tDog\nreal.wav\t.1\t.2\tSpeech\nval.wav\t0\t.1\tSpeech\n')
            (root/'synth.tsv').write_text('filename\tonset\toffset\tevent_label\nsynth.wav\t0\t.1\tCat\n')
            run=root/'run'
            env=dict(os.environ,TF_NUM_INTRAOP_THREADS='1',TF_NUM_INTEROP_THREADS='1',NUMBA_CACHE_DIR=str(root/'numba'))
            command=[sys.executable,'train_clip_classifier.py','--audio-dir',str(root),'--metadata',str(root/'weak.tsv'),
                     '--validation-audio-dir',str(root),'--validation-metadata',str(root/'val.tsv'),
                     '--output-dir',str(run),'--epochs','1','--batch-size','2','--dimension','16',
                     '--layers','1','--heads','2','--feedforward','32','--dropout','0',
                     '--include-strong-real','--strong-real-audio-dir',str(root),'--strong-real-metadata',str(root/'real.tsv'),
                     '--include-synthetic','--synthetic-audio-dir',str(root),'--synthetic-metadata',str(root/'synth.tsv'),
                     '--class-weighting','balanced']
            result=subprocess.run(command,cwd=repository,env=env,capture_output=True,text=True,timeout=180)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            config=json.loads((run/'config.json').read_text())
            self.assertEqual(config['training_source_counts'],{'weak':2,'strong_real':1,'synthetic':1})
            self.assertEqual(config['class_weighting'],'balanced')
            self.assertEqual(config['class_weight_statistics']['training_clips'],4)
            self.assertEqual(config['class_weight_statistics']['positive_counts'][:3],[2,2,1])
            metrics=json.loads((run/'best_metrics.json').read_text())
            self.assertAlmostEqual(metrics['train_objective'],metrics['train_weighted_bce'],places=5)
            self.assertAlmostEqual(sum(v['validation_weighted_bce'] for v in metrics['classes'].values()),
                                   metrics['validation_weighted_bce'],places=5)
            manifest=json.loads((run/'split_manifest.json').read_text())
            self.assertEqual(len(manifest['train']),4)
            self.assertEqual(len(manifest['validation']),1)
            self.assertEqual(manifest['additional_source_reports']['strong_real']['excluded_validation_overlap'],['val.wav'])
            original=(run/'split_manifest.json').read_bytes()
            normalization=(run/'normalization.npz').read_bytes()
            # Resuming must not reread or repartition the source metadata.
            (root/'real.tsv').write_text('changed metadata')
            resumed=subprocess.run([sys.executable,'train_clip_classifier.py','--resume',str(run),'--epochs','2'],
                                   cwd=repository,env=env,capture_output=True,text=True,timeout=180)
            self.assertEqual(resumed.returncode,0,resumed.stdout+resumed.stderr)
            self.assertEqual((run/'split_manifest.json').read_bytes(),original)
            self.assertEqual((run/'normalization.npz').read_bytes(),normalization)
            predicted=subprocess.run([sys.executable,'predict_clip_classifier.py','--run-dir',str(run),
                                      '--audio',str(root/'val.wav')],cwd=repository,env=env,
                                     capture_output=True,text=True,timeout=120)
            self.assertEqual(predicted.returncode,0,predicted.stdout+predicted.stderr)
            self.assertEqual(len(json.loads(predicted.stdout)['probabilities']),10)
