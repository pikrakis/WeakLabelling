"""Resample training-only DESED Scaper recipes and render them on demand."""
import hashlib
import json
import warnings
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import librosa
import numpy as np

from .data import FEATURE_CONFIG, LABELS, extract_features, frame_targets, pad_features, waveform_features


_worker_mixer = None


def _initialize_worker(mixer):
    global _worker_mixer
    _worker_mixer = mixer


def _prepare_sample(mixer, epoch, index, record, cache):
    if record is None:
        return (mixer if mixer is not None else _worker_mixer).sample(epoch, index)
    features = extract_features(record['path'], cache)
    return features, frame_targets(record, len(features))


class OnlineSynthetic:
    def __init__(self, recipes, foreground, background, seed):
        self.foreground = foreground.resolve()
        self.background = background.resolve()
        self.seed = seed
        self.recipes = []
        digest = hashlib.sha256()
        source_files = set()
        for path in sorted(recipes.rglob('*.jams')):
            raw = path.read_bytes()
            digest.update(raw)
            annotations = json.loads(raw)['annotations']
            sandbox = next(a['sandbox']['scaper'] for a in annotations if a['namespace'] == 'scaper')
            bg, = sandbox['bg_spec']
            events = sandbox['fg_spec']
            self._relocate(bg, self.background, source_files)
            for event in events:
                self._relocate(event, self.foreground, source_files)
            # Keep only settings used by the renderer. The original JAMS also
            # carries large repeated label inventories and output paths.
            settings = {key: sandbox[key] for key in (
                'duration', 'sr', 'ref_db', 'n_channels', 'fade_in_len', 'fade_out_len',
                'protected_labels', 'allow_repeated_label', 'allow_repeated_source',
                'reverb', 'peak_normalization', 'quick_pitch_time') if key in sandbox}
            self.recipes.append((settings, bg, events))
        if not self.recipes:
            raise ValueError(f'No training Scaper .jams recipes found in {recipes}')
        missing = sorted(path for path in source_files if not path.is_file())
        if missing:
            examples = ', '.join(map(str, missing[:3]))
            raise ValueError(f'Missing {len(missing)} source audio files required by the training JAMS. Examples: {examples}')
        self.fingerprint = digest.hexdigest()
        try:
            from scaper import Scaper
        except ImportError as error:
            raise ValueError(f'Online synthetic SED could not import Scaper: {error}') from error
        self.scaper = Scaper

    @staticmethod
    def _relocate(spec, root, source_files):
        label, source = spec[:2]
        if label[0] != 'const' or source[0] != 'const':
            raise ValueError('Expected a fixed source file and class in the DESED JAMS recipe')
        original = Path(source[1])
        path = root / original.parent.name / original.name
        source_files.add(path)
        spec[1] = ['const', str(path)]

    def _scene(self, epoch, index):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, epoch + 1, index]))
        settings, background, events = self.recipes[rng.integers(len(self.recipes))]
        mixer = self.scaper(settings['duration'], str(self.foreground), str(self.background),
                            protected_labels=settings.get('protected_labels', []),
                            random_state=int(rng.integers(2**32)))
        for key in ('sr', 'ref_db', 'n_channels', 'fade_in_len', 'fade_out_len'):
            setattr(mixer, key, settings[key])
        mixer.add_background(*map(tuple, background[:3]))
        for event in events:
            mixer.add_event(*(tuple(value) if value is not None else None
                              for value in (event[:6] + event[7:])))
        return mixer, settings

    def sample(self, epoch, index, audio=True):
        mixer, settings = self._scene(epoch, index)
        # Scaper normalizes over-range mixtures before the reverb conversion.
        from scaper.scaper_warnings import ScaperWarning
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message=r'^Soundscape audio is clipping!$',
                                    category=ScaperWarning, module=r'^scaper\.core$')
            warnings.filterwarnings('ignore', message=r'^Peak normalization applied to fix clipping',
                                    category=ScaperWarning, module=r'^scaper\.core$')
            warnings.filterwarnings('error', message=r'^invalid value encountered in cast',
                                    category=RuntimeWarning, module=r'^soxbindings\.effects$')
            waveform, _, annotations, _ = mixer.generate(
                audio_path=None, jams_path=None, no_audio=not audio,
                allow_repeated_label=settings['allow_repeated_label'],
                allow_repeated_source=settings['allow_repeated_source'],
                reverb=settings['reverb'], disable_sox_warnings=True,
                disable_instantiation_warnings=True,
                peak_normalization=settings.get('peak_normalization', False),
                fix_clipping=True,
                quick_pitch_time=settings.get('quick_pitch_time', False))
        record = {'events': [dict(onset=start, offset=end, label=label)
                             for start, end, label in annotations if label in LABELS]}
        rate = FEATURE_CONFIG['sample_rate']
        if not audio:
            # Centered feature extraction has one frame at zero plus full hops.
            return None, frame_targets(record, 1 + round(rate * settings['duration']) // FEATURE_CONFIG['hop_length'])
        waveform = np.asarray(waveform, dtype=np.float32).reshape(-1, settings['n_channels']).mean(axis=1)
        if settings['sr'] != rate:
            waveform = librosa.resample(waveform, orig_sr=settings['sr'], target_sr=rate)
        features = waveform_features(waveform)
        return features, frame_targets(record, len(features))

    def batches(self, records, cache, mean, std, batch_size, count, epoch, workers=4):
        if workers < 1:
            raise ValueError('Online synthetic workers must be positive')
        order = np.random.default_rng(np.random.SeedSequence([self.seed, epoch, count])).permutation(len(records) + count)
        if not len(order):
            return
        if workers == 1:
            pool = ThreadPoolExecutor(max_workers=1)
        else:
            # Loky starts fresh CPU processes without importing the training
            # entry point and initializing TensorFlow/CUDA in every worker.
            from joblib.externals.loky import ProcessPoolExecutor
            pool = ProcessPoolExecutor(
                max_workers=workers, initializer=_initialize_worker, initargs=(self,),
                env={'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1',
                     'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                     'VECLIB_MAXIMUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1',
                     'NUMBA_NUM_THREADS': '1'})

        def submit(indices):
            return [
                pool.submit(_prepare_sample, self if workers == 1 else None,
                            epoch, int(index) - len(records),
                            records[index] if index < len(records) else None, cache)
                for index in indices
            ]

        selections = iter(order[start:start + batch_size]
                          for start in range(0, len(order), batch_size))
        with pool:
            pending = deque()
            for _ in range(2):
                indices = next(selections, None)
                if indices is not None:
                    pending.append(submit(indices))
            while pending:
                # Consume futures in shuffled clip order, regardless of which
                # worker finishes first, so worker count cannot change batches.
                results = [future.result() for future in pending.popleft()]
                indices = next(selections, None)
                if indices is not None:
                    pending.append(submit(indices))
                inputs = pad_features([(features - mean) / std for features, _ in results])
                padded = np.zeros((*inputs['valid_frames'].shape, len(LABELS)), dtype=np.float32)
                for index, (_, target) in enumerate(results):
                    padded[index, :len(target)] = target
                yield inputs, padded
