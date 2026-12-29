"""Train clip classification with optional frame-level SED and masked feature prediction."""
import argparse
import json
import sys
import math
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import tensorflow as tf

from clip_classifier.data import (FEATURE_CONFIG, LABELS, BalancedBatchSampler, add_training_sources, batches, read_manifest,
                                  training_statistics, read_strong_manifest, sed_batches, strong_frame_counts)
from clip_classifier.model import build_inspection_model, build_models
from clip_classifier.checkpoint import load_checkpoint, save_checkpoint
from clip_classifier.cache import DEFAULT_FEATURE_CACHE, legacy_cache_directories, reuse_legacy_features
from clip_classifier.losses import (FrequencyWeightedBCE, binary_frequency_weights, frequency_weight_statistics,
                                    SoftmaxKLDivergence, clip_loss_terms, clip_probabilities,
                                    frame_attention_agreement,
                                    frame_attention_mixed_pair, frame_bce, masked_feature_mse,
                                    weak_sed_ranking_agreement)

from clip_classifier.masked import read_unlabeled_manifest, masked_batches
from clip_classifier.task_sampling import PersistentTaskSampler, persistent_batches, task_rounds


@tf.keras.utils.register_keras_serializable(package='ClipClassifier')
def batch_mean_bce(targets, logits):
    """Sum independent class losses per clip, then average clips in the batch."""
    elementwise = tf.nn.sigmoid_cross_entropy_with_logits(
        labels=tf.cast(targets, logits.dtype), logits=logits)
    return tf.reduce_mean(tf.reduce_sum(elementwise, axis=-1))


def clip_metrics(targets, probabilities, threshold=0.5):
    truth, predicted = targets.astype(bool), probabilities >= threshold
    tp = (truth & predicted).sum(axis=0)
    fp = (~truth & predicted).sum(axis=0)
    fn = (truth & ~predicted).sum(axis=0)
    tn = (~truth & ~predicted).sum(axis=0)
    denominator = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denominator, out=np.zeros(len(LABELS)), where=denominator != 0)
    return dict(macro_f1=float(f1.mean()),
                micro_f1=float(2 * tp.sum() / max(1, denominator.sum())), threshold=threshold,
                classes={label: dict(f1=float(f1[i]), positive_clips=int(truth[:, i].sum()),
                                    predicted_positive_clips=int(predicted[:, i].sum()),
                                    precision=float(tp[i] / max(1, tp[i] + fp[i])),
                                    recall=float(tp[i] / max(1, tp[i] + fn[i])),
                                    tp=int(tp[i]), fp=int(fp[i]), fn=int(fn[i]), tn=int(tn[i]))
                         for i, label in enumerate(LABELS)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sed-only', action='store_true',
                        help='Train the frame classifier on strong labels without a clip classification task')
    parser.add_argument('--select-by-sed-validation', action='store_true',
                        help='Select checkpoints and stop early using strong-label validation frame BCE')
    parser.add_argument('--weak-sed-agreement-weight', type=float, default=0.,
                        help='Weight of clip-to-SED ranking agreement on weak training clips')
    parser.add_argument('--masked-only', action='store_true',
                        help='Pretrain only on masked unlabeled features; no clip/SED tasks')
    parser.add_argument('--pretrained-encoder', type=Path,
                        help='Initialize encoder and normalization from a masked-only pretraining run')
    parser.add_argument('--audio-dir', type=Path)
    parser.add_argument('--metadata', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--feature-cache-dir', type=Path,
                        help='Shared feature cache (default: project/feature_cache); may be overridden on resume')
    parser.add_argument('--resume', type=Path, help='Resume this run from its last completed epoch checkpoint')
    parser.add_argument('--patience', type=int, help='Stop after N epochs without lower validation BCE; default: disabled')
    parser.add_argument('--validation-audio-dir', type=Path)
    parser.add_argument('--validation-metadata', type=Path)
    parser.add_argument('--validation-start-epoch', type=int, default=1,
                        help='First epoch to validate after training (1-based, default: 1)')
    parser.add_argument('--validation-fraction', type=float, default=0.2)
    dataset_root = Path(__file__).resolve().parent.parent / 'data/desed_2022'
    parser.add_argument('--include-strong-real', action='store_true',
                        help='Include real strong data in the task(s) chosen by --strong-real-task')
    parser.add_argument('--strong-real-audio-dir', type=Path,
                        default=dataset_root / 'audio/train/strong_label_real')
    parser.add_argument('--strong-real-metadata', type=Path,
                        default=dataset_root / 'downloads/audioset_strong.tsv')
    parser.add_argument('--include-synthetic', action='store_true',
                        help='Include synthetic data in the task(s) chosen by --synthetic-task')
    parser.add_argument('--synthetic-audio-dir', type=Path,
                        default=dataset_root / 'dcase_synth/audio/train/synthetic21_train/soundscapes')
    parser.add_argument('--synthetic-metadata', type=Path,
                        default=dataset_root / 'dcase_synth/metadata/train/synthetic21_train/soundscapes.tsv')
    parser.add_argument('--online-synthetic-clips', type=int, default=0,
                        help='Generate this many strongly labeled Scaper clips per training epoch')
    parser.add_argument('--online-synthetic-workers', type=int, default=4,
                        help='CPU processes preparing online SED clips (default: 4; 1 uses a thread)')
    parser.add_argument('--online-synthetic-jams', type=Path,
                        help='Directory containing DESED training JAMS with original Scaper specs')
    parser.add_argument('--online-synthetic-foreground', type=Path,
                        help='DESED training foreground soundbank (class subdirectories)')
    parser.add_argument('--online-synthetic-background', type=Path,
                        help='DESED training background soundbank (label subdirectories)')
    parser.add_argument('--strong-real-task', choices=['clip', 'sed', 'both'], default='clip')
    parser.add_argument('--synthetic-task', choices=['clip', 'sed', 'both'], default='clip')
    parser.add_argument('--sed-head', choices=['linear', 'autoregressive', 'transformer'], default='linear',
                        help='SED decoder; GRU and Transformer decoders use teacher forcing during strong training')
    parser.add_argument('--sed-hidden-units', type=int, default=128,
                        help='GRU units in autoregressive SED decoder (default: 128)')
    parser.add_argument('--sed-decoder-dimension', type=int, default=128)
    parser.add_argument('--sed-decoder-layers', type=int, default=2)
    parser.add_argument('--sed-decoder-heads', type=int, default=4)
    parser.add_argument('--sed-decoder-feedforward', type=int, default=512)
    parser.add_argument('--sed-decoder-dropout', type=float, default=0.1)
    parser.add_argument('--sed-loss-weight', type=float, default=1.0,
                        help='Weight of frame BCE: sum classes, mean valid frames per clip, mean clips')
    parser.add_argument('--sed-class-weighting', choices=['none', 'balanced'], default='none',
                        help='Weight positive and negative SED BCE by strong training frame counts')
    parser.add_argument('--sed-agreement-weight', type=float, default=0.0,
                        help='Weight of attention-based prediction agreement on strongly labeled frames')
    parser.add_argument('--sed-negative-agreement-weight', type=float, default=0.0,
                        help='Weight of attention-based prediction agreement between negative strong frame labels')
    parser.add_argument('--sed-mixed-pair-weight', type=float, default=0.0,
                        help='Weight of attention-based logit ranking on opposite strong frame labels')
    parser.add_argument('--sed-mixed-pair-margin', type=float, default=1.0,
                        help='Required positive-minus-negative logit gap for the mixed-pair loss')
    parser.add_argument('--include-unlabeled', action='store_true',
                        help='Train masked feature prediction on unlabeled audio')
    parser.add_argument('--unlabeled-audio-dir', type=Path,
                        default=dataset_root / 'audio/train/unlabel_in_domain')
    parser.add_argument('--unlabeled-metadata', type=Path,
                        default=dataset_root / 'metadata/train/unlabel_in_domain.tsv')
    parser.add_argument('--masked-feature-weight', type=float, default=1.0)
    parser.add_argument('--mask-fraction', type=float, default=0.3,
                        help='Fraction of valid frames hidden (default: 0.3)')
    parser.add_argument('--mask-span-frames', type=int, default=10,
                        help='Contiguous masking block length in feature frames (default: 10 = 0.24 s)')
    parser.add_argument('--masked-hidden-units', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=20)
    parser.add_argument('--validation-batch-size', type=int,
                        help='Validation clips per batch (defaults to --batch-size, overridable on resume)')
    parser.add_argument('--batch-sampling', choices=['balanced', 'shuffle'], default='shuffle',
                        help='Training sampling: shuffle (default) or exactly balanced class counts')
    parser.add_argument('--task-sampling', choices=['exhaustive', 'balanced'], default='exhaustive',
                        help='Exhaust each pool (default), or one update per enabled task per clip batch')
    parser.add_argument('--class-weighting', choices=['none', 'balanced'], default='none',
                        help='Optional training-frequency weights for positive/negative BCE terms')
    parser.add_argument('--clip-loss', choices=['bce', 'softmax-kl'], default='bce',
                        help='Clip objective: independent sigmoid BCE, or normalized positive labels with softmax KL')
    parser.add_argument('--ignore-empty-labels', action='store_true',
                        help='Exclude recordings without target events from clip training and validation')
    parser.add_argument('--learning-rate', type=float, default=1e-4)
    parser.add_argument('--dimension', type=int, default=128)
    parser.add_argument('--encoder', choices=['transformer', 'bigru'], default='transformer',
                        help='Encoder type; bigru uses dimension/2 GRU units in each direction')
    parser.add_argument('--speech-head', choices=['attention', 'mlp'], default='attention',
                        help='Use class attention for Speech (default) or separate masked mean/max + MLP')
    parser.add_argument('--speech-hidden-units', type=int, default=128,
                        help='Hidden units in the optional speech MLP (default: 128)')
    parser.add_argument('--heads', type=int, default=4)
    parser.add_argument('--queries-per-class', type=int, default=1,
                        help='Pooling vectors per class; exact selected atom count in dictionary mode (default: 1)')
    parser.add_argument('--query-aggregation', choices=['concat', 'sum', 'dictionary'], default='concat',
                        help='Concatenate contexts, sum scores, or select shared queries per recording/class')
    parser.add_argument('--pooling', choices=['attention', 'selected_sequence'], default='attention')
    parser.add_argument('--selection-threshold', type=float, default=0.5,
                        help='Initial learnable per-class selection threshold')
    parser.add_argument('--selection-hidden-units', type=int, default=128)
    parser.add_argument('--selection-continuity-weight', type=float, default=0.0,
                        help='L1 adjacent sigmoid-score penalty for selected_sequence pooling')
    parser.add_argument('--query-dictionary-size', type=int, default=0,
                        help='Shared learned query pool size M; required for dictionary aggregation')
    parser.add_argument('--context-source', choices=['encoder', 'input'], default='encoder',
                        help='Attention-weighted context values: encoder features (default) or normalized input')
    parser.add_argument('--normalize-queries', action='store_true',
                        help='L2-normalize each query before scoring encoder frames (default: disabled)')
    parser.add_argument('--orthogonality-weight', type=float, default=0.0,
                        help='Weight of within-class normalized-query orthogonality penalty (default: 0)')
    parser.add_argument('--cross-class-orthogonality-weight', type=float, default=0.0,
                        help='Mean squared cosine penalty between queries of different classes (default: 0)')
    parser.add_argument('--attention-smoothness-weight', type=float, default=0.0,
                        help='Weight of squared adjacent attention differences (default: 0, disabled)')
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--attention-distance-bias', type=float, default=0.0,
                        help='Symmetric encoder attention penalty per frame of distance (default: 0)')
    parser.add_argument('--transformer-gpu-split', type=int,
                        help='Put this many initial Transformer blocks on GPU 0 and the rest on GPU 1')
    parser.add_argument('--feedforward', type=int, default=512)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Probability threshold for validation F1 (default: 0.5)')
    args = parser.parse_args()
    if args.validation_start_epoch < 1:
        parser.error('--validation-start-epoch must be positive')
    if args.masked_only or (args.resume and (args.resume / 'config.json').is_file() and
            json.loads((args.resume / 'config.json').read_text()).get('training_mode') == 'masked-only'):
        if args.online_synthetic_clips or any((args.online_synthetic_jams, args.online_synthetic_foreground,
                                               args.online_synthetic_background)):
            parser.error('Online synthetic data is for supervised SED training')
        if args.select_by_sed_validation or args.weak_sed_agreement_weight:
            parser.error('--select-by-sed-validation and --weak-sed-agreement-weight require supervised SED training')
        if args.clip_loss != 'bce' or args.ignore_empty_labels:
            parser.error('--clip-loss softmax-kl and --ignore-empty-labels require clip classification')
        from clip_classifier.pretraining import run_masked_pretraining
        run_masked_pretraining(args, parser)
        return
    saved_config = None
    if args.resume:
        if not (args.resume / 'last.keras').is_file():
            parser.error('No last.keras resume checkpoint in this run. Older best.keras files do not '
                         'contain the full training state needed for exact resuming.')
        saved_config = json.loads((args.resume / 'config.json').read_text())
        if (saved_config.get('loss_reduction') != 'sum_over_classes_mean_over_batch'
                or saved_config.get('features') != FEATURE_CONFIG or saved_config.get('labels') != LABELS):
            parser.error('Saved objective, preprocessing, or label order does not match this implementation')
        allowed = {'resume', 'epochs', 'patience', 'feature_cache_dir', 'validation_batch_size',
                   'online_synthetic_workers'}
        for token in sys.argv[1:]:
            if token.startswith('--') and token.split('=')[0][2:].replace('-', '_') not in allowed:
                parser.error('With --resume, only --epochs, --patience, --feature-cache-dir, --validation-batch-size, and --online-synthetic-workers may be supplied; other settings '
                             'come from the saved configuration')
        supplied = {token.split('=')[0] for token in sys.argv[1:]}
        for key in vars(args):
            if key in allowed:
                continue
            if key in saved_config:
                value = saved_config[key]
                if key in ('audio_dir', 'metadata', 'output_dir', 'validation_audio_dir', 'validation_metadata',
                           'strong_real_audio_dir', 'strong_real_metadata', 'synthetic_audio_dir', 'synthetic_metadata',
                           'unlabeled_audio_dir', 'unlabeled_metadata', 'pretrained_encoder', 'online_synthetic_jams',
                           'online_synthetic_foreground', 'online_synthetic_background'):
                    value = Path(value) if value else None
                setattr(args, key, value)
        args.output_dir = args.resume
        if '--epochs' not in supplied:
            args.epochs = saved_config['epochs']
        if '--patience' not in supplied:
            args.patience = saved_config.get('patience')
        if '--validation-batch-size' not in supplied:
            args.validation_batch_size = saved_config.get('validation_batch_size')
        if '--online-synthetic-workers' not in supplied:
            args.online_synthetic_workers = saved_config.get('online_synthetic_workers', 4)
    elif not args.output_dir or (not args.sed_only and not all((args.audio_dir, args.metadata))):
        parser.error('--audio-dir, --metadata, and --output-dir are required for a new run')
    if args.validation_batch_size is None:
        args.validation_batch_size = args.batch_size
    if args.validation_batch_size < 1:
        parser.error('--validation-batch-size must be positive')
    args.feature_cache_dir = Path(args.feature_cache_dir or
        (saved_config or {}).get('feature_cache_dir') or DEFAULT_FEATURE_CACHE).resolve()
    if args.patience is not None and args.patience < 1:
        parser.error('--patience must be a positive integer')
    if not math.isfinite(args.selection_threshold) or not 0 < args.selection_threshold < 1:
        parser.error('--selection-threshold must be in (0,1)')
    if args.selection_hidden_units < 1:
        parser.error('--selection-hidden-units must be positive')
    if not math.isfinite(args.selection_continuity_weight) or args.selection_continuity_weight < 0:
        parser.error('--selection-continuity-weight must be finite and nonnegative')
    if args.pooling == 'selected_sequence' and (
            args.queries_per_class != 1 or args.query_aggregation != 'concat'
            or args.query_dictionary_size or args.context_source != 'encoder'
            or args.orthogonality_weight or args.cross_class_orthogonality_weight
            or args.attention_smoothness_weight):
        parser.error('selected_sequence requires one query/class and encoder contexts; use --selection-continuity-weight instead of attention penalties')
    if args.queries_per_class < 1:
        parser.error('--queries-per-class must be a positive integer')
    if args.query_aggregation == 'dictionary':
        if args.query_dictionary_size < args.queries_per_class:
            parser.error('--query-dictionary-size must be at least --queries-per-class')
        if args.orthogonality_weight or args.cross_class_orthogonality_weight:
            parser.error('Class query orthogonality penalties are unavailable for a shared dictionary')
    elif args.query_dictionary_size:
        parser.error('--query-dictionary-size requires --query-aggregation dictionary')
    if args.speech_hidden_units < 1:
        parser.error('--speech-hidden-units must be a positive integer')
    if not math.isfinite(args.orthogonality_weight) or args.orthogonality_weight < 0:
        parser.error('--orthogonality-weight must be finite and nonnegative')
    if not math.isfinite(args.cross_class_orthogonality_weight) or args.cross_class_orthogonality_weight < 0:
        parser.error('--cross-class-orthogonality-weight must be finite and nonnegative')
    if not math.isfinite(args.attention_smoothness_weight) or args.attention_smoothness_weight < 0:
        parser.error('--attention-smoothness-weight must be finite and nonnegative')
    if args.orthogonality_weight > 0 and args.queries_per_class > args.dimension:
        parser.error('Orthogonal query count cannot exceed --dimension')
    if not 0 <= args.threshold <= 1:
        parser.error('--threshold must be a finite value between 0 and 1')
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        parser.error('epochs, batch-size, and learning-rate must be positive')
    if bool(args.validation_audio_dir) != bool(args.validation_metadata):
        parser.error('Supply both validation arguments or neither')
    if not 0 < args.validation_fraction < 1:
        parser.error('validation-fraction must be between 0 and 1')
    if not args.resume and args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error('output-dir must be empty or new; existing runs are never overwritten')
    if not math.isfinite(args.sed_loss_weight) or args.sed_loss_weight <= 0:
        parser.error('--sed-loss-weight must be finite and positive')
    if not math.isfinite(args.masked_feature_weight) or args.masked_feature_weight <= 0:
        parser.error('--masked-feature-weight must be finite and positive')
    if not 0 < args.mask_fraction < 1:
        parser.error('--mask-fraction must be strictly between 0 and 1')
    if args.mask_span_frames < 1 or args.masked_hidden_units < 1:
        parser.error('--mask-span-frames and --masked-hidden-units must be positive')
    online = None
    if args.online_synthetic_workers < 1:
        parser.error('--online-synthetic-workers must be positive')
    online_count = args.online_synthetic_clips
    online_paths = (args.online_synthetic_jams, args.online_synthetic_foreground,
                    args.online_synthetic_background)
    if online_count < 0 or bool(online_count) != any(online_paths) or (online_count and not all(online_paths)):
        parser.error('Set a positive --online-synthetic-clips and all three online synthetic paths together')
    if online_count and (args.batch_sampling != 'shuffle' or args.task_sampling != 'exhaustive'):
        parser.error('Online synthetic SED requires shuffled batches and exhaustive task sampling')
    sed_enabled = (online_count > 0 or (args.include_strong_real and args.strong_real_task != 'clip') or
                   (args.include_synthetic and args.synthetic_task != 'clip'))
    if not math.isfinite(args.sed_agreement_weight) or args.sed_agreement_weight < 0:
        parser.error('--sed-agreement-weight must be finite and nonnegative')
    if not math.isfinite(args.sed_mixed_pair_weight) or args.sed_mixed_pair_weight < 0:
        parser.error('--sed-mixed-pair-weight must be finite and nonnegative')
    if not math.isfinite(args.sed_mixed_pair_margin) or args.sed_mixed_pair_margin <= 0:
        parser.error('--sed-mixed-pair-margin must be finite and positive')
    if not math.isfinite(args.sed_negative_agreement_weight) or args.sed_negative_agreement_weight < 0:
        parser.error('--sed-negative-agreement-weight must be finite and nonnegative')
    sed_pair_losses = bool(args.sed_agreement_weight or args.sed_negative_agreement_weight
                           or args.sed_mixed_pair_weight)
    if sed_pair_losses and (not sed_enabled or args.encoder != 'transformer'):
        parser.error('SED agreement and mixed-pair losses require a Transformer and a strong source assigned to sed or both')
    if args.sed_class_weighting != 'none' and not sed_enabled:
        parser.error('--sed-class-weighting balanced requires a strong source assigned to sed or both')
    if args.sed_only:
        if not sed_enabled:
            parser.error('--sed-only requires a strong source assigned to sed')
        if (args.audio_dir or args.metadata
                or (args.include_strong_real and args.strong_real_task != 'sed')
                or (args.include_synthetic and args.synthetic_task != 'sed')
                or args.task_sampling == 'balanced'
                or args.class_weighting == 'balanced'):
            parser.error('--sed-only requires strong sources assigned to sed and exhaustive task sampling')
    if args.sed_hidden_units < 1:
        parser.error('--sed-hidden-units must be positive')
    if args.sed_head in ('autoregressive', 'transformer') and not sed_enabled:
        parser.error('Autoregressive SED decoders require an included dataset assigned to sed or both')
    if args.select_by_sed_validation and not sed_enabled:
        parser.error('--select-by-sed-validation requires frame-level SED training')
    weak_agreement_weight = args.weak_sed_agreement_weight
    if args.clip_loss == 'softmax-kl' and (args.sed_only or args.class_weighting != 'none'):
        parser.error('--clip-loss softmax-kl requires clip training and --class-weighting none')
    if args.ignore_empty_labels and args.sed_only:
        parser.error('--ignore-empty-labels applies to clip training, not --sed-only')
    clip_loss_name = 'kl' if args.clip_loss == 'softmax-kl' else 'bce'
    clip_loss_label = 'KL' if args.clip_loss == 'softmax-kl' else 'BCE'
    if not math.isfinite(weak_agreement_weight) or weak_agreement_weight < 0:
        parser.error('--weak-sed-agreement-weight must be finite and nonnegative')
    if weak_agreement_weight and (args.sed_only or not sed_enabled):
        parser.error('--weak-sed-agreement-weight requires joint weak and frame-level SED training')
    select_sed = args.sed_only or args.select_by_sed_validation or bool(weak_agreement_weight)
    selection_loss = 'validation_sed_bce' if select_sed else 'validation_'+clip_loss_name
    selection_f1 = 'sed_frame_macro_f1' if select_sed else 'macro_f1'
    if args.sed_head == 'transformer':
        if (min(args.sed_decoder_dimension, args.sed_decoder_layers, args.sed_decoder_heads,
                args.sed_decoder_feedforward) < 1
                or args.sed_decoder_dimension % args.sed_decoder_heads):
            parser.error('Transformer decoder needs positive sizes and dimension divisible by heads')
        if not math.isfinite(args.sed_decoder_dropout) or not 0 <= args.sed_decoder_dropout < 1:
            parser.error('--sed-decoder-dropout must be in [0,1)')
    if sed_enabled and not args.validation_metadata:
        parser.error('SED requires explicit validation metadata with onset/offset annotations')
    if not math.isfinite(args.attention_distance_bias) or args.attention_distance_bias < 0:
        parser.error('--attention-distance-bias must be finite and nonnegative')
    if args.attention_distance_bias and args.encoder != 'transformer':
        parser.error('--attention-distance-bias requires --encoder transformer')
    transformer_devices = None
    if args.transformer_gpu_split is not None:
        split = args.transformer_gpu_split
        if not args.sed_only or args.encoder != 'transformer' or args.sed_head != 'linear':
            parser.error('--transformer-gpu-split requires --sed-only, a Transformer and --sed-head linear')
        if not 0 < split < args.layers:
            parser.error('--transformer-gpu-split must leave at least one Transformer block on each GPU')
        physical_gpus = tf.config.list_physical_devices('GPU')
        if len(physical_gpus) != 2:
            parser.error('--transformer-gpu-split requires exactly two visible GPUs (set CUDA_VISIBLE_DEVICES)')
        try:
            for gpu in physical_gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as error:
            parser.error(f'Cannot configure GPU memory growth before training: {error}')
        transformer_devices = ['/GPU:0'] * split + ['/GPU:1'] * (args.layers - split)
        print(f'Transformer blocks: {split} on GPU 0, {args.layers - split} on GPU 1; '
              'linear SED head and losses on GPU 1', flush=True)
    tf.keras.utils.set_random_seed(args.seed)
    tf.config.experimental.enable_op_determinism()
    if args.resume:
        manifest = json.loads((args.output_dir / 'split_manifest.json').read_text())
        train, validation = manifest['train'], manifest['validation']
        unlabeled_train = manifest.get('unlabeled_train', [])
        unlabeled_report = manifest.get('unlabeled_report', {})
        sed_train = manifest.get('sed_train', [])
        sed_validation = manifest.get('sed_validation', [])
        additional_reports = manifest.get('additional_source_reports', {})
        missing, missing_validation = manifest['missing_training_source'], manifest['missing_validation_source']
        absent = [r['path'] for r in train + validation + sed_train + unlabeled_train if not Path(r['path']).is_file()]
        if absent:
            parser.error(f'Saved split audio is missing: {absent[0]}')
    else:
        records, missing = ([], []) if args.sed_only else read_manifest(args.metadata, args.audio_dir)
    if not args.resume and args.validation_metadata:
        train = records
        validation, missing_validation = read_manifest(args.validation_metadata, args.validation_audio_dir)
        if {r['filename'] for r in train} & {r['filename'] for r in validation}:
            parser.error('Training and validation filenames overlap')
    elif not args.resume:
        if len(records) < 2:
            parser.error('Need at least two available clips for train/validation splitting')
        indices = np.random.default_rng(args.seed).permutation(len(records))
        size = max(1, min(len(records) - 1, round(len(records) * args.validation_fraction)))
        validation = [records[i] for i in indices[:size]]
        train = [records[i] for i in indices[size:]]
        missing_validation = []
    if not args.resume:
        sources = []
        sed_sources = []
        if args.include_strong_real:
            entry = ('strong_real', args.strong_real_metadata, args.strong_real_audio_dir)
            if args.strong_real_task in ('clip', 'both'):
                sources.append(entry)
            if args.strong_real_task in ('sed', 'both'):
                sed_sources.append(entry)
        if args.include_synthetic:
            entry = ('synthetic', args.synthetic_metadata, args.synthetic_audio_dir)
            if args.synthetic_task in ('clip', 'both'):
                sources.append(entry)
            if args.synthetic_task in ('sed', 'both'):
                sed_sources.append(entry)
        try:
            train, validation, additional_reports = add_training_sources(train, validation, sources)
            sed_train, _, sed_reports = add_training_sources([], validation, sed_sources)
            for name, metadata, audio_dir in sed_sources:
                temporal, _ = read_strong_manifest(metadata, audio_dir)
                lookup = {r['path']: r['events'] for r in temporal}
                for record in sed_train:
                    if record['source'] == name:
                        record['events'] = lookup[record['path']]
            additional_reports.update({name + '_sed': report for name, report in sed_reports.items()})
        except ValueError as error:
            parser.error(str(error))
    if not args.resume:
        sed_validation = []
    if sed_enabled and not args.resume:
        try:
            temporal, _ = read_strong_manifest(args.validation_metadata, args.validation_audio_dir)
            lookup = {r['path']: r for r in temporal}
            sed_validation = [lookup[r['path']] for r in validation]
        except ValueError as error:
            parser.error(str(error))
    if not args.resume:
        unlabeled_train, unlabeled_report = [], {}
        if args.include_unlabeled:
            try:
                unlabeled_train, unlabeled_report = read_unlabeled_manifest(
                    args.unlabeled_metadata, args.unlabeled_audio_dir, train + sed_train + validation)
                if not unlabeled_train:
                    raise ValueError('No usable unlabeled clips after missing-file and overlap checks')
            except (ValueError, OSError) as error:
                parser.error(str(error))
    if online_count:
        from clip_classifier.online_synthetic import OnlineSynthetic
        try:
            online = OnlineSynthetic(*online_paths, args.seed)
        except (ValueError, KeyError, OSError, StopIteration) as error:
            parser.error(f'Online synthetic setup failed: {error}')
        if args.resume and saved_config.get('online_synthetic_recipe_sha256') != online.fingerprint:
            parser.error('Online synthetic training JAMS changed since this run was created')
        print(f'Online synthetic SED: {len(online.recipes)} training recipes; '
              f'{online_count} generated clips per epoch; '
              f'CPU workers={args.online_synthetic_workers}, prefetch=2 batches', flush=True)
    empty_label_exclusions = (manifest.get('empty_label_exclusions', {'train': [], 'validation': []})
                              if args.resume else {'train': [], 'validation': []})
    masked_validation = manifest.get('masked_validation', validation) if args.resume else validation
    if args.ignore_empty_labels:
        if not args.resume:
            empty_label_exclusions = {name: [r for r in records if not any(r['target'])]
                                      for name, records in (('train', train), ('validation', validation))}
            train = [r for r in train if any(r['target'])]
            validation = [r for r in validation if any(r['target'])]
        print(f'Empty-label clip recordings excluded: train={len(empty_label_exclusions["train"])}, '
              f'validation={len(empty_label_exclusions["validation"])}', flush=True)
    if weak_agreement_weight and not any(r.get('source', 'weak') == 'weak' for r in train):
        parser.error('--weak-sed-agreement-weight requires available weak training clips')
    if weak_agreement_weight and not (sed_train or online_count):
        parser.error('--weak-sed-agreement-weight requires available strong training clips')
    normalization_train = list({r['path']: r for r in train + sed_train + unlabeled_train}.values())
    if not ((sed_train or online_count) if args.sed_only else train) or not validation:
        parser.error('Training and validation must both contain available audio')
    try:
        sampling_pool = sed_train if args.sed_only else train
        sampler = (BalancedBatchSampler(sampling_pool, args.batch_size)
                   if args.batch_sampling == 'balanced' else None)
    except ValueError as error:
        parser.error(str(error))
    weight_statistics = (saved_config.get('class_weight_statistics') if args.resume else
                         frequency_weight_statistics(train, balanced=args.class_weighting == 'balanced') if train else None)
    if args.clip_loss == 'softmax-kl':
        for split_name, records in (('training', train), ('validation', validation)):
            empty = [r['filename'] for r in records if not any(r['target'])]
            if empty:
                parser.error(f'Softmax KL cannot normalize empty labels: {len(empty)} {split_name} recordings; first: {empty[0]}')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(labels=LABELS, features=FEATURE_CONFIG, checkpoint_selection='lowest_'+selection_loss,
                  loss_reduction='sum_over_classes_mean_over_batch',
                  tensorflow_version=tf.__version__, normalization='per-mel-bin training frames only')
    config['clip_output_activation'] = 'softmax' if args.clip_loss == 'softmax-kl' else 'sigmoid'
    config['training_source_counts'] = dict(Counter(record.get('source', 'weak') for record in train))
    config['sed_training_source_counts'] = dict(Counter(r['source'] for r in sed_train))
    if online:
        config['online_synthetic_recipe_sha256'] = online.fingerprint
        config['sed_training_source_counts']['online_synthetic'] = online_count
    config['sed_loss_reduction'] = 'sum_classes_mean_valid_frames_per_clip_mean_clips'
    config['sed_class_weighting'] = args.sed_class_weighting
    if args.sed_class_weighting == 'balanced':
        config['sed_weighted_bce_reduction'] = 'sum_classes_and_valid_frames_divide_by_batch_size_times_mean_training_frames'
    config['unlabeled_training_clips'] = len(unlabeled_train)
    config['masked_feature_loss'] = 'MSE: mean mel bins, mean masked valid frames per clip, mean clips'
    config['masked_feature_validation'] = 'fixed masks on existing validation audio; never trained on'
    config['mask_replacement'] = 'zero in normalized feature space'
    config['source_sampling'] = ('class-balanced SED batches based on clip-level event presence'
                                 if args.sed_only and sampler is not None else
                                 'equal task updates anchored to clip batches; persistent shuffled auxiliary pools'
                                 if args.task_sampling == 'balanced' else
                                 'round-robin clip/SED/masked-feature batches; exhaust each pool once (except optional balanced clip sampling)')
    config['class_weight_statistics'] = weight_statistics
    if not args.resume and args.query_aggregation == 'dictionary':
        config['dictionary_selection'] = 'dynamic'
    if not args.resume and args.context_source == 'input':
        config['input_context_pooling'] = 'linear_power'
    if not args.resume:
        (args.output_dir / 'config.json').write_text(json.dumps(config, indent=2))
        (args.output_dir / 'split_manifest.json').write_text(json.dumps(
            dict(train=train, sed_train=sed_train, sed_validation=sed_validation,
                 unlabeled_train=unlabeled_train, unlabeled_report=unlabeled_report, validation=validation,
                 masked_validation=masked_validation, missing_training_source=missing,
                 missing_validation_source=missing_validation,
                 empty_label_exclusions=empty_label_exclusions,
                 additional_source_reports=additional_reports), indent=2))
    print(f'Training sources: {config["training_source_counts"]}', flush=True)
    if args.include_unlabeled:
        print(f'Masked feature training: {len(unlabeled_train)} unlabeled clips; '
              f'missing={len(unlabeled_report["missing"])}, '
              f'excluded overlap={len(unlabeled_report["excluded_overlap"])}; '
              f'mask fraction={args.mask_fraction:g}, span={args.mask_span_frames} frames, '
              f'loss weight={args.masked_feature_weight:g}', flush=True)
    if sed_enabled:
        print(f'SED training sources: {config["sed_training_source_counts"]}; '
              f'loss weight={args.sed_loss_weight}; frame BCE weighting={args.sed_class_weighting}', flush=True)
    if args.class_weighting == 'balanced':
        if weight_statistics is None:
            parser.error('Saved frequency-weighting statistics are missing')
        print('BCE class weights from training clips only (positive / negative):', flush=True)
        for i, label in enumerate(LABELS):
            print(f'  {label}: {weight_statistics["positive_weights"][i]:.6f} / '
                  f'{weight_statistics["negative_weights"][i]:.6f}', flush=True)
    for source, report in additional_reports.items():
        print(f'  {source}: added={report["included"]}, missing={len(report["missing"])}, '
              f'excluded validation overlap={len(report["excluded_validation_overlap"])}, '
              f'excluded training duplicates={len(report["excluded_training_duplicate"])}', flush=True)
    for name, split in ([] if args.sed_only else [('train', train), ('validation', validation)]):
        support = np.asarray([r['target'] for r in split]).sum(axis=0)
        print(f'{name}: {len(split)} clips; positive support {dict(zip(LABELS, support.tolist()))}', flush=True)
        if np.any(support == 0):
            print(f'WARNING: {name} has classes without positive examples; see saved metrics.', flush=True)
    print(f'Missing source audio excluded: {len(missing) + len(missing_validation)}', flush=True)
    cache = args.feature_cache_dir
    previous_cache = (saved_config or {}).get('feature_cache_dir')
    if args.resume and (saved_config.get('feature_cache_dir') != str(cache)
                        or saved_config.get('validation_batch_size') != args.validation_batch_size):
        saved_config.update(feature_cache_dir=str(cache), validation_batch_size=args.validation_batch_size)
        (args.output_dir / 'config.json').write_text(json.dumps(saved_config, indent=2))
    print(f'Shared feature cache: {cache}', flush=True)
    print(f'Batch size: training={args.batch_size}, validation={args.validation_batch_size}', flush=True)
    legacy_directories = legacy_cache_directories(args.output_dir)
    if previous_cache:
        legacy_directories.append(Path(previous_cache))
    imported = reuse_legacy_features(cache, legacy_directories)
    print(f'Legacy feature cache reuse: {imported["linked"]} hard-linked (no duplicate feature data), '
          f'{imported["copied"]} copied across filesystems; originals retained.', flush=True)
    sed_weighted_bce = None
    if args.sed_class_weighting == 'balanced':
        if args.resume:
            frame_statistics = saved_config.get('sed_frame_weight_statistics')
            if frame_statistics is None:
                parser.error('Saved SED frame weighting statistics are missing')
        else:
            if sed_train:
                positive, negative = strong_frame_counts(sed_train, cache)
            else:
                positive = negative = np.zeros(len(LABELS))
            if online:
                print('Estimating online synthetic frame frequencies from 512 fixed recipe draws.', flush=True)
                estimates = np.zeros(len(LABELS))
                frame_count = 0
                for index in range(512):
                    _, targets = online.sample(-1, index, audio=False)
                    estimates += targets.sum(axis=0)
                    frame_count += len(targets)
                positive = positive + estimates * (online_count / 512)
                negative = negative + (frame_count - estimates) * (online_count / 512)
            pos_weights, neg_weights = binary_frequency_weights(positive, negative)
            if online:
                # A finite calibration draw can miss a label that appears later.
                pos_weights[positive == 0] = 1.
                neg_weights[negative == 0] = 1.
            frame_statistics = dict(positive_counts=positive.tolist(), negative_counts=negative.tolist(),
                                    positive_weights=pos_weights.tolist(), negative_weights=neg_weights.tolist(),
                                    frames_per_clip=float(positive[0] + negative[0]) / (len(sed_train) + online_count))
            config['sed_frame_weight_statistics'] = frame_statistics
            (args.output_dir / 'config.json').write_text(json.dumps(config, indent=2))
        sed_weighted_bce = FrequencyWeightedBCE(frame_statistics['positive_weights'],
                                               frame_statistics['negative_weights'])
        print('SED training frame counts (positive / negative):', flush=True)
        for label, pos, neg in zip(LABELS, frame_statistics['positive_counts'],
                                   frame_statistics['negative_counts']):
            print(f'  {label}: {pos} / {neg}', flush=True)

    if args.resume:
        statistics = np.load(args.output_dir / 'normalization.npz', allow_pickle=False)
        mean, std = statistics['mean'], statistics['std']
        model, state = load_checkpoint(args.output_dir)
        optimizer = model.optimizer
        start_epoch, best = state['completed_epochs'], state['best_validation_bce']
        bad_epochs, history = state['bad_epochs'], state['history']
        if '--epochs' not in supplied:
            args.epochs = state.get('target_epochs', args.epochs)
        if '--patience' not in supplied:
            args.patience = state.get('patience', args.patience)
        print(f'Resuming after epoch {start_epoch}; optimizer updates={int(optimizer.iterations.numpy())}', flush=True)
        with (args.output_dir / 'resume_events.jsonl').open('a') as output:
            output.write(json.dumps(dict(completed_epochs=start_epoch, target_epochs=args.epochs,
                                         patience=args.patience))+'\n')
    else:
        pretrained = None
        if args.pretrained_encoder:
            from clip_classifier.pretraining import load_pretrained_encoder
            try:
                pretrained, mean, std, source_checkpoint = load_pretrained_encoder(
                    args.pretrained_encoder, args, validation)
            except (ValueError, OSError) as error:
                parser.error(str(error))
            config['pretrained_encoder_checkpoint'] = source_checkpoint
            config['normalization'] = 'pretrained encoder training audio statistics'
            (args.output_dir / 'config.json').write_text(json.dumps(config, indent=2))
            print(f'Initializing encoder from {source_checkpoint}; using its saved normalization.', flush=True)
        elif normalization_train:
            mean, std = training_statistics(normalization_train, cache)
        else:
            print('Estimating normalization from 64 fixed online training soundscapes.', flush=True)
            generated = np.concatenate([online.sample(-1, index)[0] for index in range(64)])
            mean = generated.mean(axis=0)
            std = np.maximum(generated.std(axis=0), 1e-5)
            config['normalization'] = '64 fixed online synthetic training soundscapes'
            (args.output_dir / 'config.json').write_text(json.dumps(config, indent=2))
        np.savez(args.output_dir / 'normalization.npz', mean=mean, std=std)
        model, _ = build_models(pooling=args.pooling, selection_threshold=args.selection_threshold,
                                selection_hidden_units=args.selection_hidden_units,
                                selection_continuity_weight=args.selection_continuity_weight,
                                dimension=args.dimension, heads=args.heads, layers=args.layers,
                                feedforward=args.feedforward, dropout=args.dropout,
                                queries_per_class=args.queries_per_class, encoder=args.encoder,
                                query_aggregation=args.query_aggregation, context_source=args.context_source, input_std=std.tolist(),
                                query_dictionary_size=args.query_dictionary_size,
                                orthogonality_weight=args.orthogonality_weight,
                                cross_class_orthogonality_weight=args.cross_class_orthogonality_weight,
                                normalize_queries=args.normalize_queries,
                                attention_smoothness_weight=args.attention_smoothness_weight,
                                speech_head=args.speech_head, speech_hidden_units=args.speech_hidden_units,
                                sed_head=sed_enabled, masked_feature_head=args.include_unlabeled,
                                masked_hidden_units=args.masked_hidden_units,
                                sed_decoder=args.sed_head, sed_hidden_units=args.sed_hidden_units,
                                sed_decoder_dimension=args.sed_decoder_dimension,
                                sed_decoder_layers=args.sed_decoder_layers,
                                sed_decoder_heads=args.sed_decoder_heads,
                                sed_decoder_feedforward=args.sed_decoder_feedforward,
                                sed_decoder_dropout=args.sed_decoder_dropout,
                                transformer_devices=transformer_devices,
                                attention_distance_bias=args.attention_distance_bias)
        if pretrained is not None:
            from clip_classifier.pretraining import encoder_view
            encoder_view(model).set_weights(pretrained.get_weights())
        optimizer = tf.keras.optimizers.Adam(learning_rate=args.learning_rate, clipnorm=1.0)
        objective_loss = (SoftmaxKLDivergence() if args.clip_loss == 'softmax-kl' else
                          FrequencyWeightedBCE(weight_statistics['positive_weights'], weight_statistics['negative_weights'])
                          if args.class_weighting == 'balanced' else batch_mean_bce)
        model.compile(optimizer=optimizer, loss=objective_loss)
        optimizer.build(model.trainable_variables)
        start_epoch, best, bad_epochs, history = 0, float('inf'), 0, []
        state = {}
    task_streams = {}
    if args.task_sampling == 'balanced':
        saved_streams = state.get('task_sampling_state', {})
        for name, records, offset in [('sed', sed_train, 2000000000),
                                      ('masked', unlabeled_train, 3000000000)]:
            if not records:
                continue
            if args.resume and start_epoch > 0 and name not in saved_streams:
                parser.error(f'Missing saved {name} task sampler state')
            try:
                task_streams[name] = PersistentTaskSampler(records, args.batch_size,
                    args.seed + offset, saved_streams.get(name))
            except ValueError as error:
                parser.error(str(error))

    def checkpoint_epoch(completed):
        save_checkpoint(model, args.output_dir, dict(completed_epochs=completed, best_validation_bce=best,
            bad_epochs=bad_epochs, history=history, target_epochs=args.epochs, patience=args.patience,
            task_sampling_state={name: stream.state_dict() for name, stream in task_streams.items()}))

    if not args.resume:
        checkpoint_epoch(0)
    print(f'Validation starts at epoch {args.validation_start_epoch}', flush=True)
    print(f'Task sampling: {args.task_sampling}', flush=True)
    objective_loss = model.loss
    if isinstance(objective_loss, FrequencyWeightedBCE) != (args.class_weighting == 'balanced'):
        parser.error('Saved model BCE weighting does not match the run configuration')
    if isinstance(objective_loss, SoftmaxKLDivergence) != (args.clip_loss == 'softmax-kl'):
        parser.error('Saved model clip loss does not match the run configuration')
    head = model.get_layer('class_attention')
    if head.query_aggregation == 'dictionary':
        print(f'Dictionary selection: {head.dictionary_selection}', flush=True)
        if head.dictionary_selection == 'static':
            print('Legacy checkpoint retains recording-independent selection. Start a new run for dynamic selection.', flush=True)
    if head.context_source == 'input':
        print(f'Input context pooling: {head.input_context_pooling}', flush=True)
        if head.input_context_pooling == 'log_average':
            print('Legacy checkpoint: retaining log-space averaging. Start a new run for linear-power pooling.', flush=True)
    training_view = build_inspection_model(model)
    if weak_agreement_weight:
        agreement_view = tf.keras.Model(
            model.input, [*training_view.outputs, model.get_layer('sed_logits').output])
    else:
        agreement_view = training_view

    @tf.function(reduce_retracing=True)
    def train_step(inputs, targets, weak=None):
        with tf.GradientTape() as tape:
            outputs = agreement_view(inputs, training=True)
            logits, weights = outputs[:2]
            agreement = (weak_sed_ranking_agreement(targets, logits, outputs[2],
                                                     inputs['valid_frames'], weak, clip_loss=args.clip_loss)
                         if weak_agreement_weight else tf.constant(0., tf.float32))
            raw_terms = clip_loss_terms(targets, logits, args.clip_loss)
            weighted_terms = objective_loss.elementwise(targets, logits) if isinstance(objective_loss, FrequencyWeightedBCE) else raw_terms
            bce = tf.reduce_mean(tf.reduce_sum(raw_terms, axis=-1))
            weighted_bce = tf.reduce_mean(tf.reduce_sum(weighted_terms, axis=-1))
            orthogonality, smoothness = head.weighted_penalties(weights, inputs['valid_frames'])
            cross_class = head.weighted_cross_class_penalty()
            loss = weighted_bce + orthogonality + smoothness + cross_class + weak_agreement_weight * agreement
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients((g, v) for g, v in zip(gradients, model.trainable_variables) if g is not None)
        class_bce = tf.reduce_mean(raw_terms, axis=0)
        return bce, class_bce, orthogonality, smoothness, weighted_bce, tf.reduce_mean(weighted_terms, axis=0), cross_class, agreement

    if sed_enabled:
        sed_layer = model.get_layer('sed_logits')
        sed_view = tf.keras.Model(model.input, sed_layer.output)
        if args.sed_head in ('autoregressive', 'transformer'):
            sed_features_view = tf.keras.Model(model.input, sed_layer.input[0])

        if sed_pair_losses:
            attention_block = model.get_layer(f'transformer_{args.layers - 1}')
            prediction_tensor = (sed_layer.input[0] if args.sed_head in ('autoregressive', 'transformer')
                                 else sed_layer.output)
            pair_loss_view = tf.keras.Model(model.input, [prediction_tensor, attention_block.input[0]])

    def sed_loss_scope():
        return tf.device(transformer_devices[-1]) if transformer_devices else nullcontext()

    def sed_terms(inputs, targets, training=False):
        if args.sed_head in ('autoregressive', 'transformer') and training:
            features = sed_features_view(inputs, training=True)
            logits = sed_layer.decode(features, inputs['valid_frames'], targets=targets, training=True)
        else:
            logits = sed_view(inputs, training=False)
        with sed_loss_scope():
            bce, per_class = frame_bce(targets, logits, inputs['valid_frames'])
        return bce, per_class, logits

    @tf.function(reduce_retracing=True)
    def sed_validation_step(inputs, targets):
        return sed_terms(inputs, targets, training=False)

    @tf.function(reduce_retracing=True)
    def sed_step(inputs, targets):
        with sed_loss_scope(), tf.GradientTape() as tape:
            agreement = tf.constant(0., tf.float32)
            negative_agreement = tf.constant(0., tf.float32)
            mixed_pair = tf.constant(0., tf.float32)
            if sed_pair_losses:
                autoregressive = args.sed_head in ('autoregressive', 'transformer')
                prediction, attention_input = pair_loss_view(inputs, training=autoregressive)
                valid = inputs['valid_frames']
                logits = (sed_layer.decode(prediction, valid, targets=targets, training=True)
                          if autoregressive else prediction)
                bce, per_class = frame_bce(targets, logits, valid)
                pair_logits = attention_block.frame_pair_logits(tf.stop_gradient(attention_input))
                if args.sed_agreement_weight:
                    agreement = frame_attention_agreement(targets, logits, valid, pair_logits)
                if args.sed_negative_agreement_weight:
                    negative_agreement = frame_attention_agreement(
                        targets, logits, valid, pair_logits, negative=True)
                if args.sed_mixed_pair_weight:
                    mixed_pair = frame_attention_mixed_pair(targets, logits, valid, pair_logits,
                                                           args.sed_mixed_pair_margin)
            else:
                bce, per_class, logits = sed_terms(inputs, targets, training=True)
            training_bce = bce
            if sed_weighted_bce is not None:
                terms = sed_weighted_bce.elementwise(targets, logits)
                terms = tf.where(inputs['valid_frames'][..., None], terms, 0.)
                normalizer = (tf.cast(tf.shape(terms)[0], terms.dtype)
                              * tf.cast(frame_statistics['frames_per_clip'], terms.dtype))
                training_bce = tf.reduce_sum(terms) / normalizer
            loss = (args.sed_loss_weight * training_bce
                    + args.sed_agreement_weight * tf.cast(agreement, bce.dtype)
                    + args.sed_negative_agreement_weight * tf.cast(negative_agreement, bce.dtype)
                    + args.sed_mixed_pair_weight * tf.cast(mixed_pair, bce.dtype))
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients((g, v) for g, v in zip(gradients, model.trainable_variables) if g is not None)
        return bce, per_class, training_bce, agreement, negative_agreement, mixed_pair

    if args.include_unlabeled:
        masked_view = tf.keras.Model(model.input, model.get_layer('masked_feature_prediction').output)

    @tf.function(reduce_retracing=True)
    def masked_step(inputs, original, masked):
        with tf.GradientTape() as tape:
            predicted = masked_view(inputs, training=True)
            mse = masked_feature_mse(original, predicted, masked, inputs['valid_frames'])
            loss = args.masked_feature_weight * mse
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients((g, v) for g, v in zip(gradients, model.trainable_variables) if g is not None)
        return mse

    if args.patience is not None and bad_epochs >= args.patience:
        print('Saved patience counter has reached the limit; increase --patience to continue.', flush=True)
        return
    for epoch in range(start_epoch, args.epochs):
        training_started = time.perf_counter()
        print(f'\nEpoch {epoch + 1}/{args.epochs} — training', flush=True)
        last_progress = training_started
        training_loss = training_weak_agreement = 0.0
        training_weighted_loss = 0.0
        training_cross_class = 0.0
        training_penalty = 0.0
        training_smoothness = 0.0
        training_class_loss = np.zeros(len(LABELS), dtype=np.float64)
        training_weighted_class_loss = np.zeros(len(LABELS), dtype=np.float64)
        training_samples = 0
        training_positive_draws = np.zeros(len(LABELS), dtype=int)
        sed_training_loss = sed_training_agreement = sed_training_mixed_pair = 0.
        sed_training_negative_agreement = sed_training_weighted_bce = 0.
        sed_training_class = np.zeros(len(LABELS))
        task_updates = dict(clip=0, sed=0, masked=0)
        sed_training_samples = masked_training_samples = 0
        masked_training_loss = 0.
        clip_iterator = (() if args.sed_only else
                         batches(train, cache, mean, std, args.batch_size, args.seed + epoch, sampler,
                                 include_weak_mask=bool(weak_agreement_weight)))
        sed_iterator = masked_iterator = None
        if args.task_sampling == 'balanced':
            if sed_enabled:
                sed_iterator = persistent_batches(sed_train, task_streams['sed'], lambda selected:
                    next(sed_batches(selected, cache, mean, std, args.batch_size)))
            if args.include_unlabeled:
                masked_iterator = persistent_batches(unlabeled_train, task_streams['masked'], lambda selected:
                    next(masked_batches(selected, cache, mean, std, args.batch_size,
                        args.seed + epoch, args.mask_fraction, args.mask_span_frames, shuffle=False)))
        else:
            if online:
                sed_iterator = online.batches(sed_train, cache, mean, std, args.batch_size,
                                              online_count, epoch, workers=args.online_synthetic_workers)
            elif sed_enabled:
                sed_iterator = sed_batches(sed_train, cache, mean, std, args.batch_size,
                                           args.seed + epoch, sampler=sampler if args.sed_only else None)
            if args.include_unlabeled:
                masked_iterator = masked_batches(unlabeled_train, cache, mean, std, args.batch_size,
                    args.seed + epoch, args.mask_fraction, args.mask_span_frames)
        for clip_batch, sed_batch, masked_batch in task_rounds(
                clip_iterator, sed_iterator, masked_iterator, args.task_sampling):
            if clip_batch is not None:
                task_updates['clip'] += 1
                targets = clip_batch[1]
                (loss, class_loss, penalty, smoothness, weighted_loss, weighted_class_loss,
                 cross_class, weak_agreement) = train_step(*clip_batch)
                training_weak_agreement += float(weak_agreement) * len(targets)
                training_loss += float(loss) * len(targets)
                training_weighted_loss += float(weighted_loss) * len(targets)
                training_cross_class += float(cross_class) * len(targets)
                training_penalty += float(penalty) * len(targets)
                training_smoothness += float(smoothness) * len(targets)
                training_class_loss += class_loss.numpy() * len(targets)
                training_weighted_class_loss += weighted_class_loss.numpy() * len(targets)
                training_samples += len(targets)
                training_positive_draws += targets.sum(axis=0).astype(int)
            if sed_batch is not None:
                task_updates['sed'] += 1
                inputs, frame_truth = sed_batch
                (sed_loss, sed_class, training_bce, agreement, negative_agreement,
                 mixed_pair) = sed_step(inputs, frame_truth)
                sed_training_weighted_bce += float(training_bce) * len(frame_truth)
                sed_training_negative_agreement += float(negative_agreement) * len(frame_truth)
                sed_training_mixed_pair += float(mixed_pair) * len(frame_truth)
                sed_training_agreement += float(agreement) * len(frame_truth)
                sed_training_samples += len(frame_truth)
                sed_training_loss += float(sed_loss) * len(frame_truth)
                sed_training_class += sed_class.numpy() * len(frame_truth)
            if masked_batch is not None:
                task_updates['masked'] += 1
                inputs, original, masked = masked_batch
                mse = masked_step(inputs, original, masked)
                masked_training_samples += len(original)
                masked_training_loss += float(mse) * len(original)
            now = time.perf_counter()
            if now - last_progress >= 30:
                print(f'  Training elapsed {now - training_started:.0f}s'
                      f' | clip batches {task_updates["clip"]}'
                      f' | SED batches {task_updates["sed"]}'
                      f' | masked batches {task_updates["masked"]}', flush=True)
                last_progress = now
        training_seconds = time.perf_counter() - training_started
        training_metrics = dict(epoch=epoch + 1, train_objective=0.,
                                task_updates=task_updates,
                                task_samples_drawn=dict(clip=training_samples, sed=sed_training_samples,
                                                        masked=masked_training_samples))
        if not args.sed_only:
            training_metrics.update(
                training_samples_drawn=training_samples,
                train_weighted_orthogonality=training_penalty / training_samples,
                train_weighted_attention_smoothness=training_smoothness / training_samples,
                train_weighted_cross_class_orthogonality=training_cross_class / training_samples)
            training_metrics['train_'+clip_loss_name] = training_loss / training_samples
            training_metrics['train_weighted_'+clip_loss_name] = training_weighted_loss / training_samples
            training_metrics['train_objective'] = sum(training_metrics[key] for key in (
                'train_weighted_'+clip_loss_name, 'train_weighted_orthogonality',
                'train_weighted_attention_smoothness', 'train_weighted_cross_class_orthogonality'))
            if weak_agreement_weight:
                agreement = training_weak_agreement / training_samples
                contribution = weak_agreement_weight * agreement
                training_metrics.update(train_weak_sed_agreement=agreement,
                                        train_weighted_weak_sed_agreement=contribution)
                training_metrics['train_objective'] += contribution
                print(f'  Weak-to-SED agreement: loss={agreement:.6f}, weighted={contribution:.6f}', flush=True)
        if sed_enabled:
            training_metrics['train_sed_bce'] = sed_training_loss / sed_training_samples
            training_metrics['train_sed_weighted_bce'] = sed_training_weighted_bce / sed_training_samples
            contributions = [('Frame BCE', args.sed_loss_weight * training_metrics['train_sed_weighted_bce'])]
            for name, total, weight, label in [
                ('sed_agreement', sed_training_agreement, args.sed_agreement_weight, 'Positive agreement'),
                ('sed_negative_agreement', sed_training_negative_agreement,
                 args.sed_negative_agreement_weight, 'Negative agreement'),
                ('sed_mixed_pair', sed_training_mixed_pair, args.sed_mixed_pair_weight, 'Mixed pairs'),
            ]:
                if weight:
                    training_metrics['train_' + name] = total / sed_training_samples
                contributions.append((label, weight * total / sed_training_samples))
            subtotal = sum(value for _, value in contributions)
            training_metrics['train_objective'] += subtotal
            print('  Weighted SED training losses', flush=True)
            for label, value in contributions:
                print(f'    {label:18} {value:.6f}', flush=True)
            print(f'    SED subtotal       {subtotal:.6f}', flush=True)
        if args.include_unlabeled:
            training_metrics['train_masked_feature_mse'] = masked_training_loss / masked_training_samples
            training_metrics['train_objective'] += args.masked_feature_weight * training_metrics['train_masked_feature_mse']
        if not np.isfinite(training_metrics['train_objective']):
            raise RuntimeError('Nonfinite training loss; run stopped')
        print(f'  Task updates: {task_updates}; clips drawn: {training_metrics["task_samples_drawn"]}', flush=True)
        if epoch + 1 < args.validation_start_epoch:
            training_metrics.update(validation_performed=False, is_new_best=False,
                                    training_seconds=training_seconds, validation_seconds=0.)
            history.append(training_metrics)
            with (args.output_dir / 'history.jsonl').open('a') as output:
                output.write(json.dumps(training_metrics) + '\n')
            checkpoint_epoch(epoch + 1)
            print(f'Epoch {epoch + 1}/{args.epochs}: training objective='
                  f'{training_metrics["train_objective"]:.6f}, training={training_seconds:.1f}s; '
                  f'validation starts at epoch {args.validation_start_epoch}', flush=True)
            continue
        print(f'  Epoch {epoch + 1}/{args.epochs} — validation started', flush=True)
        validation_started = time.perf_counter()
        training_seconds = validation_started - training_started
        validation_loss, truth, predictions = 0.0, [], []
        validation_class_loss = np.zeros(len(LABELS), dtype=np.float64)
        validation_weighted_class_loss = np.zeros(len(LABELS), dtype=np.float64)
        validation_weighted_loss = 0.0
        validation_orthogonality = validation_smoothness = 0.0
        for inputs, targets in (() if args.sed_only else batches(validation, cache, mean, std, args.validation_batch_size)):
            logits, weights = training_view(inputs, training=False)
            orthogonality, smoothness = head.weighted_penalties(weights, inputs['valid_frames'])
            validation_orthogonality += float(orthogonality) * len(targets)
            validation_smoothness += float(smoothness) * len(targets)
            raw_terms = clip_loss_terms(targets, logits, args.clip_loss)
            weighted_terms = objective_loss.elementwise(targets, logits) if isinstance(objective_loss, FrequencyWeightedBCE) else raw_terms
            validation_loss += float(tf.reduce_sum(raw_terms))
            validation_weighted_loss += float(tf.reduce_sum(weighted_terms))
            validation_class_loss += tf.reduce_sum(raw_terms, axis=0).numpy()
            validation_weighted_class_loss += tf.reduce_sum(weighted_terms, axis=0).numpy()
            truth.append(targets)
            predictions.append(clip_probabilities(logits, args.clip_loss).numpy())
        sed_validation_loss = 0.
        sed_validation_class = np.zeros(len(LABELS))
        sed_tp = np.zeros(len(LABELS), dtype=np.int64)
        sed_fp, sed_fn = sed_tp.copy(), sed_tp.copy()
        if sed_enabled:
            validation_batches = math.ceil(len(sed_validation) / args.validation_batch_size)
            print(f'  SED validation: 0/{validation_batches} batches', flush=True)
            last_validation_progress = time.perf_counter()
            for validation_batch, (inputs, frame_truth) in enumerate(
                    sed_batches(sed_validation, cache, mean, std, args.validation_batch_size), 1):
                sed_loss, sed_class, frame_logits = sed_validation_step(inputs, frame_truth)
                sed_validation_loss += float(sed_loss) * len(frame_truth)
                sed_validation_class += sed_class.numpy() * len(frame_truth)
                mask = inputs['valid_frames'][..., None]
                predicted = tf.sigmoid(frame_logits).numpy() >= args.threshold
                actual = frame_truth.astype(bool)
                sed_tp += (predicted & actual & mask).sum(axis=(0, 1))
                sed_fp += (predicted & ~actual & mask).sum(axis=(0, 1))
                sed_fn += (~predicted & actual & mask).sum(axis=(0, 1))
                now = time.perf_counter()
                if now - last_validation_progress >= 30 or validation_batch == validation_batches:
                    print(f'  SED validation: {validation_batch}/{validation_batches} batches'
                          f' | elapsed {now - validation_started:.0f}s', flush=True)
                    last_validation_progress = now
        if not args.sed_only:
            targets, probabilities = np.concatenate(truth), np.concatenate(predictions)
            metrics = clip_metrics(targets, probabilities, threshold=args.threshold)
            metrics.update(epoch=epoch + 1, training_samples_drawn=training_samples)
            metrics['train_'+clip_loss_name] = training_loss / training_samples
            metrics['validation_'+clip_loss_name] = validation_loss / len(validation)
        if args.sed_only:
            metrics = dict(epoch=epoch + 1, train_objective=0., validation_objective=0.)
        metrics.update(training_metrics, validation_performed=True, validation_objective=0.)
        if not args.sed_only:
            metrics['validation_weighted_'+clip_loss_name] = validation_weighted_loss / len(validation)
            metrics['validation_weighted_orthogonality'] = validation_orthogonality / len(validation)
            metrics['validation_weighted_attention_smoothness'] = validation_smoothness / len(validation)
            metrics['validation_weighted_cross_class_orthogonality'] = float(head.weighted_cross_class_penalty())
            metrics['validation_objective'] = (metrics['validation_weighted_'+clip_loss_name] + metrics['validation_weighted_orthogonality']
                                               + metrics['validation_weighted_attention_smoothness']
                                               + metrics['validation_weighted_cross_class_orthogonality'])
        if sed_enabled:
            metrics['validation_sed_bce'] = sed_validation_loss / len(sed_validation)
            metrics['validation_objective'] += args.sed_loss_weight * metrics['validation_sed_bce']
            metrics['sed_classes'] = {label: dict(
                train_bce=float(sed_training_class[i] / sed_training_samples),
                validation_bce=float(sed_validation_class[i] / len(sed_validation)),
                tp=int(sed_tp[i]), fp=int(sed_fp[i]), fn=int(sed_fn[i]),
                precision=float(sed_tp[i] / max(1, sed_tp[i] + sed_fp[i])),
                recall=float(sed_tp[i] / max(1, sed_tp[i] + sed_fn[i])),
                f1=float(2 * sed_tp[i] / max(1, 2 * sed_tp[i] + sed_fp[i] + sed_fn[i])))
                for i, label in enumerate(LABELS)}
            metrics['sed_frame_macro_f1'] = float(np.mean([v['f1'] for v in metrics['sed_classes'].values()]))
            print(f'  SED BCE: train={metrics["train_sed_bce"]:.4f}, '
                  f'validation={metrics["validation_sed_bce"]:.4f}; '
                  f'frame macro F1={metrics["sed_frame_macro_f1"]:.4f}', flush=True)
            print(f'    {"SED class":27} {"Train BCE":>9} {"Val BCE":>9} {"P":>6} {"R":>6} {"F1":>6}', flush=True)
            for label, values in metrics['sed_classes'].items():
                print(f'    {label:27} {values["train_bce"]:9.4f} '
                      f'{values["validation_bce"]:9.4f} '
                      f'{values["precision"]:6.3f} {values["recall"]:6.3f} '
                      f'{values["f1"]:6.3f}', flush=True)
        if args.include_unlabeled:
            masked_validation_loss = 0.
            for inputs, original, masked in masked_batches(masked_validation, cache, mean, std, args.validation_batch_size,
                    args.seed + 1000000000, args.mask_fraction, args.mask_span_frames):
                predicted = masked_view(inputs, training=False)
                mse = masked_feature_mse(original, predicted, masked, inputs['valid_frames'])
                masked_validation_loss += float(mse) * len(original)
            metrics['validation_masked_feature_mse'] = masked_validation_loss / len(masked_validation)
            metrics['validation_objective'] += args.masked_feature_weight * metrics['validation_masked_feature_mse']
            print(f'  Masked feature MSE: train={metrics["train_masked_feature_mse"]:.6f}, '
                  f'validation={metrics["validation_masked_feature_mse"]:.6f}\n'
                  f'    Weighted training contribution={args.masked_feature_weight * metrics["train_masked_feature_mse"]:.6f}', flush=True)
        if not args.sed_only:
            for i, label in enumerate(LABELS):
                metrics['classes'][label].update({
                    'train_'+clip_loss_name: float(training_class_loss[i] / training_samples),
                    'train_weighted_'+clip_loss_name: float(training_weighted_class_loss[i] / training_samples),
                    'validation_weighted_'+clip_loss_name: float(validation_weighted_class_loss[i] / len(validation)),
                    'training_positive_draws': int(training_positive_draws[i]),
                    'validation_'+clip_loss_name: float(validation_class_loss[i] / len(validation))})
        validation_seconds = time.perf_counter() - validation_started
        metrics.update(training_seconds=training_seconds, validation_seconds=validation_seconds)
        print(f'Epoch {epoch + 1}/{args.epochs} timing: '
              f'training={training_seconds:.1f}s, validation={validation_seconds:.1f}s', flush=True)
        if not np.isfinite(metrics['validation_objective']) or not np.isfinite(metrics['train_objective']):
            raise RuntimeError('Nonfinite loss; run stopped')
        # Keep the checkpoint state format compatible with older runs.
        if args.sed_only:
            metrics['validation_bce'] = metrics['validation_sed_bce']
            metrics['macro_f1'] = metrics['sed_frame_macro_f1']
        new_best = metrics[selection_loss] < best
        best_record = (metrics if new_best else
                       min((row for row in history if selection_loss in row),
                           key=lambda row: row[selection_loss]))
        metrics.update(best_epoch=best_record['epoch'],
                       best_validation_bce=best_record[selection_loss],
                       best_macro_f1=best_record[selection_f1], is_new_best=new_best)
        if args.clip_loss == 'softmax-kl' and not select_sed:
            metrics['best_validation_kl'] = best_record[selection_loss]
        with (args.output_dir / 'history.jsonl').open('a') as output:
            output.write(json.dumps(metrics) + '\n')
        if not args.sed_only:
            print(f'Epoch {epoch+1}/{args.epochs}: train {clip_loss_label}={metrics["train_"+clip_loss_name]:.4f}, '
                  f'validation {clip_loss_label}={metrics["validation_"+clip_loss_name]:.4f}, '
                  f'macro F1={metrics["macro_f1"]:.4f} (threshold={args.threshold:g})', flush=True)
            if args.class_weighting == 'balanced':
                print(f'  Frequency-weighted BCE: train={metrics["train_weighted_bce"]:.4f}, '
                      f'validation={metrics["validation_weighted_bce"]:.4f} '
                      '(checkpoint selection still uses unweighted validation BCE)', flush=True)
            print(f'  Weighted orthogonality: train={metrics["train_weighted_orthogonality"]:.6e}, '
                  f'validation={metrics["validation_weighted_orthogonality"]:.6e}', flush=True)
            print(f'  Weighted cross-class orthogonality: train={metrics["train_weighted_cross_class_orthogonality"]:.6e}, '
                  f'validation={metrics["validation_weighted_cross_class_orthogonality"]:.6e}', flush=True)
            print(f'  Weighted attention smoothness: train={metrics["train_weighted_attention_smoothness"]:.6e}, '
                  f'validation={metrics["validation_weighted_attention_smoothness"]:.6e}; '
                  f'total train objective={metrics["train_objective"]:.4f}', flush=True)
            print(f'  Training positive draws: {dict(zip(LABELS, training_positive_draws.tolist()))}', flush=True)
            print('  Per-class metrics (P/R/F1 and counts refer to validation):', flush=True)
            weighted_header = f' {"WTrain":>9} {"WVal":>9}' if args.class_weighting == 'balanced' else ''
            print(f'  {"Class":27} {"Train "+clip_loss_label:>9} {"Val "+clip_loss_label:>9}' + weighted_header + f' {"P":>7} {"R":>7} '
                  f'{"F1":>7} {"Actual+":>8} {"Pred+":>7} {"TP":>5} {"FP":>5} {"FN":>5}', flush=True)
            for label, values in metrics['classes'].items():
                weighted_values = (f' {values["train_weighted_bce"]:9.4f} {values["validation_weighted_bce"]:9.4f}'
                                   if args.class_weighting == 'balanced' else '')
                print(f'  {label:27} {values["train_"+clip_loss_name]:9.4f} {values["validation_"+clip_loss_name]:9.4f}' + weighted_values + ' '
                      f'{values["precision"]:7.3f} {values["recall"]:7.3f} {values["f1"]:7.3f} '
                      f'{values["positive_clips"]:8d} {values["predicted_positive_clips"]:7d} '
                      f'{values["tp"]:5d} {values["fp"]:5d} {values["fn"]:5d}', flush=True)
        if new_best:
            bad_epochs = 0
            best = metrics[selection_loss]
            model.save(args.output_dir / 'best.keras')
            (args.output_dir / 'best_metrics.json').write_text(json.dumps(metrics, indent=2))
            if not args.sed_only:
                np.savez(args.output_dir / 'validation_predictions.npz', targets=targets,
                         probabilities=probabilities, filenames=np.asarray([r['filename'] for r in validation]))
        else:
            bad_epochs += 1
        history.append(metrics)
        checkpoint_epoch(epoch + 1)
        selection_label = 'frame BCE' if select_sed else 'clip '+clip_loss_label
        print(f'  Best so far: epoch {metrics["best_epoch"]} | '
              f'validation {selection_label}={metrics["best_validation_bce"]:.4f} | '
              f'macro F1={metrics["best_macro_f1"]:.4f}'
              + (' [NEW BEST]' if new_best else '')
              + f' (selected by lowest validation {selection_label})', flush=True)
        if args.patience is not None and bad_epochs >= args.patience:
            print(f'Early stopping: validation {selection_label} has not improved for {bad_epochs} epochs.', flush=True)
            break
    if (args.output_dir / 'best.keras').is_file():
        print(f'Best model: {args.output_dir / "best.keras"}', flush=True)
    else:
        print(f'Latest checkpoint: {args.output_dir / "last.keras"}; validation has not started yet.', flush=True)


if __name__ == '__main__':
    main()
