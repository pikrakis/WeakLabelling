"""Episode metrics usable without loading TensorFlow or the oracle."""
import numpy as np


def aggregate(results, labels):
    truth = np.asarray([r['targets'] for r in results], dtype=bool)
    metrics = dict(episodes=len(results), mean_reward=float(np.mean([r['reward'] for r in results])),
                   initial_mean_reward=float(np.mean([r['initial_reward'] for r in results])),
                   mean_removals=float(np.mean([r['removals'] for r in results])))
    metrics.update(positive_reward_fraction=float(np.mean([r['reward'] > 0 for r in results])),
                   zero_reward_fraction=float(np.mean([r['reward'] == 0 for r in results])),
                   negative_reward_fraction=float(np.mean([r['reward'] < 0 for r in results])),
                   immediate_stop_fraction=float(np.mean([r['removals'] == 0 for r in results])),
                   forced_stop_fraction=float(np.mean([r['trace'][-1]['reason'] != 'policy' for r in results])))
    for prefix, field in (('initial', 'initial_predictions'), ('final', 'predictions')):
        predicted = np.asarray([r[field] for r in results], dtype=bool)
        tp, fp, fn = [(x.sum(axis=0)).astype(int) for x in
                      (truth & predicted, ~truth & predicted, truth & ~predicted)]
        per_class = {c: dict(tp=int(tp[i]), fp=int(fp[i]), fn=int(fn[i]),
                            precision=float(tp[i]/max(1, tp[i]+fp[i])), recall=float(tp[i]/max(1, tp[i]+fn[i])),
                            f1=float(2*tp[i]/max(1, 2*tp[i]+fp[i]+fn[i]))) for i, c in enumerate(labels)}
        metrics[prefix+'_classes'] = per_class
        metrics[prefix+'_micro_f1'] = float(2*tp.sum()/max(1, (2*tp+fp+fn).sum()))
        metrics[prefix+'_macro_f1'] = float(np.mean([v['f1'] for v in per_class.values()]))
        metrics[prefix+'_tp'], metrics[prefix+'_fp'], metrics[prefix+'_fn'] = int(tp.sum()), int(fp.sum()), int(fn.sum())
    return metrics

