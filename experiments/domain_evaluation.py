"""Tasks 7/8: reproducible real/sim evaluation with training-only fitting."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             roc_auc_score, f1_score, silhouette_score, adjusted_rand_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import load_dataset
from src.sequence import build_sequences, CHANNELS
from src.features_phase import extract_phase_features
from src.score_v2 import DIRECTIONS, GROUPS, score_inputs_v2
from src.classify import EqualWeightClassifier
from src.lstm_numpy import NumpyLSTMClassifier

ROOT = Path(__file__).resolve().parents[1]
SAFE_DIRECTIONS = {k: v for k, v in DIRECTIONS.items() if k != 'thumb_open_02s'}
SAFE_GROUPS = {k: v for k, v in GROUPS.items() if k != 'release'}


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def metrics(y, scores, cutoff=.5):
    y, scores = np.asarray(y), np.asarray(scores)
    pred = scores >= cutoff
    cm = confusion_matrix(y, pred, labels=[0, 1])
    return dict(n=int(len(y)), accuracy=float(accuracy_score(y, pred)),
                balanced_accuracy=float(balanced_accuracy_score(y, pred)),
                auc=float(roc_auc_score(y, scores)) if len(np.unique(y)) == 2 else None,
                success_f1=float(f1_score(y, pred, zero_division=0)),
                failure_recall=float(cm[0, 0]/cm[0].sum()) if cm[0].sum() else None,
                confusion=cm.tolist())


def score_model(safe=False):
    return EqualWeightClassifier(directions=dict(SAFE_DIRECTIONS if safe else DIRECTIONS),
                                 groups=dict(SAFE_GROUPS if safe else GROUPS))


def make_splits(domains, y, seed):
    real, sim = np.flatnonzero(domains == 'real'), np.flatnonzero(domains == 'sim')
    strata = np.array([f'{d}_{v}' for d, v in zip(domains, y)])
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    return {'real_to_sim': [(real, sim)], 'sim_to_real': [(sim, real)],
            'mixed_cv': list(cv.split(np.zeros(len(y)), strata))}


def task7(X, phase, frames, meta, output, seeds, backend, epochs):
    y, domains = meta.label.to_numpy(), meta.environment.to_numpy()
    records, folds_log, summary, curves = [], [], [], []
    for seed in seeds:
        for scenario, folds in make_splits(domains, y, seed).items():
            for model_name in ('logistic_phase', 'v2_score', 'score_no_thumb', 'lstm'):
                print(f'Task 7: seed={seed} {scenario} {model_name}', flush=True)
                all_scores = np.full(len(y), np.nan)
                start = time.perf_counter()
                for fold, (train, test) in enumerate(folds):
                    if set(train) & set(test):
                        raise AssertionError('Train/test overlap')
                    if model_name == 'logistic_phase':
                        model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=2000))
                        model.fit(phase.iloc[train], y[train])
                        scores = model.predict_proba(phase.iloc[test])[:, 1]
                    elif model_name in ('v2_score', 'score_no_thumb'):
                        model = score_model(model_name == 'score_no_thumb').fit(frames.iloc[train])
                        scores = model.score(frames.iloc[test]).to_numpy()/100
                    else:
                        kw = dict(hidden=8, epochs=epochs, l2=.01, dropout=.3,
                                  n_augment=2, val_fraction=.2, seed=seed)
                        if backend == 'torch':
                            import torch
                            from src.lstm import LSTMClassifier
                            torch.set_num_threads(1)
                            model = LSTMClassifier(pooling='mean', **kw)
                        else:
                            model = NumpyLSTMClassifier(**kw)
                        model.fit(X[train], y[train])
                        scores = model.predict_proba(X[test])[:, 1]
                        inner = {'train': train[model.train_indices_].tolist(),
                                 'validation': train[model.val_indices_].tolist()} if backend == 'numpy' else None
                        curves.append(dict(seed=seed, scenario=scenario, fold=fold,
                                           best_epoch=int(model.best_epoch_), inner_split=inner,
                                           train_loss=model.loss_curve_, val_loss=model.val_curve_))
                    all_scores[test] = scores
                    folds_log.append(dict(seed=seed, scenario=scenario, model=model_name, fold=fold,
                                          train=meta.uid.iloc[train].tolist(), test=meta.uid.iloc[test].tolist()))
                    for idx, s in zip(test, scores):
                        records.append(dict(seed=seed, scenario=scenario, model=model_name, fold=fold,
                                            uid=meta.uid.iloc[idx], environment=domains[idx], label=int(y[idx]),
                                            value=float(s), prediction=int(s >= .5),
                                            value_kind='relative_score_div_100' if 'score' in model_name else 'predicted_probability'))
                evaluated = np.isfinite(all_scores)
                summary.append(dict(seed=seed, scenario=scenario, model=model_name, subset='all',
                                    seconds=time.perf_counter()-start, **metrics(y[evaluated], all_scores[evaluated])))
                if scenario == 'mixed_cv':
                    for domain in ('real', 'sim'):
                        m = evaluated & (domains == domain)
                        summary.append(dict(seed=seed, scenario=scenario, model=model_name, subset=domain,
                                            **metrics(y[m], all_scores[m])))
                pd.DataFrame(records).to_csv(output/'task7_predictions.csv', index=False)
                dump(output/'task7_metrics.json', summary)
                dump(output/'task7_folds.json', folds_log)
                dump(output/'task7_learning_curves.json', curves)
    return pd.DataFrame(summary)


def fit_cluster(frames, safe=False):
    score = score_model(safe).fit(frames)
    z = score.group_z(frames)
    km = KMeans(3, n_init=50, random_state=42).fit(z)
    return score, km


def task8(frames, meta, output):
    domains, y = meta.environment.to_numpy(), meta.label.to_numpy()
    summaries, rows, profiles = [], [], []
    for safe in (False, True):
        variant = 'score_no_thumb' if safe else 'v2_score'
        for reference in ('real', 'sim', 'pooled'):
            train = np.arange(len(meta)) if reference == 'pooled' else np.flatnonzero(domains == reference)
            score, km = fit_cluster(frames.iloc[train], safe)
            # Crucial: the score reference and cluster centres use the SAME rows/coordinates.
            z = score.group_z(frames)
            cluster, values = km.predict(z), score.score(frames).to_numpy()
            score.save(output/f'{variant}_{reference}_score_params.json')
            dump(output/f'{variant}_{reference}_cluster_params.json',
                 dict(axes=list(z.columns), centers=km.cluster_centers_.tolist(),
                      reference_uids=meta.uid.iloc[train].tolist(), random_state=42,
                      interpretation='cluster IDs are local to this reference; no failure-cause labels inferred'))
            for c, centre in enumerate(km.cluster_centers_):
                profiles.append(dict(variant=variant, reference=reference, cluster=c,
                                     **dict(zip(z.columns, map(float, centre)))))
            for target in ('real', 'sim'):
                test = np.flatnonzero(domains == target)
                counts = pd.crosstab(pd.Series(cluster[test], name='cluster'), pd.Series(y[test], name='label'))
                descriptive = reference in (target, 'pooled')
                summaries.append(dict(variant=variant, reference=reference, target=target,
                    evaluation='descriptive_in_sample' if descriptive else 'held_out_domain',
                    **metrics(y[test], values[test]/100),
                    mean_score_by_label={str(label): float(values[test][y[test] == label].mean()) for label in (0, 1)},
                    cluster_counts={str(c): int((cluster[test] == c).sum()) for c in range(3)},
                    cluster_by_label={str(c): {str(label): int(counts.loc[c, label]) if c in counts.index and label in counts.columns else 0
                                              for label in (0, 1)} for c in range(3)},
                    silhouette=float(silhouette_score(z.iloc[test], cluster[test])) if 1 < len(set(cluster[test])) < len(test) else None))
                for i in test:
                    rows.append(dict(variant=variant, reference=reference, target=target, uid=meta.uid.iloc[i],
                        label=int(y[i]), score=float(values[i]), prediction=int(values[i] >= 50), cluster=int(cluster[i]),
                        evaluation='descriptive_in_sample' if descriptive else 'held_out_domain',
                        **{f'z_{k}': float(z.loc[i, k]) for k in z.columns}))
            if reference == 'pooled':
                profiles.append(dict(variant=variant, reference=reference, cluster='all',
                    cluster_environment_ARI=float(adjusted_rand_score(domains, cluster))))
    pd.DataFrame(rows).to_csv(output/'task8_episodes.csv', index=False)
    pd.DataFrame(profiles).to_csv(output/'task8_cluster_profiles.csv', index=False)
    dump(output/'task8_metrics.json', summaries)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=['7', '8', 'both'], default='both')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--backend', choices=['numpy', 'torch'], default='numpy')
    parser.add_argument('--output', type=Path, default=ROOT/'reports/domain_evaluation')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    real, sim = load_dataset(ROOT/'data'), load_dataset(ROOT/'data_sim')
    episodes = real+sim
    X, meta = build_sequences(episodes, n_points=40)
    meta['environment'] = ['real']*len(real)+['sim']*len(sim)
    meta['uid'] = meta.environment + ':' + meta.episode_id.astype(str)
    if meta.uid.duplicated().any():
        raise ValueError('Duplicate domain-qualified episode IDs')
    meta['path'] = [e.path.relative_to(ROOT).as_posix() for e in episodes]
    meta['sha256'] = [hashlib.sha256(e.path.read_bytes()).hexdigest() for e in episodes]
    if meta.sha256.duplicated().any():
        raise ValueError('Duplicate raw files: group them before validation')
    meta.to_csv(output/'dataset_manifest.csv', index=False)
    phase, _, _ = extract_phase_features(episodes)
    frames = pd.DataFrame([score_inputs_v2(e) for e in episodes])
    if not (np.isfinite(X).all() and np.isfinite(phase).all().all() and np.isfinite(frames).all().all()):
        raise ValueError('Nonfinite features')
    pd.concat([meta[['uid', 'environment', 'label']], phase], axis=1).to_csv(output/'phase_features.csv', index=False)
    pd.concat([meta[['uid', 'environment', 'label']], frames], axis=1).to_csv(output/'score_features.csv', index=False)
    dump(output/'run_config.json', dict(main='77338214ba70de622f33333f8811d68ce7eb6d54',
        preprocess='0da15b25c89f0e5295a50acffb7cf0a55d1148e9', lstm_pr='abe01beb4f3f9f82b137a756ae1e0804239bfa4c',
        backend=args.backend, epochs=args.epochs, seeds=args.seeds, python=platform.python_version(),
        numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__,
        torch=__import__('torch').__version__ if args.backend == 'torch' else None,
        sequence_shape=list(X.shape), channels=list(CHANNELS), labels='repository folder labels; no manual video relabeling',
        caveats=['v2 thumb correspondence is unresolved', 'v2 feature selection previously used real labels',
                 'same-domain and pooled task8 results are descriptive, not held-out accuracy',
                 'grip is upstream held-level ratio and may exceed 1; no added clipping'] +
                (['NumPy backend is a separate LSTM implementation, not a PyTorch reproduction'] if args.backend == 'numpy' else [])))
    print(f'Dataset: real={len(real)}, sim={len(sim)}, X={X.shape}', flush=True)
    if args.task in ('8', 'both'):
        task8(frames, meta, output)
    if args.task in ('7', 'both'):
        task7(X, phase, frames, meta, output, args.seeds, args.backend, args.epochs)


if __name__ == '__main__':
    main()
