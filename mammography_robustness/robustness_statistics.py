"""Statistical extensions for the prespecified robustness evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import pandas as pd

from . import evaluation as ev

MODELS = ("mobilenet_v3_small", "resnet18")
SEEDS = (42, 43, 44)
CONDITIONS = [("clean", "none")] + [(d, s) for d in ("noise", "blur", "contrast", "resolution") for s in ("low", "medium", "high")]
RUN_KEYS = ["model", "seed", "degradation", "severity"]
UNITS = ["patient_id", "breast_side"]
TOL = 1e-12


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate_matrix(frame, level, *, clean_only=False):
    """Require identical labeled evaluation units across the full run matrix."""
    units = list(ev.UNIT_COLUMNS[level])
    columns = units + (["case_id"] if level == "image" else []) + ["label"]
    conditions = CONDITIONS[:1] if clean_only else CONDITIONS
    expected = {(m, s, d, v) for m in MODELS for s in SEEDS for d, v in conditions}
    groups = frame.groupby(RUN_KEYS, sort=False)
    require(set(groups.groups) == expected, "Unexpected condition matrix")
    reference = None
    for _, group in groups:
        require(not group.duplicated(units).any(), "Duplicate evaluation unit")
        current = group[columns].sort_values(units).reset_index(drop=True)
        if reference is None:
            reference = current
        else:
            require(reference.equals(current), "Evaluation units or labels differ across runs")
    return reference


def verify_clean(test, clean, level):
    """Reject a combined table whose clean scores differ from the reference."""
    validate_matrix(test, level)
    validate_matrix(clean, level, clean_only=True)
    keys = RUN_KEYS + list(ev.UNIT_COLUMNS[level])
    columns = keys + (["case_id"] if level == "image" else []) + ["label", "score"]
    left = test[test.degradation == "clean"][columns].sort_values(keys).reset_index(drop=True)
    right = clean[columns].sort_values(keys).reset_index(drop=True)
    require(left.equals(right), "Clean test reference differs from combined predictions")


def relative_changes(frame):
    """Calculate relative AUC changes per seed; zero clean AUC is undefined."""
    keys = ["level", "subset", "model", "seed"]
    clean = frame.loc[(frame.degradation == "clean") & (frame.severity == "none"), keys + ["auc"]].rename(columns={"auc": "clean_auc"})
    result = frame.merge(clean, on=keys, how="left", validate="many_to_one", indicator=True)
    require(result["_merge"].eq("both").all(), "Missing clean AUC row")
    result = result.drop(columns="_merge")
    result["relative_delta_auc"] = result.delta_auc.div(result.clean_auc.where(result.clean_auc.ne(0)))
    return result


def relative_summary(per_run):
    """Extend the existing seed summaries without pooling confidence intervals."""
    keys = ["level", "subset", "model", "degradation", "severity"]
    summary = ev.summarize_over_seeds(per_run)
    rel = per_run.groupby(keys, sort=False, as_index=False).agg(
        relative_delta_auc_mean=("relative_delta_auc", "mean"),
        relative_delta_auc_sd=("relative_delta_auc", "std"),
        relative_delta_auc_valid_seeds=("relative_delta_auc", "count"),
    )
    result = summary.merge(rel, on=keys, validate="one_to_one")
    require(result.n_seeds.eq(len(SEEDS)).all(), "Incomplete training seed summary")
    for col in ("relative_delta_auc_mean", "relative_delta_auc_sd"):
        result.loc[result.relative_delta_auc_valid_seeds != len(SEEDS), col] = np.nan
    return result


def weighted_auc(y, score, weights):
    """Mann-Whitney AUC with breast multiplicities and half credit for ties."""
    pos, neg = y == 1, y == 0
    wpos, wneg = weights[:, pos], weights[:, neg]
    p, q = score[pos], score[neg]
    kernel = (p[:, None] > q[None, :]).astype(float) + .5 * (p[:, None] == q[None, :])
    num = np.sum((wpos @ kernel) * wneg, axis=1)
    den = wpos.sum(axis=1) * wneg.sum(axis=1)
    return np.divide(num, den, out=np.full(len(weights), np.nan), where=den > 0)


def paired_comparison(test, *, replicates=2000, seed=0):
    """Return paired summary, seed estimates, contextual differences and draws.

    The test table must include the regenerated clean control and every
    prespecified condition for all six checkpoints. The caller must establish
    its provenance and verify the reference before using these estimates.
    """
    if replicates < 1 or seed < 0:
        raise ValueError("Replicates must be positive and seed nonnegative")
    test = ev.validate_predictions(test, "breast")
    ref = validate_matrix(test, "breast")
    patients = sorted(ref.patient_id.unique().tolist())
    codes = np.array([patients.index(p) for p in ref.patient_id])
    y = ref.label.to_numpy()
    require(set(y) == {0, 1}, "Full test set lacks a class")
    # One stream shared across all architectures, seeds and conditions.
    rng = np.random.Generator(np.random.PCG64(seed))
    draws = rng.integers(0, len(patients), size=(replicates, len(patients)))
    counts = np.array([np.bincount(d, minlength=len(patients)) for d in draws])
    weights = np.vstack([np.ones((1, len(y)), dtype=np.int64), counts[:, codes]])
    auc = np.empty((2, 3, len(CONDITIONS), replicates + 1))
    groups = test.groupby(RUN_KEYS)
    for i, model in enumerate(MODELS):
        for j, training_seed in enumerate(SEEDS):
            for k, (degradation, severity) in enumerate(CONDITIONS):
                group = groups.get_group((model, training_seed, degradation, severity)).sort_values(UNITS)
                auc[i, j, k] = weighted_auc(y, group.score.to_numpy(), weights)
    valid = np.isfinite(auc[:, :, :, 1:]).all(axis=(0, 1, 2))
    require(np.isfinite(auc[:, :, :, 0]).all(), "Undefined observed AUC")
    delta = auc - auc[:, :, [0], :]
    contrast = delta[1] - delta[0]
    raw = auc[1] - auc[0]

    def ci(values):
        if not valid.any():
            return (np.nan, np.nan)
        return tuple(np.quantile(values[1:][valid], [.025, .975], method="linear"))

    rows, seed_rows, raw_rows = [], [], []
    for k, (degradation, severity) in enumerate(CONDITIONS[1:], start=1):
        dif = contrast[:, k, 0]
        mean = contrast[:, k, :].mean(axis=0)
        lo, hi = ci(mean)
        signs = np.where(dif > TOL, 1, np.where(dif < -TOL, -1, 0))
        rows.append(dict(
            degradation=degradation, severity=severity,
            mobilenet_delta_auc_mean=delta[0, :, k, 0].mean(),
            resnet_delta_auc_mean=delta[1, :, k, 0].mean(),
            difference_in_delta_auc=mean[0], ci_low=lo, ci_high=hi,
            valid_bootstrap_draws=int(valid.sum()), total_draws=replicates,
            seeds_positive=int((signs == 1).sum()),
            seeds_negative=int((signs == -1).sum()), seeds_zero=int((signs == 0).sum()),
            direction_consistent=bool((signs == 1).all() or (signs == -1).all()),
        ))
        # Raw degraded AUC is contextual, not the primary retention contrast.
        rawmean = raw[:, k, :].mean(axis=0)
        rlo, rhi = ci(rawmean)
        raw_rows.append(dict(
            degradation=degradation, severity=severity,
            raw_degraded_auc_difference=rawmean[0], ci_low=rlo, ci_high=rhi,
            valid_bootstrap_draws=int(valid.sum()),
        ))
        for j, training_seed in enumerate(SEEDS):
            seed_rows.append(dict(
                degradation=degradation, severity=severity, seed=training_seed,
                mobilenet_clean_auc=auc[0, j, 0, 0],
                mobilenet_degraded_auc=auc[0, j, k, 0],
                mobilenet_delta_auc=delta[0, j, k, 0],
                resnet_clean_auc=auc[1, j, 0, 0],
                resnet_degraded_auc=auc[1, j, k, 0],
                resnet_delta_auc=delta[1, j, k, 0], difference_in_delta_auc=dif[j],
            ))
    return pd.DataFrame(rows), pd.DataFrame(seed_rows), pd.DataFrame(raw_rows), draws, patients, valid


def sha256(path):
    with Path(path).open('rb') as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('paired', 'within'))
    parser.add_argument('--test', type=Path, required=True)
    parser.add_argument('--test-metadata', type=Path, required=True)
    parser.add_argument('--clean-test', type=Path, required=True)
    parser.add_argument('--clean-test-metadata', type=Path, required=True)
    parser.add_argument('--validation', type=Path)
    parser.add_argument('--validation-metadata', type=Path)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    inputs = {name: getattr(args, name) for name in ('test', 'test_metadata', 'clean_test', 'clean_test_metadata', 'validation', 'validation_metadata') if getattr(args, name) is not None}
    if args.mode == 'within' and not {'validation', 'validation_metadata'} <= inputs.keys():
        parser.error('within mode requires --validation and --validation-metadata')
    if args.mode == 'paired' and ('validation' in inputs or 'validation_metadata' in inputs):
        parser.error('paired mode uses threshold-free breast AUC; validation is not needed')
    test, level = ev.load_predictions(args.test, args.test_metadata)
    clean, clean_level = ev.load_predictions(args.clean_test, args.clean_test_metadata)
    require(level == clean_level, 'Prediction levels differ')
    verify_clean(test, clean, level)
    if args.mode == 'paired':
        require(level == 'breast', 'Paired comparison requires breast predictions')
        summary, per_seed, raw, draws, patients, valid = paired_comparison(test)
        outputs = {'paired_auc_degradation_summary.csv': summary,
                   'paired_auc_degradation_by_seed.csv': per_seed,
                   'raw_degraded_auc_difference_context.csv': raw}
        details = {'valid_draws': int(valid.sum()), 'excluded_draws': int(len(valid)-valid.sum()),
                   'generator': 'PCG64(0)', 'patient_order': 'lexicographic', 'direction_zero_tolerance': TOL}
    else:
        val, val_level = ev.load_predictions(args.validation, args.validation_metadata)
        require(level == val_level, 'Validation and test prediction levels differ')
        validate_matrix(val, level, clean_only=True)
        require(not set(val.patient_id) & set(test.patient_id), 'Validation/test patient overlap')
        thresholds = ev.validation_thresholds(val)
        per = relative_changes(ev.evaluate_predictions(test, level, thresholds, n_bootstrap=2000, confidence=.95, bootstrap_seed=0))
        outputs = {f'{level}_metrics_by_run.csv': per, f'{level}_metrics_summary.csv': relative_summary(per)}
        details = {'thresholds': [{'model': m, 'seed': s, 'threshold': v, 'source': src} for (m, s), (v, src) in sorted(thresholds.items())]}
    # A new output directory prevents accidental overwriting of previous analyses.
    args.out_dir.mkdir(parents=True, exist_ok=False)
    for name, frame in outputs.items():
        frame.to_csv(args.out_dir / name, index=False)
    if args.mode == 'paired':
        np.save(args.out_dir / 'patient_draw_indices.npy', draws, allow_pickle=False)
        np.save(args.out_dir / 'valid_bootstrap_draws.npy', valid, allow_pickle=False)
        (args.out_dir / 'private_patient_index.json').write_text(json.dumps(patients) + '\n', encoding='utf-8')
    (args.out_dir / 'packages.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True), encoding='utf-8')
    manifest = {'mode': args.mode, 'level': level, 'bootstrap_replicates': 2000, 'bootstrap_seed': 0,
                'confidence': .95, 'python': sys.version, 'platform': platform.platform(),
                'input_sha256': {name: sha256(path) for name, path in inputs.items()},
                'source_sha256': {'robustness_statistics.py': sha256(__file__), 'evaluation.py': sha256(ev.__file__)},
                **details, 'output_sha256': {p.name: sha256(p) for p in sorted(args.out_dir.iterdir())}}
    (args.out_dir / 'analysis_manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(f'Analysis saved privately: {args.out_dir}')


if __name__ == '__main__':
    main()
