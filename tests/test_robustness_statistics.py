"""Synthetic regression tests for the robustness statistics extensions."""
import unittest
import numpy as np
import pandas as pd

from mammography_robustness import evaluation as ev
from mammography_robustness import robustness_statistics as rs


def synthetic_matrix(n_patients=4, bilateral=2):
    rng = np.random.default_rng(17)
    rows = []
    for model in rs.MODELS:
        for seed in rs.SEEDS:
            for degradation, severity in rs.CONDITIONS:
                for patient in range(n_patients):
                    for side in ('L', 'R') if patient < bilateral else ('L',):
                        rows.append(dict(patient_id=f'p{patient:03}', breast_side=side,
                                         label=(patient + (side == 'R')) % 2,
                                         score=float(rng.integers(0, 10) / 10), model=model,
                                         seed=seed, degradation=degradation, severity=severity))
    return pd.DataFrame(rows)


class RobustnessStatisticsTests(unittest.TestCase):
    def test_weighted_auc_matches_explicit_patient_resampling(self):
        y = np.array([1, 0, 1, 0, 0, 1, 1])
        p = np.array([0, 0, 1, 2, 2, 3, 3])
        score = np.array([.4, .4, .7, .8, .1, .9, .3])
        draws = np.random.default_rng(0).integers(0, 4, size=(100, 4))
        counts = np.array([np.bincount(d, minlength=4) for d in draws])
        expected = []
        for draw in draws:
            idx = np.concatenate([np.flatnonzero(p == j) for j in draw])
            expected.append(ev.roc_auc(y[idx], score[idx]))
        np.testing.assert_allclose(rs.weighted_auc(y, score, counts[:, p]), expected,
                                   atol=1e-12, rtol=0, equal_nan=True)
        self.assertTrue(np.isnan(rs.weighted_auc(y, score, np.array([[0,0,1,0,0,1,1]]))[0]))

    def test_full_matrix_and_shared_draws(self):
        frame = synthetic_matrix(49, 40)
        summary, per, raw, draws, patients, valid = rs.paired_comparison(frame)
        self.assertEqual((len(summary), len(per), len(raw)), (12, 36, 12))
        self.assertEqual(draws.shape, (2000, 49))
        np.testing.assert_array_equal(draws, np.random.Generator(np.random.PCG64(0)).integers(0,49,size=(2000,49)))
        self.assertTrue(valid.all())
        groups = frame.groupby(rs.RUN_KEYS)
        # Independently recompute the point estimates and one condition's full CI.
        d, v = rs.CONDITIONS[1]
        ref = groups.get_group((rs.MODELS[0], rs.SEEDS[0], 'clean', 'none')).sort_values(rs.UNITS)
        codes = np.array([patients.index(p) for p in ref.patient_id])
        labels = ref.label.to_numpy()
        def contrast(idx):
            vals = []
            for m in rs.MODELS:
                for s in rs.SEEDS:
                    aucs = [ev.roc_auc(labels[idx], groups.get_group((m,s,*c)).sort_values(rs.UNITS).score.to_numpy()[idx]) for c in [('clean','none'),(d,v)]]
                    vals.append(aucs[1] - aucs[0])
            return np.mean(np.array(vals[3:])-np.array(vals[:3]))
        expected = contrast(np.arange(len(labels)))
        self.assertAlmostEqual(summary.iloc[0].difference_in_delta_auc, expected)
        # Cache the score vectors for the explicit resampling reference.
        vectors = {(m,s,c): groups.get_group((m,s,*c)).sort_values(rs.UNITS).score.to_numpy()
                   for m in rs.MODELS for s in rs.SEEDS for c in [('clean','none'),(d,v)]}
        def fast_reference(idx):
            change = [ev.roc_auc(labels[idx], vectors[m,s,(d,v)][idx]) - ev.roc_auc(labels[idx], vectors[m,s,('clean','none')][idx]) for m in rs.MODELS for s in rs.SEEDS]
            return np.mean(np.array(change[3:])-np.array(change[:3]))
        samples = [fast_reference(np.concatenate([np.flatnonzero(codes == p) for p in draw])) for draw in draws]
        np.testing.assert_allclose(summary.iloc[0][['ci_low','ci_high']].astype(float), np.quantile(samples,[.025,.975]),atol=1e-12,rtol=0)
        self.assertTrue((summary.seeds_positive+summary.seeds_negative+summary.seeds_zero == 3).all())

    def test_row_order_invariance(self):
        frame = synthetic_matrix()
        a = rs.paired_comparison(frame, replicates=30)
        b = rs.paired_comparison(frame.sample(frac=1, random_state=5), replicates=30)
        for left, right in zip(a[:3], b[:3]):
            pd.testing.assert_frame_equal(left, right)
        np.testing.assert_array_equal(a[3], b[3])

    def test_rejects_incomplete_matrix_and_changed_clean_reference(self):
        frame = ev.validate_predictions(synthetic_matrix(), 'breast')
        with self.assertRaises(ValueError):
            rs.paired_comparison(frame.iloc[1:], replicates=10)
        clean = frame[frame.degradation == 'clean'].copy()
        rs.verify_clean(frame, clean, 'breast')
        clean.loc[clean.index[0], 'score'] = .12345
        with self.assertRaises(ValueError):
            rs.verify_clean(frame, clean, 'breast')

    def test_relative_change_per_seed_and_undefined_denominator(self):
        rows = []
        for seed, clean, delta in [(42,.5,-.1),(43,.8,-.1),(44,0.,.1)]:
            for d,v,a,change in [('clean','none',clean,0),('noise','low',clean+delta,delta)]:
                rows.append(dict(level='breast',subset='all',model=rs.MODELS[0],seed=seed,
                                 degradation=d,severity=v,auc=a,delta_auc=change))
        out = rs.relative_changes(pd.DataFrame(rows))
        degraded = out[out.degradation == 'noise'].sort_values('seed')
        np.testing.assert_allclose(degraded.relative_delta_auc,[-.2,-.125,np.nan],equal_nan=True)

    def test_relative_summary_matches_seed_first_rule(self):
        frame = ev.validate_predictions(synthetic_matrix(), 'breast')
        thresholds = ev.fixed_thresholds(frame, .5)
        per = rs.relative_changes(ev.evaluate_predictions(frame,'breast',thresholds,n_bootstrap=0))
        summary = rs.relative_summary(per)
        self.assertEqual(len(summary), 26)
        for _, row in summary.iterrows():
            group = per[(per.model == row.model)&(per.degradation == row.degradation)&(per.severity == row.severity)]
            self.assertEqual(row.relative_delta_auc_valid_seeds, group.relative_delta_auc.count())
            if group.relative_delta_auc.count() == 3:
                self.assertAlmostEqual(row.relative_delta_auc_mean, group.relative_delta_auc.mean())
                self.assertAlmostEqual(row.relative_delta_auc_sd, group.relative_delta_auc.std(ddof=1))
            else:
                self.assertTrue(np.isnan(row.relative_delta_auc_mean))


if __name__ == '__main__':
    unittest.main()
