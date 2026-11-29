"""Métricas, Elo, Dixon-Coles, motor A y prueba de fuga."""
import unittest
from datetime import date

import numpy as np
import pandas as pd

from backtest.metrics import brier, check_probs, log_loss, rps
from connectors.synthetic import Synthetic, teams_for
from model.data import played, to_frame
from model.dixon_coles import DixonColes, markets, score_matrix
from model.elo import EloBaseline, run_elo
from model.engine_a import EngineA
from model.features import FEATURES, build_features

TODAY = date(2026, 11, 29)


def synth(league="eng.1", days=730):
    return to_frame(Synthetic().fetch(league, history_days=days, today=TODAY))


class TestMetrics(unittest.TestCase):
    def test_perfect_and_uniform(self):
        y = [0, 1, 2]
        self.assertAlmostEqual(rps(np.eye(3), y), 0.0)
        self.assertAlmostEqual(brier(np.eye(3), y), 0.0)
        u = np.full((3, 3), 1 / 3)
        self.assertAlmostEqual(log_loss(u, y), np.log(3))

    def test_rps_orders_outcomes(self):
        # predecir empate cuando gana el local es "menos malo" que predecir visitante
        self.assertLess(rps([[0, 1, 0]], [0]), rps([[0, 0, 1]], [0]))

    def test_rejects_bad_probs(self):
        with self.assertRaises(ValueError):
            check_probs([[0.5, 0.3, 0.3]])


class TestDixonColes(unittest.TestCase):
    def test_matrix_sums_to_one(self):
        for lh, la, rho in ((1.4, 1.1, -0.1), (0.3, 3.2, 0.05), (2.5, 0.4, 0.0)):
            m = score_matrix(lh, la, rho)
            self.assertAlmostEqual(m.sum(), 1.0, places=12)
            mk = markets(m)
            self.assertAlmostEqual(mk["p"].sum(), 1.0, places=12)
            self.assertTrue(0 < mk["over25"] < 1 and 0 < mk["btts"] < 1)

    def test_recovers_strengths(self):
        df = synth()
        dc = DixonColes(xi=0.0).fit(played(df))
        true = {t["id"]: t["att"] for t in teams_for("eng.1")}
        est = np.array([dc.att[t] for t in true])
        tr = np.array(list(true.values()))
        self.assertGreater(np.corrcoef(est, tr - tr.mean())[0, 1], 0.85)
        self.assertGreater(dc.gamma, 0.1)
        p, _ = dc.predict(df.tail(20))
        np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-9)


class TestElo(unittest.TestCase):
    def test_pre_match_and_sum(self):
        df, ratings = run_elo(synth())
        self.assertTrue((df["elo_h"].iloc[:6] == 1500).all())   # primer partido de cada equipo
        p = EloBaseline().fit(df[df["res"] >= 0]).predict(df.tail(30))
        np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-9)
        self.assertTrue((p > 0).all())


class TestEngineA(unittest.TestCase):
    def test_probs_sum_one(self):
        df, _ = run_elo(synth(days=900))
        f = build_features(df)
        eng = EngineA().fit(f[f["res"] >= 0])
        p = eng.predict(f.tail(40))
        np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-9)
        self.assertIsNotNone(eng.model)


class TestLeakage(unittest.TestCase):
    def test_future_results_do_not_change_past_features(self):
        df, _ = run_elo(synth())
        cut = df["date"].iloc[len(df) // 2]
        f1 = build_features(df)
        alt = df.copy()
        fut = alt["date"] >= cut
        alt.loc[fut, "hg"] = 9
        alt.loc[fut, "ag"] = 0
        alt.loc[fut, ["h_sot", "a_sot", "h_shots", "a_shots"]] = 30
        alt, _ = run_elo(alt)
        f2 = build_features(alt)
        past = f1["date"] <= cut   # el propio partido del corte tampoco puede verse a sí mismo
        a = f1.loc[past, FEATURES].to_numpy(float)
        b = f2.loc[past, FEATURES].to_numpy(float)
        np.testing.assert_allclose(a, b, equal_nan=True)


if __name__ == "__main__":
    unittest.main()


class TestEnsemble(unittest.TestCase):
    def test_weights_simplex_and_sum(self):
        from model.ensemble import combine, fit_weights
        rng = np.random.default_rng(0)
        y = rng.integers(0, 3, 300)
        good = np.full((300, 3), 0.15)
        good[np.arange(300), y] = 0.7
        noise = rng.dirichlet([1, 1, 1], 300)
        probs = {"motor_a": noise, "motor_b": good, "elo": np.full((300, 3), 1 / 3)}
        w = fit_weights(probs, y)
        self.assertAlmostEqual(sum(w.values()), 1.0, places=3)
        self.assertGreater(w["motor_b"], w["motor_a"])
        np.testing.assert_allclose(combine(probs, w).sum(axis=1), 1.0, atol=1e-12)
