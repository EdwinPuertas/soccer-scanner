"""Corrida completa con datos simulados: agentes, JSON del panel y sumas = 1."""
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

from agents import consolidate, runner

TODAY = "2026-11-29"


class TestRunner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.patches = [mock.patch.object(runner, "SITE_DATA", cls.tmp),
                       mock.patch.object(runner, "ROOT", cls.tmp),
                       mock.patch.object(consolidate, "SITE_DATA", cls.tmp)]
        for p in cls.patches:
            p.start()
        cls.codes = ["eng.1", "uefa.champions"]
        for c in cls.codes:
            runner.main(["--league", c, "--source", "synthetic", "--today", TODAY])
        consolidate.consolidate("https://example.org/run")

    @classmethod
    def tearDownClass(cls):
        for p in cls.patches:
            p.stop()
        shutil.rmtree(cls.tmp)

    def load(self, code):
        return json.load(open(os.path.join(self.tmp, "leagues", f"{code}.json"), encoding="utf-8"))

    def test_agents_ran(self):
        for c in self.codes:
            d = self.load(c)
            st = {a["name"]: a["status"] for a in d["agents"]}
            self.assertNotIn("error", st.values(), st)
            for name in ("ingesta", "pool", "elo", "features", "motor_b", "motor_a", "mercado", "reglas",
                         "backtest", "historial"):
                self.assertIn(name, st)
            self.assertTrue(d["disclaimer"])

    def test_published_probs_sum_exactly_one(self):
        for c in self.codes:
            d = self.load(c)
            self.assertGreater(len(d["predictions"]), 0)
            for p in d["predictions"]:
                for e in ("ens", "A", "B", "elo"):
                    self.assertLess(abs(sum(p["engines"][e]["p"]) - 1.0), 1e-9, (c, e, p["engines"][e]["p"]))
                if p["odds"]:
                    self.assertLess(abs(sum(p["odds"]["novig"]) - 1.0), 1e-9)

    def test_backtest_metrics(self):
        bt = self.load("eng.1")["backtest"]
        self.assertGreater(bt["n"], 50)
        for m in ("frecuencias", "elo", "motor_a", "motor_b"):
            self.assertIn("rps", bt["metrics"][m])
        # con datos simulados de fuerzas reales, Dixon-Coles debe ganarle a las frecuencias
        self.assertLess(bt["metrics"]["motor_b"]["rps"], bt["metrics"]["frecuencias"]["rps"])

    def test_ensemble_out_of_sample(self):
        bt = self.load("eng.1")["backtest"]
        oos = bt["ensemble"]["oos"]
        self.assertIn("ensamble", oos)
        self.assertAlmostEqual(sum(bt["ensemble"]["weights"].values()), 1.0, places=3)

    def test_cup_uses_pool(self):
        d = self.load("uefa.champions")
        pool = next(a for a in d["agents"] if a["name"] == "pool")
        self.assertGreater(pool["records"], 1000)

    def test_index(self):
        idx = json.load(open(os.path.join(self.tmp, "index.json"), encoding="utf-8"))
        st = {l["code"]: l["status"] for l in idx["leagues"]}
        self.assertEqual(st["esp.1"], "missing")
        self.assertIn(st["eng.1"], ("ok", "warn"))
        self.assertIn("No es consejo de apuestas", idx["disclaimer"])


if __name__ == "__main__":
    unittest.main()
