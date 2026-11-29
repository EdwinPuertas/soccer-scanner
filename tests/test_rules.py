"""Reglas, banderas, plugins y configuración de ligas."""
import json
import os
import unittest

from core.registry import CHECKS, CONNECTORS, FLAGS, autodiscover
from market.odds import no_vig
from rules.engine import RANK, evaluate, load_config, validate_config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
autodiscover("connectors")

BASE = {"p_a": [0.55, 0.25, 0.20], "p_b": [0.53, 0.26, 0.21],
        "odds": {"home": 2.30, "draw": 3.40, "away": 3.30}, "n_home": 30, "n_away": 30,
        "calendar": {"home": {}, "away": {}}}


def case(**kw):
    m = json.loads(json.dumps(BASE))
    m.update(kw)
    return evaluate(m)


class TestRules(unittest.TestCase):
    def test_config_valid(self):
        self.assertEqual(validate_config(load_config()), [])

    def test_value_pick(self):
        r = case()
        self.assertEqual(r["selection"], "1")
        self.assertGreater(r["edge_novig_pp"], 0)
        self.assertIn(r["verdict"], ("VALOR", "FUERTE"))
        self.assertEqual(r["flags"], [])

    def test_no_odds_caps_neutral(self):
        r = case(odds=None)
        self.assertIn("PARTIDO_SIN_CUOTA", r["flags"])
        self.assertLessEqual(RANK[r["verdict"]], RANK["NEUTRO"])
        self.assertEqual(r["selection"], "1")    # sin cuota: el resultado más probable

    def test_small_sample_forces_avoid(self):
        r = case(n_home=3)
        self.assertIn("MUESTRA_INSUFICIENTE", r["flags"])
        self.assertEqual(r["verdict"], "EVITAR")

    def test_disagreement_caps(self):
        r = case(p_a=[0.55, 0.25, 0.20], p_b=[0.30, 0.30, 0.40])
        self.assertIn("MOTORES_EN_DESACUERDO", r["flags"])
        self.assertLessEqual(RANK[r["verdict"]], RANK["NEUTRO"])

    def test_suspicious_edge(self):
        r = case(p_a=[0.80, 0.12, 0.08], p_b=[0.78, 0.13, 0.09])
        self.assertIn("EDGE_SOSPECHOSO", r["flags"])
        self.assertLessEqual(RANK[r["verdict"]], RANK["NEUTRO"])

    def test_calendar_and_rotation_lower_score(self):
        base = case()["score"]
        busy = case(calendar={"home": {"prev_h": 60, "next_h": 70, "other_comp": "UEFA Champions League (+3 d)",
                                       "travel": "vuelve de jugar de visitante en copa continental"},
                              "away": {}})
        self.assertLess(busy["score"], base)

    def test_no_vig_sums_one(self):
        p, margin = no_vig([2.30, 3.40, 3.30])
        self.assertAlmostEqual(sum(p), 1.0)
        self.assertGreater(margin, 0)


class TestPlugins(unittest.TestCase):
    def test_registered(self):
        for c in ("ventaja_sin_margen", "ventaja_equilibrio", "acuerdo_motores", "muestra", "calendario", "rotacion"):
            self.assertIn(c, CHECKS)
        for f in ("MUESTRA_INSUFICIENTE", "MOTORES_EN_DESACUERDO", "EDGE_SOSPECHOSO", "PARTIDO_SIN_CUOTA"):
            self.assertIn(f, FLAGS)
        for c in ("espn", "csv_cache", "synthetic", "odds_api"):
            self.assertIn(c, CONNECTORS)

    def test_leagues_one_line_each(self):
        text = open(os.path.join(ROOT, "config", "leagues.json"), encoding="utf-8").read()
        cfg = json.loads(text)
        codes = [l["code"] for l in cfg["leagues"]]
        self.assertEqual(len(codes), len(set(codes)))
        for code in codes:
            line = [ln for ln in text.splitlines() if f'"code": "{code}"' in ln]
            self.assertEqual(len(line), 1, f"{code} debe ocupar una sola línea")
            json.loads(line[0].strip().rstrip(","))
        for l in cfg["leagues"]:
            for p in l.get("pool", []):
                self.assertIn(p, codes)
                self.assertEqual(int(l["stage"]), 2)


class TestOddsMatching(unittest.TestCase):
    def test_match_names(self):
        from connectors.odds_api import match_event, same_team
        self.assertGreaterEqual(same_team("Manchester United", "Man Utd"), 1.0)
        self.assertGreaterEqual(same_team("Atlético Nacional", "Atletico Nacional"), 1.0)
        m = [{"event_id": "1", "date_utc": "2026-12-01T20:00Z", "home": "Coventry City", "away": "Ipswich Town"}]
        ev = {"commence_time": "2026-12-01T20:00:00Z", "home_team": "Coventry City", "away_team": "Ipswich Town"}
        self.assertEqual(match_event(ev, m)["event_id"], "1")


if __name__ == "__main__":
    unittest.main()
