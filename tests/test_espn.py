"""Conector ESPN con respuestas reales guardadas por el workflow "Probar fuentes"."""
import glob
import json
import os
import shutil
import tempfile
import unittest
from datetime import date
from unittest import mock

from connectors import espn
from connectors.espn import Espn, parse_scoreboard, parse_summary, read_cache

FIX = os.path.join(os.path.dirname(__file__), "fixtures", "espn")


def load(name):
    with open(os.path.join(FIX, name), encoding="utf-8") as f:
        return json.load(f)


class TestParse(unittest.TestCase):
    def test_all_leagues_parse(self):
        files = glob.glob(os.path.join(FIX, "*_scoreboard_*.json"))
        self.assertGreaterEqual(len(files), 9)
        for f in files:
            league = os.path.basename(f).split("_")[0]
            rows = parse_scoreboard(json.load(open(f, encoding="utf-8")), league)
            for r in rows:
                self.assertTrue(r["home_id"] and r["away_id"] and r["date_utc"], f)
                if r["completed"]:
                    self.assertIsInstance(r["hg"], int)

    def test_completed_match_stats(self):
        rows = parse_scoreboard(load("eng.1_scoreboard_20261129.json"), "eng.1")
        r = rows[0]
        self.assertEqual((r["home"], r["away"], r["hg"], r["ag"]), ("Everton", "Liverpool", 1, 1))
        self.assertEqual(r["status_name"], "STATUS_FULL_TIME")
        self.assertEqual(r["valid_90"], 1)
        self.assertGreater(r["h_shots"], 0)
        self.assertAlmostEqual(r["h_poss"] + r["a_poss"], 100, delta=0.2)
        self.assertEqual(r["odds_home"], "")   # ESPN manda odds=[null] en partidos terminados

    def test_upcoming_odds_from_moneyline(self):
        r = parse_scoreboard(load("eng.1_scoreboard_next.json"), "eng.1")[0]
        self.assertEqual(r["completed"], 0)
        self.assertEqual(r["h_sot"], "")     # sin estadísticas antes del partido
        for k in ("odds_home", "odds_draw", "odds_away"):
            self.assertGreater(r[k], 1.0)
        self.assertTrue(r["odds_provider"].startswith("espn:"))

    def test_penalties_not_valid_90(self):
        found = False
        for f in glob.glob(os.path.join(FIX, "*_scoreboard_*.json")):
            for r in parse_scoreboard(json.load(open(f, encoding="utf-8")), "x"):
                if r["status_name"] == "STATUS_FINAL_PEN":
                    found = True
                    self.assertEqual(r["valid_90"], 0)
        if not found:
            self.skipTest("no hay un partido con penales en las muestras")

    def test_summary_formation_and_pickcenter_odds(self):
        sm = load("eng.1_summary_401878753.json")
        comp = sm["header"]["competitions"][0]["competitors"]
        row = {k: "" for k in espn.MATCH_FIELDS}
        row.update(event_id="401878753", home_id=[c["id"] for c in comp if c["homeAway"] == "home"][0],
                   away_id=[c["id"] for c in comp if c["homeAway"] == "away"][0])
        out = parse_summary(sm, row)
        self.assertRegex(out["h_formation"], r"^\d(-\d)+$")
        self.assertGreater(out["odds_draw"], 1.0)
        self.assertEqual(out["summary_ok"], 1)

    def test_american_to_decimal(self):
        self.assertAlmostEqual(espn.american_to_decimal("+150"), 2.5)
        self.assertAlmostEqual(espn.american_to_decimal(-200), 1.5)
        self.assertEqual(espn.american_to_decimal(None), "")


class TestFetchCache(unittest.TestCase):
    """fetch() en paralelo con un getter falso: caché incremental y fechas cerradas."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.p = mock.patch.object(espn, "DATA", self.tmp)
        self.p.start()

    def tearDown(self):
        self.p.stop()
        shutil.rmtree(self.tmp)

    def _getter(self, calls):
        sb_done = load("eng.1_scoreboard_20261129.json")
        sm = load("eng.1_summary_401878753.json")

        def get(url):
            calls.append(url)
            if "summary" in url:
                return sm
            return sb_done if "dates=20261129" in url else {"events": []}
        return get

    def test_incremental(self):
        calls = []
        rows = Espn(getter=self._getter(calls)).fetch("eng.1", history_days=10, lookahead_days=2,
                                                      workers=4, today=date(2026, 12, 3))
        self.assertEqual(len(rows), 6)
        n_sb = sum("scoreboard" in c for c in calls)
        self.assertEqual(n_sb, 13)
        self.assertEqual(sum("summary" in c for c in calls), 6)
        self.assertEqual(len(read_cache("eng.1")), 6)
        # segunda corrida: las fechas cerradas no se vuelven a pedir ni los resúmenes ya hechos
        calls2 = []
        Espn(getter=self._getter(calls2)).fetch("eng.1", history_days=10, lookahead_days=2,
                                                 workers=4, today=date(2026, 12, 3))
        self.assertLess(sum("scoreboard" in c for c in calls2), n_sb)
        self.assertEqual(sum("summary" in c for c in calls2), 0)

    def test_errors_are_reported_not_raised(self):
        def bad(url):
            raise TimeoutError("lento")
        conn = Espn(getter=bad)
        rows = conn.fetch("eng.1", history_days=2, lookahead_days=0, workers=2, today=date(2026, 12, 3))
        self.assertEqual(rows, [])
        self.assertEqual(len(conn.last_fetch_stats["errors"]), 3)


if __name__ == "__main__":
    unittest.main()
