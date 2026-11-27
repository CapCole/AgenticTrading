"""Tests for the results-tracker data builder, on synthetic ledgers. No network.

Run: python -m unittest test_paper_dashboard
"""
import unittest

import pandas as pd

from paper_dashboard import build_daily, build_shares, build_trades, build_weekly

DAYS = pd.bdate_range("2026-11-09", periods=4)  # 9..12 Nov


def _ledger(history, trades=(), cash=100_000.0):
    return {"capital": 100_000.0, "cash": cash, "shares": {}, "pending": None,
            "history": [{"date": d, "equity": e} for d, e in history], "trades": list(trades)}


def _ledgers():
    mom = _ledger([("2026-11-09", 100_000.0), ("2026-11-12", 95_000.0)],
                  [{"date": "2026-11-10", "ticker": "AAA.JO", "value": 50_000.0, "cost": 300.0}])
    stx = _ledger([("2026-11-09", 100_000.0), ("2026-11-12", 90_000.0)],
                  [{"date": "2026-11-10", "ticker": "STX40.JO", "value": 99_000.0, "cost": 600.0}])
    eq = _ledger([("2026-11-09", 100_000.0), ("2026-11-12", 92_000.0)])
    return {"momentum": mom, "stx40": stx, "equal_weight": eq}


class WeeklyTest(unittest.TestCase):
    def test_rows_carry_returns_gap_and_cumulative_costs(self):
        log = {"2026-11-12": {"sent": "2026-11-13", "subject": "week 1", "note": ""}}
        rows = build_weekly(_ledgers(), log)
        self.assertEqual([r["week"] for r in rows], [0, 1])
        last = rows[1]
        self.assertEqual(last["momentum_return_pct"], -5.0)
        self.assertEqual(last["stx40_return_pct"], -10.0)
        self.assertEqual(last["momentum_vs_stx40_pts"], 5.0)
        self.assertEqual(last["momentum_costs"], 300.0)
        self.assertEqual(last["momentum_trades"], 1)
        self.assertEqual(last["email_sent"], "2026-11-13")

    def test_a_run_missing_from_the_email_log_gets_blank_email_fields(self):
        rows = build_weekly(_ledgers(), {})
        self.assertIsNone(rows[1]["email_sent"])
        self.assertEqual(rows[1]["note"], "")


class TradesTest(unittest.TestCase):
    def test_trades_are_named_by_side_without_the_suffix(self):
        led = _ledger([], [{"date": "2026-11-10", "ticker": "AAA.JO", "value": -1234.5, "cost": 5.0}])
        self.assertEqual(build_trades(led), [{"id": "2026-11-10-AAA.JO", "date": "2026-11-10", "share": "AAA",
                                             "side": "sell", "value_r": 1234.5, "cost_r": 5.0}])


class DailyTest(unittest.TestCase):
    def test_rebuilds_value_from_trades_at_the_open_and_marks_at_the_close(self):
        opens = pd.DataFrame({"AAA.JO": [10.0] * 4}, index=DAYS)
        closes = pd.DataFrame({"AAA.JO": [10.0, 10.0, 11.0, 12.0]}, index=DAYS)
        led = _ledger([("2026-11-09", 100_000.0)],
                      [{"date": "2026-11-10", "ticker": "AAA.JO", "value": 50_000.0, "cost": 100.0}])
        vals = build_daily({"momentum": led}, opens, closes)
        self.assertEqual([v["date"] for v in vals], ["2026-11-09", "2026-11-10", "2026-11-11", "2026-11-12"])
        self.assertEqual(vals[0]["momentum"], 100_000.0)
        self.assertEqual(vals[1]["momentum"], 99_900.0)        # cost only
        self.assertEqual(vals[3]["momentum"], 99_900.0 + 5000 * 2)  # 5,000 shares up R2


class SharesTest(unittest.TestCase):
    def test_returns_since_start_and_flags_momentum_holdings(self):
        closes = pd.DataFrame({"AAA.JO": [10.0, 9.0], "BBB.JO": [10.0, 11.0], "STX40.JO": [10.0, 10.5]},
                              index=DAYS[:2])
        mom = {"shares": {"AAA.JO": 1.0}, "pending": {"weights": {"BBB.JO": 1.0}}}
        rows = {r["share"]: r for r in build_shares(closes, mom)}
        self.assertEqual(rows["AAA"]["return_pct"], -10.0)
        self.assertTrue(rows["AAA"]["momentum_holds"])
        self.assertTrue(rows["BBB"]["momentum_next_target"])
        self.assertEqual(rows["STX40"]["return_pct"], 5.0)


if __name__ == "__main__":
    unittest.main()
