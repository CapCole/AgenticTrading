"""Build the data files behind the JSE Lab Results tracker from the paper-trading ledgers.

Writes paper/dashboard/{weekly,daily,trades,shares}.json. Run after paper.py, which
refreshes the price cache this reads.

Usage:
  python paper_dashboard.py --sent 2026-12-01 --subject "JSE paper trading — week 3 (2026-11-30)"
  python paper_dashboard.py                  (rebuild only; no email-log entry)

--sent/--subject record the email for the latest close in paper/email_log.json.
"""
import argparse
import json

import pandas as pd

from config import BENCHMARK, DEFAULT_UNIVERSE
from paper import HISTORY_START, PAPER_DIR

NAMES = {"momentum": "momentum", "stx40": "stx40", "equal_weight": "equal"}
OUT_DIR = PAPER_DIR / "dashboard"
EMAIL_LOG = PAPER_DIR / "email_log.json"
MATCH_TOLERANCE_R = 1.0  # rebuilt daily value must equal the ledger's to the rand


def _pct(x: float) -> float:
    return round(x * 100, 2)


def build_weekly(ledgers: dict, email_log: dict) -> list:
    """One row per run: value, return, gap to STX40, cumulative trades and costs, email sent."""
    rows = []
    for i, bench in enumerate(ledgers["stx40"]["history"]):
        date = bench["date"]
        b_ret = bench["equity"] / ledgers["stx40"]["capital"] - 1
        row = {"week": i, "close_date": date}
        for key, name in NAMES.items():
            led = ledgers.get(key)
            if led is None:
                continue
            eq = led["history"][i]["equity"]
            ret = eq / led["capital"] - 1
            done = [t for t in led["trades"] if t["date"] <= date]
            row.update({f"{name}_equity": round(eq, 2), f"{name}_return_pct": _pct(ret),
                        f"{name}_vs_stx40_pts": _pct(ret - b_ret), f"{name}_trades": len(done),
                        f"{name}_costs": round(sum(t["cost"] for t in done), 2)})
        entry = email_log.get(date, {})
        row.update({"email_sent": entry.get("sent"), "email_subject": entry.get("subject"),
                    "note": entry.get("note", "")})
        rows.append(row)
    return rows


def build_trades(ledger: dict) -> list:
    return [{"id": f"{t['date']}-{t['ticker']}", "date": t["date"], "share": t["ticker"].replace(".JO", ""),
             "side": "buy" if t["value"] > 0 else "sell", "value_r": round(abs(t["value"]), 2),
             "cost_r": t["cost"]} for t in ledger["trades"]]


def build_daily(ledgers: dict, opens: pd.DataFrame, closes: pd.DataFrame) -> list:
    """Each portfolio's value at every close, replaying its trades at that day's open."""
    series = {}
    for key, led in ledgers.items():
        cash, held, vals = led["capital"], {}, []
        for day in closes.index:
            for t in (t for t in led["trades"] if t["date"] == str(day.date())):
                held[t["ticker"]] = held.get(t["ticker"], 0.0) + t["value"] / opens.loc[day, t["ticker"]]
                cash -= t["value"] + t["cost"]
            vals.append(round(cash + sum(q * closes.loc[day, k] for k, q in held.items()), 2))
        series[NAMES.get(key, key)] = vals
    return [{"date": str(day.date()), **{n: v[i] for n, v in series.items()}}
            for i, day in enumerate(closes.index)]


def build_shares(closes: pd.DataFrame, momentum: dict) -> list:
    held = set(momentum["shares"])
    target = set((momentum.get("pending") or {}).get("weights", {}))
    ret = closes.iloc[-1] / closes.iloc[0] - 1
    return [{"share": t.replace(".JO", ""), "return_pct": _pct(r), "momentum_holds": t in held,
             "momentum_next_target": t in target} for t, r in ret.sort_values().items()]


def _check_daily(daily: list, ledgers: dict, email_log: dict) -> None:
    """Fail loudly if the replay disagrees with a recorded weekly value not flagged as stale."""
    by_date = {row["date"]: row for row in daily}
    for key, led in ledgers.items():
        for h in led["history"]:
            if email_log.get(h["date"], {}).get("stale_prices"):
                continue
            got = by_date.get(h["date"], {}).get(NAMES[key])
            if got is None or abs(got - h["equity"]) > MATCH_TOLERANCE_R:
                raise RuntimeError(f"{key} on {h['date']}: replay R{got} vs ledger R{h['equity']}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sent", help="date the weekly email was sent (YYYY-MM-DD)")
    p.add_argument("--subject", help="subject line of that email")
    p.add_argument("--note", default="", help="optional note, e.g. why the run was late")
    a = p.parse_args()
    if bool(a.sent) != bool(a.subject):
        p.error("--sent and --subject go together")

    from data import load_prices
    ledgers = {k: json.loads((PAPER_DIR / f"{k}.json").read_text()) for k in NAMES}
    start = ledgers["stx40"]["start"]
    last = ledgers["stx40"]["history"][-1]["date"]

    log = json.loads(EMAIL_LOG.read_text()) if EMAIL_LOG.exists() else {}
    if a.sent:
        log = {**log, last: {**log.get(last, {}), "sent": a.sent, "subject": a.subject, "note": a.note}}
        EMAIL_LOG.write_text(json.dumps(log, indent=2, ensure_ascii=False))

    opens, closes = load_prices(list(DEFAULT_UNIVERSE) + [BENCHMARK], HISTORY_START)
    opens, closes = opens.loc[start:last], closes.loc[start:last]
    daily = build_daily(ledgers, opens, closes)
    _check_daily(daily, ledgers, log)

    OUT_DIR.mkdir(exist_ok=True)
    files = {"weekly": build_weekly(ledgers, log), "daily": daily,
             "trades": build_trades(ledgers["momentum"]), "shares": build_shares(closes, ledgers["momentum"])}
    for name, rows in files.items():
        (OUT_DIR / f"{name}.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    print(f"Wrote {', '.join(files)} to {OUT_DIR} (latest close {last}).")


if __name__ == "__main__":
    main()
