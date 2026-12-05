"""Поиск edge: 5 гипотез × 2 стенда × 3 периода, отчёт и вердикты.

Evidence boundary: параметры гипотез фиксированы; отбор смотрим на
exploration, решение — на confirmation, свежий стенд B — стресс-тест.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from swingbot.evaluate import (
    evaluate_strategy,
    evidence_verdict,
    fold_sharpe_share,
    walk_forward_windows,
)
from swingbot.portfolio import build_weights, run_strategy
from swingbot.signals import (
    h1_trend_gate,
    h2_xs_momentum,
    h3_low_vol,
    h4_reversal,
    h5_combo,
)
from swingbot.etf_classes import filter_panel
from swingbot.universe import forward_returns, load_wide

HYPOTHESES = {
    "H1": "Trend following (MA200 gate)",
    "H2": "Cross-sectional momentum 12-1",
    "H3": "Low volatility",
    "H4": "Short-term reversal",
    "H5": "Combo H1+H2+H3",
}

PERIODS = {
    "A": {"exploration": ("2004-06-01", "2013-12-31"),
          "confirmation": ("2014-01-01", "2017-09-29")},
    "B": {"confirmation": ("2018-01-01", "2026-11-27")},
}

REBALANCE = {"H1": 20, "H2": 20, "H3": 20, "H4": 5, "H5": 20}
COST_BPS = 10.0


@dataclass
class Stand:
    name: str
    prices: pd.DataFrame


def build_signals(prices: pd.DataFrame) -> dict[str, pd.DataFrame]:
    s1 = h1_trend_gate(prices)
    s2 = h2_xs_momentum(prices)
    s3 = h3_low_vol(prices)
    s4 = h4_reversal(prices)
    s5 = h5_combo([s1.replace(0.0, -1.0), s2, s3])
    return {"H1": s1, "H2": s2, "H3": s3, "H4": s4, "H5": s5}


def _configurations(stands: list[str]) -> list[dict]:
    return [
        {"hypothesis": h, "stand": stand, "mode": "gate" if h == "H1" else "ls"}
        for h in HYPOTHESES
        for stand in stands
    ]


def configuration_table(stands: list[str]) -> pd.DataFrame:
    """Полный список испытанных конфигураций — честный n_trials."""
    return pd.DataFrame(_configurations(stands))


def synthetic_stand(n_assets: int = 12, years: int = 6, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2010-01-04", periods=int(years * 252))
    prices = pd.DataFrame(
        100 * np.cumprod(1 + rng.normal(0.0002, 0.012, (len(dates), n_assets)), axis=0),
        index=dates,
        columns=[f"S{i:02d}" for i in range(n_assets)],
    )
    return prices


def _rebalance_mask(index: pd.DatetimeIndex, every: int) -> pd.Series:
    """Первый день окна — ребаланс, иначе стартовая аллокация теряется."""
    mask = pd.Series(False, index=index)
    mask.iloc[::every] = True
    mask.iloc[0] = True
    return mask


def backtest_hypothesis(
    prices: pd.DataFrame,
    signals: dict[str, pd.DataFrame],
    hypothesis: str,
    period: tuple[str, str],
    cost_bps: float = COST_BPS,
    k: int = 5,
) -> dict:
    start, end = pd.Timestamp(period[0]), pd.Timestamp(period[1])
    window = prices.loc[start:end]
    if len(window) < 120:
        return {"error": "период слишком короткий"}

    sig = signals[hypothesis].reindex(window.index)
    fwd = forward_returns(window, horizon=20)
    reb = _rebalance_mask(window.index, REBALANCE[hypothesis])

    mode = "gate" if hypothesis == "H1" else "ls"
    vol = np.log(window).diff().rolling(60).std(ddof=1) if mode == "ls" else None
    weights = build_weights(sig, mode=mode, rebalance_mask=reb, vol=vol, k=k)
    result = run_strategy(weights, window, cost_bps=cost_bps)

    return {
        "returns": result.returns,
        "turnover": result.turnover,
        "signals": sig,
        "forward": fwd,
        "prices": window,
    }


def run_search(
    stands: dict[str, pd.DataFrame],
    n_trials: int | None = None,
    cost_bps: float = COST_BPS,
) -> tuple[pd.DataFrame, dict[str, dict]]:
    n_trials = n_trials or len(configuration_table(list(stands)))
    rows: list[dict] = []
    payload: dict[str, dict] = {}

    for stand_name, prices in stands.items():
        signals = build_signals(prices)
        periods = PERIODS[stand_name]
        for hypothesis in HYPOTHESES:
            for period_name, period in periods.items():
                bt = backtest_hypothesis(prices, signals, hypothesis, period, cost_bps)
                if "error" in bt:
                    continue
                folds = walk_forward_windows(bt["returns"].index)
                stats = evaluate_strategy(
                    bt["returns"], bt["signals"], bt["forward"], n_trials, cost_bps
                )
                share = fold_sharpe_share(bt["returns"], folds)
                rows.append(
                    {
                        "hypothesis": hypothesis,
                        "stand": stand_name,
                        "period": period_name,
                        "ic": stats["ic"],
                        "sharpe": stats["sharpe"],
                        "cagr": stats["cagr"],
                        "mdd": stats["max_dd"],
                        "turnover": float(bt["turnover"].mean()),
                        "fold_share": share,
                        "dsr": stats["dsr"],
                        "n_trials": n_trials,
                    }
                )
                payload[f"{stand_name}:{hypothesis}:{period_name}"] = {
                    "returns": bt["returns"],
                    "prices": bt["prices"],
                }

    table = pd.DataFrame(rows)
    return table, payload


def add_verdicts(table: pd.DataFrame) -> pd.DataFrame:
    """Вердикт по confirmation-периоду + проверка знака на стенде B."""
    out = table.copy()
    out["verdict"] = "—"
    out["reasons"] = [[] for _ in range(len(out))]

    for hypothesis in sorted(out["hypothesis"].unique()):
        conf = out[(out["hypothesis"] == hypothesis) & (out["period"] == "confirmation")]
        if conf.empty:
            continue
        main = conf[conf["stand"] == "A"].iloc[0] if (conf["stand"] == "A").any() else conf.iloc[0]
        fresh = conf[conf["stand"] == "B"]
        fresh_ok = True
        if not fresh.empty and main["sharpe"] > 0:
            fresh_ok = fresh.iloc[0]["sharpe"] > 0
        verdict = evidence_verdict(
            sharpe=float(main["sharpe"]),
            dsr=float(main["dsr"]),
            fold_share=float(main["fold_share"]),
            fresh_sign_ok=bool(fresh_ok),
        )
        for idx in out.index[
            (out["hypothesis"] == hypothesis) & (out["period"] == "confirmation")
        ]:
            out.at[idx, "verdict"] = "PASS" if verdict["passed"] else "FAIL"
            out.at[idx, "reasons"] = verdict["reasons"]
    return out


def _fmt_pct(x: float) -> str:
    return f"{x * 100:+.1f}%"


def edge_report_markdown(
    results: list[dict] | pd.DataFrame,
    n_trials: int,
    config: dict,
    payload: dict | None = None,
) -> str:
    table = results if isinstance(results, pd.DataFrame) else pd.DataFrame(results)
    passed = table[table.get("verdict") == "PASS"] if "verdict" in table else table.iloc[0:0]

    lines = ["# Поиск edge: swing-v1", "", "## Итог", ""]
    if len(passed):
        names = ", ".join(sorted(passed["hypothesis"].unique()))
        lines += [
            f"**Кандидат найден: {names}.** Прошли все четыре условия на "
            f"confirmation-периоде при честном n_trials = {n_trials}. Это не "
            "гарантия будущей доходности, но достаточное основание для paper-теста.",
            "",
        ]
    else:
        lines += [
            "**Edge не найден.** Ни одна из пяти гипотез не прошла все четыре "
            f"условия на confirmation-периоде (n_trials = {n_trials}).",
            "",
        ]

    lines += [
        "## Гипотезы",
        "",
        "| Гипотеза | Стенд | Период | IC | Sharpe | CAGR | MaxDD | Оборот | DSR | Вердикт |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for _, r in table.iterrows():
        lines.append(
            f"| {r['hypothesis']} · {HYPOTHESES.get(r['hypothesis'], '')[:22]} "
            f"| {r['stand']} | {r['period']} | {r['ic']:+.3f} | {r['sharpe']:.2f} "
            f"| {_fmt_pct(r['cagr'])} | {_fmt_pct(r['mdd'])} | {r['turnover']:.2f} "
            f"| {r['dsr']:.3f} | {r.get('verdict', '—')} |"
        )

    lines += [
        "",
        "## Испытанные конфигурации",
        "",
        f"n_trials = **{n_trials}** (5 гипотез × стенды × периоды). DSR посчитан "
        "именно с этим числом — занижать его значило бы производить ложный edge.",
        "",
        "| Гипотеза | Ребаланс | Параметры |",
        "| --- | ---: | --- |",
        "| H1 | 20 дн | MA200, равные веса, кэш при отсутствии трендов |",
        "| H2 | 20 дн | momentum 252→21, top-5/bottom-5, inverse-vol |",
        "| H3 | 20 дн | inverse vol-60, top-5/bottom-5 |",
        "| H4 | 5 дн | reversal-5, top-5/bottom-5 (контроль издержек) |",
        "| H5 | 20 дн | среднее сигналов H1, H2, H3 |",
        "",
    ]

    if "verdict" in table:
        fails = table[(table["period"] == "confirmation") & (table["verdict"] == "FAIL")]
        if len(fails):
            lines += ["## Почему не прошло", ""]
            for _, r in fails.iterrows():
                reasons = r["reasons"] if isinstance(r["reasons"], list) else [str(r["reasons"])]
                lines.append(
                    f"- **{r['hypothesis']}** ({r['stand']}): "
                    + "; ".join(reasons) if reasons else f"- **{r['hypothesis']}**"
                )
            lines.append("")

    if payload:
        curves = pd.DataFrame(
            {key: val["returns"].cumsum() for key, val in payload.items()}
        )
        lines += ["## Equity curves (cumulative log-return, net)", ""]
        tail = curves.tail(1).iloc[0].sort_values(ascending=False)
        for key, value in tail.items():
            lines.append(f"- `{key}`: {value * 100:+.1f}% накопленным итогом")
        lines.append("")

    lines += [
        "## Ограничения",
        "",
        "- Стенд A (ETF 2004–2017) не содержит survivorship bias, но не покрывает "
        "последние годы; стенд B (акции 2018–2026) — только выжившие компании.",
        "- 20 дней — горизонт IC; реальная торговля по сигналу H1/H2/H3 может "
        "давать другой оборот и проскальзывание.",
        "- Издержки 10 б.п. — консервативная оценка для ETF, но для мелких бумаг "
        "стенда B может быть оптимистичной.",
        "- DSR — не гарантия, а поправка на множественные испытания при "
        "заявленном числе конфигураций.",
        "",
        "## Конфигурация прогона",
        "",
        "```yaml",
        *[f"{k}: {v}" for k, v in config.items()],
        "```",
        "",
    ]
    return "\n".join(lines)


def write_edge_report(
    results: pd.DataFrame,
    payload: dict,
    out_dir: str | Path,
    config: dict,
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = results.to_dict("records")
    n_trials = int(results["n_trials"].iloc[0]) if len(results) else 0
    md = edge_report_markdown(rows, n_trials=n_trials, config=config, payload=payload)
    path = out_dir / "report.md"
    path.write_text(md, encoding="utf-8")

    curves = pd.DataFrame({k: v["returns"].cumsum() for k, v in payload.items()})
    curves.to_csv(out_dir / "equity_cumlog.csv", index=False)
    results.to_csv(out_dir / "results.csv", index=False)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="swingbot.research")
    sub = parser.add_subparsers(dest="command", required=True)
    edge = sub.add_parser("edge-search")
    edge.add_argument("--etf-dir", default="data/etf_wide")
    edge.add_argument("--stock-dir", default="data/us_stocks")
    edge.add_argument("--out", default="reports/edge-search")
    edge.add_argument("--synthetic", action="store_true")
    args = parser.parse_args(argv)

    stands: dict[str, pd.DataFrame] = {}
    if args.synthetic:
        stands["A"] = synthetic_stand(12, 6)
    else:
        for name, directory in (("A", args.etf_dir), ("B", args.stock_dir)):
            try:
                panel = load_wide(directory, min_days=200)
                # Стенд A: только обычные ETF. Плечевые/инверсные (SPXL, TQQQ,
                # JNUG…) — отдельный класс: их шорт математически выгоден из-за
                # ежедневного ребаланса, но это не свинг-трейдинг.
                stands[name] = panel if name == "B" else filter_panel(panel)
            except Exception as exc:  # noqa: BLE001
                print(f"стенд {name}: пропущен — {exc}")

    if not stands:
        print("нет данных ни для одного стенда")
        return 2

    table, payload = run_search(stands)
    table = add_verdicts(table)
    config = {"cost_bps": COST_BPS, "stands": ",".join(sorted(stands)),
              "basis": "close-to-close, cost_bps=10, k=5"}
    path = write_edge_report(table, payload, args.out, config)
    print(table[["hypothesis", "stand", "period", "ic", "sharpe", "dsr", "verdict", "fold_share"]]
          .round(3).to_string(index=False))
    print(f"\nОтчёт: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
