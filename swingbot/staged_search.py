"""Стенды C/D и прогон H1–H7 на честном PIT-универсуме.

Стенд C: 999 акций с делистингами × PIT S&P 500, 2003–2012.
Стенд D: тот же универсум + макро (VIX, ставки), 2009–2019.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from swingbot.evaluate import fold_sharpe_share, walk_forward_windows
from swingbot.filters import lowvol_with_rates, momentum_with_vix
from swingbot.macro import align_to, load_macro, rate_regime, risk_on_regime
from swingbot.metrics import deflated_sharpe, summarize
from swingbot.pit import load_components, masked_panel
from swingbot.portfolio import build_weights, run_strategy
from swingbot.search import HYPOTHESES, add_verdicts
from swingbot.signals import (
    h1_trend_gate,
    h2_xs_momentum,
    h3_low_vol,
    h4_reversal,
    h5_combo,
)
from swingbot.universe import forward_returns, load_wide

STANDS = {
    "C": {
        "label": "PIT S&P 500 без survivorship, 2003–2012",
        "periods": {"exploration": ("2003-01-02", "2009-12-31"),
                    "confirmation": ("2010-01-04", "2012-09-12")},
    },
    "D": {
        # Панель QSTK кончается 2012-09; макро доступно до 2019-02.
        # Поэтому стенд D = PIT-универсум 2009–2012 с макро-гейтами,
        # а не «2010–2019» (цен после 2012 в датасете нет).
        "label": "PIT S&P 500 + макро VIX/ставки, 2009–2012",
        "periods": {"exploration": ("2009-01-02", "2010-12-31"),
                    "confirmation": ("2011-01-03", "2012-09-12")},
    },
}

REBALANCE = {"H1": 20, "H2": 20, "H3": 20, "H4": 5, "H5": 20, "H6": 20, "H7": 20}
COST_BPS = 10.0

EXTRA_HYPOTHESES = {
    "H6": "Momentum 12-1 в risk-on (VIX ниже медианы)",
    "H7": "Low-vol при снижающихся ставках (TYX)",
}


def hypothesis_catalog() -> dict[str, str]:
    return {**HYPOTHESES, **EXTRA_HYPOTHESES}


def trial_count() -> int:
    return len(hypothesis_catalog()) * len(STANDS)


def build_stand(name: str, panel: pd.DataFrame, comp: pd.DataFrame,
                macro: dict | None) -> pd.DataFrame:
    """Собрать панель стенда: PIT-маска + (для D) проверка макро."""
    if name not in STANDS:
        raise ValueError(f"Неизвестный стенд: {name}")
    if name == "D" and not macro:
        raise ValueError("Для стенда D нужны макро-данные (VIX, ставки)")
    masked = masked_panel(panel, comp)
    return masked


def _signals_for(panel: pd.DataFrame, stand: str, macro: dict | None) -> dict[str, pd.DataFrame]:
    s1 = h1_trend_gate(panel)
    s2 = h2_xs_momentum(panel)
    s3 = h3_low_vol(panel)
    s4 = h4_reversal(panel)
    s5 = h5_combo([s1.replace(0.0, -1.0), s2, s3])
    signals = {"H1": s1, "H2": s2, "H3": s3, "H4": s4, "H5": s5}

    if macro:
        vix = macro.get("VIX")
        tyx = macro.get("TYX")
        if vix is not None:
            gate_vix = align_to(risk_on_regime(vix), panel.index)
            signals["H6"] = momentum_with_vix(s2, gate_vix)
        if tyx is not None:
            gate_rates = align_to(rate_regime(tyx), panel.index)
            signals["H7"] = lowvol_with_rates(s3, gate_rates)
    return signals


def _rebalance_mask(index: pd.DatetimeIndex, every: int) -> pd.Series:
    """Первый день окна — ребаланс; далее каждые `every` дней.

    Это важно: build_weights держит веса между датами ребаланса, и если первый
    ребаланс не на дне 0, первые `every` дней стратегия сидит в кэше, а затем
    делает полную перекладку — издержки завышаются.
    """
    mask = pd.Series(False, index=index)
    mask.iloc[::every] = True
    mask.iloc[0] = True
    return mask


def backtest_on_stand(
    panel: pd.DataFrame,
    comp: pd.DataFrame,
    stand: str,
    macro: dict | None,
    period: tuple[str, str],
    hypothesis: str,
    cost_bps: float = COST_BPS,
) -> dict:
    start, end = pd.Timestamp(period[0]), pd.Timestamp(period[1])
    window = panel.loc[start:end]
    if len(window) < 120:
        return {"error": "период слишком короткий"}

    # Сигналы считаем на PIT-маскированной панели, иначе кросс-секция включает
    # бумаги вне индекса — ровно тот survivorship, который мы устраняем.
    masked = build_stand(stand, panel, comp, macro)
    signals = _signals_for(masked, stand, macro)
    sig = signals[hypothesis].reindex(window.index)
    fwd = forward_returns(window, horizon=20)
    reb = _rebalance_mask(window.index, REBALANCE[hypothesis])

    mode = "gate" if hypothesis == "H1" else "ls"
    vol = np.log(window).diff().rolling(60).std(ddof=1) if mode == "ls" else None
    weights = build_weights(sig, mode=mode, rebalance_mask=reb, vol=vol, k=5)
    result = run_strategy(weights, window, cost_bps=cost_bps)
    return {
        "returns": result.returns,
        "turnover": result.turnover,
        "signals": sig,
        "forward": fwd,
        "prices": window,
    }


def run_staged_search(
    panel: pd.DataFrame,
    comp: pd.DataFrame,
    macro: dict | None,
    n_trials: int | None = None,
    cost_bps: float = COST_BPS,
) -> tuple[pd.DataFrame, dict]:
    from swingbot.evaluate import information_coefficient

    n_trials = n_trials or trial_count()
    rows, payload = [], {}

    for stand_name, spec in STANDS.items():
        if stand_name == "D" and not macro:
            continue
        for period_name, period in spec["periods"].items():
            for hypothesis in hypothesis_catalog():
                bt = backtest_on_stand(panel, comp, stand_name, macro, period, hypothesis,
                                       cost_bps)
                if "error" in bt:
                    continue
                folds = walk_forward_windows(bt["returns"].index)
                stats = summarize(bt["returns"].dropna(), cost_bps=cost_bps)
                rows.append(
                    {
                        "hypothesis": hypothesis,
                        "stand": stand_name,
                        "period": period_name,
                        "ic": information_coefficient(bt["signals"], bt["forward"]),
                        "sharpe": stats["sharpe"],
                        "cagr": stats["cagr"],
                        "mdd": stats["max_dd"],
                        "turnover": float(bt["turnover"].mean()),
                        "fold_share": fold_sharpe_share(bt["returns"], folds),
                        "dsr": deflated_sharpe(bt["returns"].dropna(), n_trials=n_trials),
                        "n_trials": n_trials,
                    }
                )
                payload[f"{stand_name}:{hypothesis}:{period_name}"] = bt["returns"]

    return pd.DataFrame(rows), payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="swingbot.staged_search")
    parser.add_argument("--qstk-dir", default="data/qstk")
    parser.add_argument("--components", default="data/sp500_pit/components.csv")
    parser.add_argument("--macro-dir", default="data/macro")
    parser.add_argument("--out", default="reports/edge-search-v2")
    parser.add_argument("--no-macro", action="store_true")
    args = parser.parse_args(argv)

    panel = load_wide(args.qstk_dir, min_days=200)
    comp = load_components(args.components)
    macro = None if args.no_macro else load_macro(args.macro_dir)

    print(f"панель: {panel.shape[0]} дней × {panel.shape[1]} бумаг")
    print(f"PIT-состав: {len(comp)} снимков")
    print(f"макро: {sorted(macro) if macro else 'нет'}")

    table, payload = run_staged_search(panel, comp, macro)
    table = add_verdicts(table)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "results.csv", index=False)

    cols = ["hypothesis", "stand", "period", "ic", "sharpe", "dsr", "fold_share", "verdict"]
    print(table[cols].round(3).to_string(index=False))

    from swingbot.search import edge_report_markdown

    md = edge_report_markdown(table.to_dict("records"), n_trials=int(trial_count()),
                              config={"panel": f"{panel.shape[1]} бумаг",
                                      "pit_snapshots": len(comp),
                                      "macro": ",".join(sorted(macro)) if macro else "нет"},
                              payload={k: {"returns": v} for k, v in payload.items()})
    (out / "report.md").write_text(md, encoding="utf-8")
    print(f"\nОтчёт: {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
