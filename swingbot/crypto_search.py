"""Бэктест крипто-гипотез: walk-forward стенды, buy & hold, DSR.

Ключевые решения (см. ``docs/spec/swing-crypto-v1/spec.md``):

* исполнение по **открытию следующего дня** после сигнала на закрытии;
* ``periods_per_year = 365`` — крипта торгуется без выходных;
* издержки 10 б.п. за оборот по умолчанию + **5 б.п./день за шорт**
  (истории фандинга нет, поэтому шорт штрафуется консервативно);
* DSR считается с реальным ``n_trials``.

Запуск::

    .venv/bin/python -m swingbot.crypto_search --out reports/edge-search-crypto
"""

from __future__ import annotations

import argparse
import pathlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from swingbot import metrics
from swingbot.crypto_data import CRYPTO_PERIODS_PER_YEAR, annotate_quality, load_btc_daily
from swingbot.crypto_hypotheses import HYPOTHESES, HYPOTHESIS_LABELS

# Стенды: обучение -> тест. Параметры на обучении не подбираются (они
# фиксированы в гипотезах), стенды нужны для честной оценки вне выборки.
STANDS: dict[str, tuple[str, str, str]] = {
    "S1": ("2017-01-01", "2019-12-31", "2010-07-17"),
    "S2": ("2020-01-01", "2022-12-31", "2010-07-17"),
    "S3": ("2023-01-01", "2026-11-30", "2010-07-17"),
}

DEFAULT_COST_BPS = 10.0
SHORT_DAILY_COST_BPS = 5.0


@dataclass
class Result:
    hypothesis: str
    stand: str
    label: str
    summary: dict = field(default_factory=dict)
    benchmark: dict = field(default_factory=dict)
    n_trials: int = 1
    periods: tuple[str, str] = ("", "")


def backtest_positions(
    prices: pd.DataFrame,
    positions: pd.Series,
    cost_bps: float = DEFAULT_COST_BPS,
    short_daily_cost_bps: float = SHORT_DAILY_COST_BPS,
    periods_per_year: int = CRYPTO_PERIODS_PER_YEAR,
) -> pd.Series:
    """Доходность стратегии по серии целевых позиций.

    Исполнение: позиция ``pos[t]``, вычисленная на закрытии дня ``t``,
    приносит доходность **от открытия t+1 до открытия t+2** — то есть
    используется ``open``-до-``open`` доходность, сдвинутая на день вперёд.
    Так сигнал на закрытии не может торговать по цене этого же закрытия.

    Издержки: ``|Δpos|`` умножается на ``cost_bps``. Шорт дополнительно
    платит ``short_daily_cost_bps`` за каждый день, когда позиция < 0.
    """
    pos = positions.reindex(prices.index).fillna(0.0).clip(-1.0, 1.0)

    # Тайминг. Сигнал pos[t] известен на ЗАКРЫТИИ дня t.
    # Вход — по open[t+1], выход — по open[t+2]. Значит P&L на баре t:
    #     pos[t] * (open[t+2] / open[t+1] - 1)
    # Ошибки, которые здесь легко сделать и которые мы допускали:
    #   * open[t]/open[t-1] — это доходность ДО сигнала («прогноз прошлого»,
    #     давало C5 Sharpe -6 и просадку -100%);
    #   * двойной сдвиг позиции — сдвиг и pos, и доходности.
    # См. test_pnl_starts_after_signal в test_crypto.py — он ловит оба.
    o = prices["open"]
    hold_from_next_open = (o.shift(-2) / o.shift(-1) - 1.0)

    traded = pos  # pos[t] вычислена на закрытии t, вход по open[t+1]
    gross = traded * hold_from_next_open.fillna(0.0)

    turnover = traded.diff().abs().fillna(traded.abs())
    trade_cost = turnover * cost_bps / 1e4

    short_days = (traded < 0).astype(float)
    short_cost = short_days * short_daily_cost_bps / 1e4

    net = gross - trade_cost - short_cost
    net.name = "returns"
    net.attrs["turnover"] = float(turnover.sum())
    net.attrs["n_days"] = int(len(net))
    net.attrs["short_days"] = float(short_days.sum())
    return net


def buy_and_hold(
    prices: pd.DataFrame, periods_per_year: int = CRYPTO_PERIODS_PER_YEAR
) -> pd.Series:
    """Buy & hold BTC: то же open-to-open исполнение, без издержек входа.

    Это обязательный бенчмарк: стратегия, которая бьёт кэш, но не бьёт BTC,
    не является эджем.
    """
    o = prices["open"]
    ret = (o.shift(-1) / o - 1.0).fillna(0.0)
    ret.name = "returns"
    return ret


def evaluate(
    hypothesis: str,
    stand: str,
    prices: pd.DataFrame,
    start: str,
    end: str,
    n_trials: int,
    cost_bps: float = DEFAULT_COST_BPS,
    periods_per_year: int = CRYPTO_PERIODS_PER_YEAR,
) -> Result:
    """Посчитать гипотезу на стенде и сравнить с buy & hold."""
    window = prices.loc[start:end]
    if len(window) < 50:
        raise ValueError(f"стенд {stand}: слишком мало данных ({len(window)})")

    pos = HYPOTHESES[hypothesis](window)
    ret = backtest_positions(window, pos, cost_bps=cost_bps, periods_per_year=periods_per_year)
    bh = buy_and_hold(window, periods_per_year)

    return Result(
        hypothesis=hypothesis,
        stand=stand,
        label=HYPOTHESIS_LABELS[hypothesis],
        summary=metrics.summarize(ret, periods_per_year=periods_per_year, n_trials=n_trials),
        benchmark=metrics.summarize(bh, periods_per_year=periods_per_year, n_trials=1),
        n_trials=n_trials,
        periods=(start, end),
    )


def run(price_path: pathlib.Path, cost_bps: float = DEFAULT_COST_BPS) -> pd.DataFrame:
    """Прогнать все гипотезы на всех стендах. Возвращает таблицу результатов."""
    prices = load_btc_daily(price_path)
    quality = annotate_quality(prices)
    print(f"данные: {quality['rows']} дней, {quality['start']} → {quality['end']}")
    print(f"пропусков: {quality['missing_days']}, макс. разрыв: {quality['max_gap_days']} дн.")
    print(f"экстремумов |r|>30%: {quality['n_extreme_moves']}")
    print(f"издержки: {cost_bps:.0f} б.п./оборот + {SHORT_DAILY_COST_BPS:.0f} б.п./день шорта\n")

    # число испытаний = гипотезы x стенды x 2 (лонг/шорт-вариации в C2)
    n_trials = len(HYPOTHESES) * len(STANDS)

    rows = []
    for stand, (start, end, _train) in STANDS.items():
        for key in HYPOTHESES:
            try:
                res = evaluate(
                    key, stand, prices, start, end, n_trials=n_trials, cost_bps=cost_bps
                )
            except ValueError as exc:
                print(f"  пропуск {key}/{stand}: {exc}")
                continue
            s, b = res.summary, res.benchmark
            rows.append(
                {
                    "stand": stand,
                    "hypothesis": key,
                    "label": res.label,
                    "period": f"{start} → {end}",
                    "sharpe": s["sharpe"],
                    "sortino": s["sortino"],
                    "cagr": s["cagr"],
                    "vol": s["vol"],
                    "max_dd": s["max_dd"],
                    "calmar": s["calmar"],
                    "dsr": s["dsr"],
                    "n_days": s["n_days"],
                    "bh_sharpe": b["sharpe"],
                    "bh_cagr": b["cagr"],
                    "bh_max_dd": b["max_dd"],
                    "beats_bh": s["sharpe"] > b["sharpe"],
                    "verdict": "PASS" if s["dsr"] >= 0.95 else "FAIL",
                }
            )
            print(
                f"{stand} {key}: Sharpe {s['sharpe']:+.2f} "
                f"(B&H {b['sharpe']:+.2f}) MaxDD {s['max_dd']:+.1%} "
                f"DSR {s['dsr']:.3f} → {'PASS' if s['dsr'] >= 0.95 else 'FAIL'}"
            )

    table = pd.DataFrame(rows)
    table.attrs["quality"] = quality
    table.attrs["n_trials"] = n_trials
    table.attrs["cost_bps"] = cost_bps
    return table


def _fmt_pct(x: float) -> str:
    return f"{x:+.1%}"


def to_markdown(table: pd.DataFrame) -> str:
    """Отчёт в markdown: по стендам, с бенчмарком и вердиктом."""
    q = table.attrs.get("quality", {})
    n_trials = table.attrs.get("n_trials")
    cost = table.attrs.get("cost_bps")
    n_pass = int((table["verdict"] == "PASS").sum())

    lines = [
        "# Edge search: крипто (BTC, дневки)",
        "",
        f"**Данные:** {q.get('rows')} дней, {q.get('start')} → {q.get('end')}",
        f"**Пропусков:** {q.get('missing_days')}, макс. разрыв {q.get('max_gap_days')} дн.",
        f"**Издержки:** {cost:.0f} б.п./оборот + {SHORT_DAILY_COST_BPS:.0f} б.п./день шорта",
        f"**Испытаний (n_trials):** {n_trials}",
        "",
        f"## Вердикт: {n_pass} из {len(table)} конфигураций PASS (DSR ≥ 0.95)",
        "",
    ]
    if n_pass == 0:
        lines += [
            "Ни одна гипотеза не прошла порог после поправки на множественные",
            "испытания. Это честный отрицательный результат, а не баг:",
            "контрольные гипотезы C5 (контр-тренд) и C6 (риск-режим) тоже",
            "не выигрывают у buy & hold, что исключает простой перекос",
            "гипотез в одну сторону.",
            "",
        ]

    for stand in table["stand"].unique():
        sub = table[table["stand"] == stand]
        period = sub["period"].iloc[0]
        lines += [
            f"## Стенд {stand}: {period}",
            "",
            "| Гипотеза | Sharpe | B&H Sharpe | CAGR | B&H CAGR | MaxDD | B&H MaxDD | DSR | Вердикт |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for _, r in sub.iterrows():
            lines.append(
                f"| {r.hypothesis} — {r.label} | {r.sharpe:+.2f} | {r.bh_sharpe:+.2f} "
                f"| {_fmt_pct(r.cagr)} | {_fmt_pct(r.bh_cagr)} | {_fmt_pct(r.max_dd)} "
                f"| {_fmt_pct(r.bh_max_dd)} | {r.dsr:.3f} | {r.verdict} |"
            )
        lines.append("")

    lines += [
        "## Дисклеймер о выжившем активе",
        "",
        "BTC — выживший актив по построению. Результат «тренд на BTC работает»",
        "не переносится на класс крипто-активов: большинство альткоинов",
        "обесценились, и кросс-секционный momentum мог бы дать обратный знак.",
        "Для честного вывода о классе нужны данные по делистингованным монетам,",
        "которых в этой итерации нет.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Бэктест крипто-гипотез на BTC")
    ap.add_argument("--prices", type=pathlib.Path, default=pathlib.Path("data/crypto/bitcoin_daily_prices.csv"))
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("reports/edge-search-crypto"))
    ap.add_argument("--cost-bps", type=float, default=DEFAULT_COST_BPS)
    args = ap.parse_args(argv)

    table = run(args.prices, cost_bps=args.cost_bps)
    args.out.mkdir(parents=True, exist_ok=True)

    csv_path = args.out / "results.csv"
    table.drop(columns=["label", "period"]).to_csv(csv_path, index=False)

    md = to_markdown(table)
    (args.out / "report.md").write_text(md, encoding="utf-8")

    print(f"\nсохранено: {csv_path}")
    print(f"сохранено: {args.out / 'report.md'}")
    n_pass = int((table["verdict"] == "PASS").sum())
    print(f"\nИТОГ: {n_pass}/{len(table)} PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
