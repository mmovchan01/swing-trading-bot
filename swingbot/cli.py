"""CLI: `demo` (синтетика, офлайн) и `run` (локальные или stooq-данные)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from swingbot.data import DataQualityError, load_prices
from swingbot.data_sources import DEFAULT_TICKERS, fetch_stooq, make_synthetic
from swingbot.pipeline import PipelineConfig, run_research


def _positive_float(value: str) -> float:
    x = float(value)
    if x < 0:
        raise argparse.ArgumentTypeError("значение должно быть ≥ 0")
    return x


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="swingbot",
        description="Research-пайплайн свинг-стратегии на US ETF (см. docs/spec/swing-v0).",
    )
    sub = p.add_subparsers(dest="command", required=True)

    def _common(sp):
        sp.add_argument("--out", default="reports/run", help="куда писать отчёт")
        sp.add_argument("--model", choices=["ridge", "hgb"], default="ridge")
        sp.add_argument("--cost-bps", type=_positive_float, default=10.0)
        sp.add_argument("--train-years", type=int, default=3)
        sp.add_argument("--test-months", type=int, default=6)
        sp.add_argument("--horizon", type=int, default=10)
        sp.add_argument("--rebalance-every", type=int, default=5)
        sp.add_argument("--n-trials", type=int, default=8)
        sp.add_argument("--fast", action="store_true", help="меньше итераций/только ridge")

    demo = sub.add_parser("demo", help="прогон на синтетике без сети")
    demo.add_argument("--years", type=int, default=8)
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--tickers", default=",".join(DEFAULT_TICKERS))
    _common(demo)

    run = sub.add_parser("run", help="прогон на данных")
    run.add_argument("--data-dir", default=None, help="папка с CSV (приоритетнее провайдера)")
    run.add_argument("--provider", choices=["stooq"], default="stooq")
    run.add_argument("--tickers", default=",".join(DEFAULT_TICKERS))
    run.add_argument("--cache-dir", default="data/raw")
    run.add_argument("--refresh", action="store_true")
    _common(run)
    return p


def _cfg(args, universe: list[str]) -> PipelineConfig:
    return PipelineConfig(
        model=args.model,
        horizon=args.horizon,
        train_years=args.train_years,
        test_months=args.test_months,
        n_long=3,
        n_short=3,
        rebalance_every=args.rebalance_every,
        cost_bps=args.cost_bps,
        seed=42,
        n_trials=args.n_trials,
        fast=args.fast,
        universe=universe,
    )


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    try:
        if args.command == "demo":
            tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
            prices = make_synthetic(tickers, years=args.years, seed=args.seed)
            cfg = _cfg(args, tickers)
            result = run_research(prices, args.out, cfg, title="Swing-стратегия v0 (demo, синтетика)")
            _print_summary(result)
            print(f"Отчёт: {Path(args.out) / 'report.md'}")
            return 0

        if args.command == "run":
            if args.data_dir:
                prices = load_prices(args.data_dir, on_invalid="drop")
            else:
                tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
                prices = fetch_stooq(tickers, cache_dir=args.cache_dir, refresh=args.refresh)
            universe = sorted(prices["ticker"].unique())
            cfg = _cfg(args, universe)
            result = run_research(prices, args.out, cfg, title="Swing-стратегия v0")
            _print_summary(result)
            print(f"Отчёт: {Path(args.out) / 'report.md'}")
            return 0
    except (DataQualityError, RuntimeError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 2
    return 1


def _print_summary(result: dict) -> None:
    stats = result["stats"]
    print(
        f"Sharpe={stats['sharpe']:.2f}  CAGR={stats['cagr'] * 100:.1f}%  "
        f"MaxDD={stats['max_dd'] * 100:.1f}%  DSR={stats['dsr']:.3f}"
    )


if __name__ == "__main__":
    raise SystemExit(main())
