"""Отчёт: Markdown с таблицами метрик и кривой капитала."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


def _fmt_pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _fmt(x: float, digits: int = 2) -> str:
    if x is None:
        return "—"
    return f"{x:.{digits}f}"


def _verdict(stats: dict, spy_stats: dict) -> str:
    dsr = stats.get("dsr", 0.0)
    sharpe_value = stats.get("sharpe", 0.0)
    if dsr >= 0.95:
        return (
            f"**Edge подтверждён статистически**: DSR = {dsr:.3f} ≥ 0.95. "
            f"Стратегия переживает поправку на множественные испытания, "
            f"но это не гарантия будущей доходности."
        )
    if dsr >= 0.8:
        return (
            f"**Edge вероятен, но не подтверждён**: DSR = {dsr:.3f}. Sharpe = "
            f"{sharpe_value:.2f} против {spy_stats.get('sharpe', 0.0):.2f} у SPY. "
            f"Нужен out-of-sample период или больше данных."
        )
    return (
        f"**Edge не подтверждён**: DSR = {dsr:.3f} < 0.95. Результат можно "
        f"объяснить случайностью или подгонкой. В отчёт не встроены никакие "
        f"подкрутки — так и должно быть, если сигнала нет."
    )


def render_markdown(
    stats: dict,
    benchmark_stats: dict,
    curves: pd.DataFrame,
    config: dict,
    folds: list[dict],
    title: str = "Swing-стратегия v0",
) -> str:
    spy = benchmark_stats.get("spy", {})
    ew = benchmark_stats.get("ew", {})
    dsr = stats.get("dsr", 0.0)

    lines = [f"# {title}", "", "## Итог", "", _verdict(stats, spy), ""]

    beat_spy = stats.get("sharpe", 0.0) > spy.get("sharpe", 0.0)
    beat_ew = stats.get("sharpe", 0.0) > ew.get("sharpe", 0.0)
    lines += [
        f"- Sharpe vs SPY: **{'лучше' if beat_spy else 'хуже'}**",
        f"- Sharpe vs равновесный портфель: **{'лучше' if beat_ew else 'хуже'}**",
        "",
        "## Метрики",
        "",
        "| Метрика | Стратегия (net) | SPY buy&hold | Равновесный портфель |",
        "| --- | ---: | ---: | ---: |",
        f"| CAGR | {_fmt_pct(stats.get('cagr', 0))} | {_fmt_pct(spy.get('cagr', 0))} | {_fmt_pct(ew.get('cagr', 0))} |",
        f"| Волатильность | {_fmt_pct(stats.get('vol', 0))} | {_fmt_pct(spy.get('vol', 0))} | {_fmt_pct(ew.get('vol', 0))} |",
        f"| Sharpe | {_fmt(stats.get('sharpe', 0))} | {_fmt(spy.get('sharpe', 0))} | {_fmt(ew.get('sharpe', 0))} |",
        f"| Sortino | {_fmt(stats.get('sortino', 0))} | {_fmt(spy.get('sortino', 0))} | {_fmt(ew.get('sortino', 0))} |",
        f"| Max DD | {_fmt_pct(stats.get('max_dd', 0))} | {_fmt_pct(spy.get('max_dd', 0))} | {_fmt_pct(ew.get('max_dd', 0))} |",
        f"| Calmar | {_fmt(stats.get('calmar', 0))} | {_fmt(spy.get('calmar', 0))} | {_fmt(ew.get('calmar', 0))} |",
        f"| Hit rate | {_fmt_pct(stats.get('hit_rate', 0))} | {_fmt_pct(spy.get('hit_rate', 0))} | {_fmt_pct(ew.get('hit_rate', 0))} |",
        "",
        f"**Deflated Sharpe Ratio: {dsr:.3f}** (порог 0.95, испытаний: {config.get('n_trials', 8)})",
        "",
        "## Бенчмарки",
        "",
        f"Обе стратегии сравнения считаются net-of-costs с теми же "
        f"{config.get('cost_bps', 10.0):.0f} б.п. на сделку.",
        "",
        "## Walk-forward",
        "",
    ]
    if folds:
        lines += [
            "| Фолд | Train | Test | Sharpe (test) |",
            "| ---: | --- | --- | ---: |",
        ]
        for f in folds:
            lines.append(
                f"| {f.get('fold')} | {f.get('train')} | {f.get('test')} | {_fmt(f.get('sharpe', 0), 3)} |"
            )
    else:
        lines.append("Фолды не построены (мало данных).")
    lines += [
        "",
        "## Конфигурация",
        "",
        "```yaml",
        *[f"{k}: {v}" for k, v in config.items()],
        "```",
        "",
        "## Ограничения",
        "",
        "- Прошлая доходность не гарантирует будущую; результаты на истории — "
        "гипотеза, а не обещание.",
        "- Издержки заданы константой (комиссия + спред + проскальзывание); на "
        "реальном брокере они зависят от ликвидности и объёма.",
        "- Универсум мал для кросс-секционной модели; на многих ETF сигнал может "
        "быть шумом.",
        "- Нет учёта налогов, дивидендов и валютной переоценки.",
        "- Look-ahead исключён по построению (исполнение на следующем баре), но "
        "survivorship-bias универсума возможен, если он задан текущим списком.",
        "",
    ]
    return "\n".join(lines)


def plot_equity(curves: pd.DataFrame, path: Path, stats: dict) -> None:
    fig, ax = plt.subplots(figsize=(10, 5), dpi=140)
    colors = {"strategy": "#0f766e", "spy": "#64748b", "ew": "#94a3b8"}
    labels = {
        "strategy": f"Стратегия (Sharpe {stats.get('sharpe', 0):.2f})",
        "spy": "SPY buy&hold",
        "ew": "Равновесный портфель",
    }
    for column in ("spy", "ew", "strategy"):
        if column in curves:
            ax.plot(curves["date"], curves[column], label=labels[column],
                    color=colors[column], linewidth=1.6 if column == "strategy" else 1.1)
    ax.set_yscale("log")
    ax.set_title("Кривая капитала (log scale), net-of-costs")
    ax.set_ylabel("Капитал, старт = 1")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_report(
    out_dir: Path,
    stats: dict,
    benchmark_stats: dict,
    curves: pd.DataFrame,
    config: dict,
    folds: list[dict],
    title: str = "Swing-стратегия v0",
) -> str:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    markdown = render_markdown(stats, benchmark_stats, curves, config, folds, title)
    (out_dir / "report.md").write_text(markdown, encoding="utf-8")
    if not curves.empty:
        plot_equity(curves, out_dir / "equity.png", stats)
    curves.to_csv(out_dir / "equity.csv", index=False)
    return markdown
