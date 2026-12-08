#!/usr/bin/env python3
"""Воспроизвести измерение delisting bias на QSTK.

Скачивает до N бумаг из QSTK (если ещё не скачаны), считает:
  - сколько бумаг исчезает из панели до её конца,
  - какую доходность они показывают в последние 20 торговых дней,
  - есть ли среди них банкротные суффиксы Q и как они торгуются.

Запуск:
    .venv/bin/python scripts/delisting_bias.py --n 400
Результат:
    reports/delisting-bias-qstk.csv  (в git не коммитится, см. .gitignore)
    сводка в stdout
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time
from urllib.request import Request, urlopen

import pandas as pd

REPO = "QuantSoftware/QuantSoftwareToolkit"
DIR = "QSTK/QSData/Yahoo"
PANEL_END = pd.Timestamp("2012-09-12")
DEATH_TOLERANCE = pd.Timedelta(days=20)

# Shumway (1997) JF 52(1) 327-340; Shumway & Warther (1999) JF 54(6) 2361-2379
LITERATURE = {
    "NYSE/AMEX": (0.012, 0.30),  # частота в год, средняя недостающая доходность
    "Nasdaq": (0.056, 0.55),
}


def download(n: int, out: pathlib.Path) -> int:
    """Скачать до n CSV через GitHub contents API. Возвращает число файлов."""
    out.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "swingbot"}
    req = Request(f"https://api.github.com/repos/{REPO}/contents/{DIR}", headers=headers)
    with urlopen(req, timeout=60) as r:
        items = json.load(r)
    names = [x["name"] for x in items if x["name"].endswith(".csv")][:n]
    got = 0
    for name in names:
        target = out / name.replace("$", "_")
        if target.exists() and target.stat().st_size > 100:
            got += 1
            continue
        try:
            req = Request(
                f"https://api.github.com/repos/{REPO}/contents/{DIR}/{name}",
                headers={**headers, "Accept": "application/vnd.github.raw"},
            )
            with urlopen(req, timeout=30) as r:
                txt = r.read().decode("utf-8", "replace")
            if len(txt) > 100:
                target.write_text(txt, encoding="utf-8")
                got += 1
        except Exception as exc:  # noqa: BLE001 - источник нестабилен, пропускаем
            print(f"  пропуск {name}: {exc}")
        time.sleep(0.02)
    return got


def build_frame(data_dir: pathlib.Path) -> pd.DataFrame:
    rows = []
    for path in sorted(data_dir.glob("*.csv")):
        try:
            df = pd.read_csv(path)
        except Exception:  # noqa: BLE001
            continue
        cols = {c.lower(): c for c in df.columns}
        date_col = cols.get("date", df.columns[0])
        if "close" not in cols or len(df) < 60:
            continue
        d = df[[date_col, cols["close"]]].copy()
        d.columns = ["date", "close"]
        d["date"] = pd.to_datetime(d["date"], errors="coerce")
        d = d.dropna().sort_values("date")  # QSTK отдаёт обратный порядок
        d = d[d["close"] > 0]
        if len(d) < 60:
            continue
        tail = d["close"].iloc[-21:] if len(d) >= 21 else d["close"]
        rows.append(
            dict(
                ticker=path.stem,
                last=d["date"].iloc[-1],
                died=d["date"].iloc[-1] < PANEL_END - DEATH_TOLERANCE,
                r20=tail.iloc[-1] / tail.iloc[0] - 1,
                r1=d["close"].iloc[-1] / d["close"].iloc[-2] - 1,
                dd_from_peak=d["close"].iloc[-1] / d["close"].iloc[-252:].max() - 1,
                n=len(d),
            )
        )
    return pd.DataFrame(rows)


def report(df: pd.DataFrame) -> None:
    dead = df[df.died]
    print(f"\nбумаг: {len(df)}, исчезли до конца панели: {len(dead)} ({df.died.mean():.1%})")
    print(f"\nпоследние 20 торговых дней перед исчезновением:")
    print(f"  медиана r20: {dead.r20.median():+.2%}   среднее: {dead.r20.mean():+.2%}")
    print(f"  доля r20 < -20%: {(dead.r20 < -0.20).mean():.1%}")
    print(f"  медианная просадка от годового максимума: {dead.dd_from_peak.median():+.1%}")
    print(f"\nдля сравнения, выжившие на том же конце панели:")
    alive = df[~df.died]
    print(f"  медиана r20: {alive.r20.median():+.2%}   среднее: {alive.r20.mean():+.2%}")

    q = df[df.ticker.str.upper().str.endswith("Q")]
    print(f"\nтикеров с банкротным суффиксом Q: {len(q)}")
    if len(q):
        print(q[["ticker", "last", "r20", "dd_from_peak", "n"]].to_string(index=False))

    print("\nстоимость bias, % в год (drag = частота x |доходность|):")
    for name, (rate, ret) in LITERATURE.items():
        print(f"  {name:<10} {rate:>6.1%} x {abs(ret):.0%} = {rate * abs(ret):>5.2%}")
    print("  размер портфеля не помогает: доля умирающих не зависит от числа позиций")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=pathlib.Path, default=pathlib.Path("data/qstk"))
    ap.add_argument("--n", type=int, default=400, help="сколько бумаг скачать")
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("reports/delisting-bias-qstk.csv"))
    args = ap.parse_args()

    have = len(list(args.data.glob("*.csv"))) if args.data.exists() else 0
    if have < args.n:
        print(f"скачиваю QSTK: {have} -> {args.n}")
        print(f"готово: {download(args.n, args.data)} файлов")

    df = build_frame(args.data)
    if df.empty:
        raise SystemExit("нет данных: ничего не распарсилось")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    report(df)
    print(f"\nсохранено: {args.out}")


if __name__ == "__main__":
    main()
