# swing-trading-bot

## Процесс разработки

Работа с ИИ-агентами ведётся по пайплайну из видео
«Почему ты вайбкодишь неправильно»:

**опрос → план и спецификация → тесты до кода → код до зелёного →
оркестратор + изолированные ветки.**

- Правила для агентов: [`AGENTS.md`](AGENTS.md)
- Разбор пайплайна и шпаргалка: [`docs/WORKFLOW.md`](docs/WORKFLOW.md)
- Промпты шагов: [`prompts/`](prompts/)
- Слэш-команды Claude Code: [`.claude/commands/`](.claude/commands/)

## Swing-бот v0 (research)

Пайплайн свинг-стратегии на US ETF: point-in-time признаки → triple-barrier /
forward-return разметка → Ridge/HGB → long/short портфель → бэктест
net-of-costs → purged walk-forward → Deflated Sharpe.

```bash
python -m pytest tests/swingbot -q            # 78 тестов
python -m swingbot.cli demo --out reports/demo --years 10
python -m swingbot.cli run --data-dir data/real --out reports/swing-v0 --train-years 4
python -m swingbot.cli run --provider stooq --tickers SPY,QQQ,IWM,EEM,EFA,GLD,TLT --out reports/live
```

- Спека и план: [`docs/spec/swing-v0/`](docs/spec/swing-v0/)
- Результаты первого прогона и разбор: [`reports/README.md`](reports/README.md)
- Данные: `data/real/` — 13 ETF из публичных GitHub-датасетов (1993–2022);
  свежие данные — через провайдер stooq локально.

## Поиск edge (v1)

5 гипотез × 2 стенда × 3 периода с evidence boundary и честным DSR.
Итог: **edge не найден**, но артефакты (плечевые ETF, реверс-сплиты,
survivorship) найдены и убраны.

```bash
python -m pytest tests/swingbot -q            # 138 тестов
python -m swingbot.search edge-search --out reports/edge-search-final
```

- Спека: [`docs/spec/swing-v1/`](docs/spec/swing-v1/)
- Разбор: [`reports/edge-search/README.md`](reports/edge-search/README.md)
