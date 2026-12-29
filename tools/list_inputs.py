"""Список входных параметров (`input`) ботов из hybrid/ — для docs/bot-params.md.

Разбирает объявления `input` / `sinput` в самом советнике и в подключённых через
`#include "../Include/..."` файлах (там, где объявлены input, например SessionInputs.mqh).
Для каждого параметра: группа (`input group`), тип, значение по умолчанию, комментарий из кода.

    python3 tools/list_inputs.py              # таблицы Markdown в stdout
    python3 tools/list_inputs.py --json       # то же в JSON
    python3 tools/list_inputs.py --doc > docs/bot-params.md   # справочник с описаниями и статусом ботов
"""
import argparse
import glob
import json
import os
import re

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RE_INPUT = re.compile(r"^\s*s?input\s+(?!group)([\w:]+)\s+(\w+)\s*(?:=\s*([^;]*))?;\s*(?://\s*(.*))?$")
RE_GROUP = re.compile(r'^\s*s?input\s+group\s+"([^"]*)"')
RE_INCL = re.compile(r'^\s*#include\s+"([^"]+)"')
RE_CONT = re.compile(r"^\s*//\s*(.*)$")


def parse(path, seen=None):
    seen = set() if seen is None else seen
    path = os.path.normpath(path)
    if path in seen or not os.path.exists(path):
        return []
    seen.add(path)
    out, group, last = [], "", None
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = RE_INCL.match(line)
            if m:
                out += parse(os.path.join(os.path.dirname(path), m.group(1)), seen)
                last = None
                continue
            m = RE_GROUP.match(line)
            if m:
                group = m.group(1).strip("─ ").strip()
                last = None
                continue
            m = RE_INPUT.match(line)
            if m:
                typ, name, default, comment = m.groups()
                last = {"group": group, "type": typ, "name": name,
                        "default": (default or "").strip(), "comment": (comment or "").strip(),
                        "file": os.path.relpath(path, ROOT)}
                out.append(last)
                continue
            m = RE_CONT.match(line)
            if m and last is not None and last["comment"]:
                last["comment"] += " " + m.group(1).strip()   # комментарий на следующей строке
                continue
            last = None
    return out


# Описания параметров, у которых в коде нет комментария (общие для нескольких ботов).
DESCR = {
    "MagicNumber": "Номер бота: по нему бот отличает свои позиции и ордера",
    "RiskPercent": "Риск на сделку, % баланса (лот считается от стопа)",
    "MaxRiskOvershoot": "Пропуск сделки, если даже мин. лот рискует больше RiskPercent × N (0 = выкл.)",
    "MaxSpreadToSL": "Не входить, если спред больше этой доли стопа (0 = выкл.)",
    "MaxSlippageToSL": "Допуск проскальзывания при входе по рынку, доля стопа",
    "TrailingMode": "Трейлинг: выкл. / перевод стопа в безубыток / SYNC (стоп в безубыток, затем тянется за ценой на расстоянии исходного стопа)",
    "TrailingStartFactor": "Трейлинг включается при прибыли ≥ N × исходный стоп",
    "BreakevenOffsetPoints": "Режим «безубыток»: стоп ставится на цену входа ± столько пунктов",
    "SyncTrailStepPoints": "SYNC: двигать стоп только при улучшении не меньше N пунктов (0 = на каждом тике)",
    "UsePartialClose": "Частичное закрытие по R (вкл./выкл.)",
    "RegimeMode": "Режим рынка по коэффициенту эффективности: выкл. / только тренд / во флэте — против сигнала",
    "RegimeTimeframe": "Таймфрейм режима рынка",
    "AtrPeriod": "Период ATR для стопа",
    "TradingTimeframe": "Рабочий таймфрейм бота",
    "TradeSide": "Стороны: покупки и продажи / только покупки / только продажи",
    "EntryMode": "Вход: лимитка у зоны или по рынку после подтверждения / пробой касанием или закрытием бара",
    "StopMode": "Где стоп: за противоположной границей коробки или за её серединой",
    "HmaPeriod": "Период HMA (наклон — условие сигнала)",
    "CciPeriod": "Период CCI",
    "HtfTimeframe": "Старший таймфрейм для фильтра EMA",
    "HtfEmaPeriod": "Период EMA на старшем таймфрейме",
    "NewsNFP": "Учитывать NFP (8:30 по Нью-Йорку)",
    "NewsCPI": "Учитывать CPI (8:30 по Нью-Йорку)",
    "NewsFOMC": "Учитывать решение FOMC (14:00 по Нью-Йорку)",
    "NewsISM": "Учитывать ISM PMI (10:00 по Нью-Йорку)",
    "RangeSource": "Откуда диапазон: прошлый день или окно часов (Азия)",
    "RetraceNear": "Зона отката: ближний край, доля волны",
    "RetraceFar": "Зона отката: дальний край, доля волны",
    "UseZoneRetrace": "Использовать зону отката",
    "Ext1Near": "Зона 1 за диапазоном: ближний край (1.212)",
    "Ext1Far": "Зона 1 за диапазоном: дальний край (1.272)",
    "Ext2Near": "Зона 2 за диапазоном: ближний край (1.618)",
    "Ext2Far": "Зона 2 за диапазоном: дальний край (1.762)",
    "Ext3Near": "Зона 3 за диапазоном: ближний край",
    "Ext3Far": "Зона 3 за диапазоном: дальний край",
    "UseZoneExt1": "Использовать зону 1 за диапазоном",
    "UseZoneExt2": "Использовать зону 2 за диапазоном",
    "UseZoneExt3": "Использовать зону 3 за диапазоном",
    "ExtSide": "Зоны за концом свечи, за началом или с обеих сторон",
    "ZigZagAtrPeriod": "Период ATR для порога разворота зигзага",
    "ZigZagWarmupBars": "Баров истории для прогрева зигзага при запуске",
    "Pattern": "Паттерн подтверждения: поглощение / CRT / любой",
    "RequireOppositeCandle": "Поглощение: первая свеча противоположного цвета",
    "RequireFullBodyEngulf": "Поглощение: тело второй свечи перекрывает тело первой целиком",
    "RBOpenCloseTolerancePoints": "Поглощение: допуск сравнения открытия и закрытия, пункты",
    "MinBodyPoints": "Поглощение: мин. тело свечи, пункты (0 = без ограничения)",
    "R1BodyRatio": "Поглощение: мин. доля тела в диапазоне первой свечи",
    "R2BodyRatio": "Поглощение: мин. доля тела в диапазоне второй свечи",
    "R2ToR1SizeRatio": "Поглощение: мин. размер второй свечи к первой",
    "ImbBodyRatio": "CRT: мин. доля тела имбаланс-свечи",
    "DojiThreshold": "CRT: макс. доля тела, при которой свеча считается доджи",
    "DojiToImbSizeRatio": "CRT: макс. размер доджи к имбаланс-свече",
    "DojiToImbRangeRatio": "CRT: макс. диапазон доджи к имбаланс-свече",
    "OpenTolerance": "CRT: допуск совпадения открытия, доля диапазона",
    "BareImbWickTolerance": "CRT (bare imbalance): допуск тени, доля диапазона",
    "TakeProfitMode": "Тейк: граница диапазона (линия 0/1) или RR от стопа",
}

STATUS = {
    "hybrid-alchemist_v1.0": "кандидат: предрегистрирован вариант long x24 (`research/demo-forward/candidate-long24.set`: TradeSide=long, ExitBars=24), с 2026-12-19 умолчания кода совпадают с ним (раньше — обе стороны, 12 баров); ждёт холдаута",
    "hybrid-asia-breakout_v1.1": "кандидат: тейк 5R предрегистрирован, ждёт холдаута; на 2017–2024 не подтвердился",
    "hybrid-fibo-day_v1.0": "не прошёл: PF < 1 почти во всех вариантах (`tester/results/hybrids.md`, `wick-confirm.md`)",
    "hybrid-fibo-pattern_v1.0": "не прошёл (`tester/results/hybrids.md`)",
    "hybrid-fibo-sweep_v1.0": "не прошёл (`tester/results/hybrids.md`)",
    "hybrid-fvg-limit_v1.0": "не прошёл: плюс 2024–2025 не повторился в 2026 и 2017–2022 (`fvg-limit.md`, `watchlist-h1-history.md`)",
    "hybrid-imbalance-fibo_v1.0": "не прошёл (`tester/results/h1-imbalance-fibo.md`)",
    "hybrid-nfp-straddle_v1.0": "не прошёл; ~12 событий в год — мало для вывода (`tester/results/hybrids.md`)",
    "hybrid-quiet-breakout_v1.0": "гипотеза C7: ждёт холдаута; в тестере MT5 совпал с расчётом (`tester/results/quiet-bot.md`), на демо — риск 0.5 % (`candidate-quiet.set`), ещё не запущен",
    "hybrid-trend-channel_v1.0": "не прошёл: 2017–2024 PF 1.04, 4 убыточных года из 8 (`tester/results/validation.md`)",
}


def describe(r):
    return r["comment"] or DESCR.get(r["name"], "")


def doc(bots):
    shared = [r for rows in bots.values() for r in rows if r["file"].endswith("SessionInputs.mqh")]
    seen, shared_u = set(), []
    for r in shared:
        if r["name"] not in seen:
            seen.add(r["name"]); shared_u.append(r)
    users = [b for b, rows in bots.items() if any(r["file"].endswith("SessionInputs.mqh") for r in rows)]
    total = sum(len(v) for v in bots.values())
    print("# Параметры ботов (входные настройки `input`)\n")
    print("Сгенерировано `python3 tools/list_inputs.py --doc` из кода `hybrid/*.mq5` и подключённых файлов "
          "`Include/`. Значения — **по умолчанию в коде**; пресеты для тестов и демо (`tester/*.json`, "
          "`research/**/*.set`) могут их переопределять. Описание — комментарий из кода, а где его нет — "
          "пояснение из этого скрипта. Пункт = 0.001 USD (1000 пунктов = 1 USD).\n")
    print(f"Всего {total} параметров в {len(bots)} ботах (из них {len(shared_u)} — общий сессионный блок, "
          f"он есть в {len(users)} ботах и показан один раз в конце).\n")
    print("## Боты\n")
    print("| Бот | Параметров | Статус |")
    print("|---|---:|---|")
    for b, rows in bots.items():
        print(f"| `{b}` | {len(rows)} | {STATUS.get(b, '')} |")
    print()
    print("Общие для многих ботов блоки: «Управление капиталом» (риск, допуски спреда и проскальзывания), "
          "«Трейлинг» (выкл. / безубыток / SYNC), «Режим рынка», «Фильтр новостей», «Частичное закрытие» — "
          "одинаковые по смыслу; значения по умолчанию у ботов могут отличаться (видно в таблицах).\n")
    for b, rows in bots.items():
        print(f"## {b}\n")
        print(f"Статус: {STATUS.get(b, '—')}.\n")
        print("| Группа | Параметр | Тип | По умолчанию | Что делает |")
        print("|---|---|---|---|---|")
        sess = 0
        for r in rows:
            if r["file"].endswith("SessionInputs.mqh"):
                sess += 1
                continue
            print(f"| {md_escape(r['group'])} | `{r['name']}` | {r['type']} | `{md_escape(r['default'])}` | "
                  f"{md_escape(describe(r))} |")
        if sess:
            print(f"| Сессионный фильтр | ({sess} параметров) | | | общий блок `SessionInputs.mqh`, см. в конце |")
        print()
    if shared_u:
        print("## Общий сессионный блок (`Include/Context/SessionInputs.mqh`)\n")
        print("Есть в ботах: " + ", ".join(f"`{b}`" for b in users) + ".\n")
        print("Значения `SESSION_DEFAULT_*` задаются в боте до подключения блока: во всех четырёх ботах выше "
              "`SELECTED`, `LONDON` и `CLOSE_ON_EXIT` = false (выбор сессий выключен); окно у перерыва — "
              "`SESSION_DEFAULT_WINDOW_MINUTES` = 5 минут.\n")
        print("| Группа | Параметр | Тип | По умолчанию | Что делает |")
        print("|---|---|---|---|---|")
        for r in shared_u:
            print(f"| {md_escape(r['group'])} | `{r['name']}` | {r['type']} | `{md_escape(r['default'])}` | "
                  f"{md_escape(describe(r))} |")
        print()


def md_escape(s):
    return s.replace("|", "\\|")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--doc", action="store_true")
    args = ap.parse_args()
    bots = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "hybrid", "*.mq5"))):
        bots[os.path.basename(f)[:-4]] = parse(f)
    if args.doc:
        doc(bots)
        return
    if args.json:
        print(json.dumps(bots, ensure_ascii=False, indent=1))
        return
    for bot, rows in bots.items():
        print(f"### {bot}\n")
        print("| Группа | Параметр | Тип | По умолчанию | Что делает (комментарий в коде) |")
        print("|---|---|---|---|---|")
        for r in rows:
            src = "" if r["file"].startswith("hybrid/") else f" ({os.path.basename(r['file'])})"
            print(f"| {md_escape(r['group'])} | `{r['name']}` | {r['type']} | `{md_escape(r['default'])}` | "
                  f"{md_escape(r['comment'])}{src} |")
        print()


if __name__ == "__main__":
    main()
