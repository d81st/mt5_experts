//+------------------------------------------------------------------+
//|                                   hybrid-quiet-breakout_v1.0.mq5 |
//|  Выход из тихого места (H1). Место: последние 6 баров прошли      |
//|  меньше обычного при активности ниже обычной для этого часа       |
//|  (Triggers/QuietPlace). Первое закрытие за границу — вход по      |
//|  рынку в ту же сторону. Выходы:                                   |
//|   • первые 6 часов стоп 1 ATR, потом 3 ATR (лот — по 3 ATR);      |
//|   • через 24 бара.                                                |
//|  Обе стороны, фильтра D1 и тейка нет.                            |
//|                                                                  |
//|  Гипотеза C7, не доказанный бот: только тестер, потом демо.       |
//|  Правило — docs/prereg/2026-12-29-quiet-early-exit-c7.md,         |
//|  сверка с расчётом — tester/results/quiet-bot.md.                 |
//+------------------------------------------------------------------+
#property strict
#property description "Hybrid Quiet Breakout v1.0 | выход из тихого места H1, ранний стоп 1 ATR"

#include <Trade\Trade.mqh>
#include "../Include/Core/BrokerAdapter.mqh"
#include "../Include/Core/PositionGuard.mqh"
#include "../Include/Core/TradeExecutor.mqh"
#include "../Include/Core/AccountRisk.mqh"
#include "../Include/Core/TesterMetric.mqh"
#include "../Include/Triggers/QuietPlace.mqh"
CTrade trade;

enum ENUM_QUIET_SIDE
  {
   QUIET_SIDE_BOTH  = 0,  // Покупки и продажи
   QUIET_SIDE_LONG  = 1,  // Только покупки
   QUIET_SIDE_SHORT = 2   // Только продажи
  };

//── Входные параметры ─────────────────────────────────────────────────
// Все расстояния — в пунктах: на золоте 1000 пт = 1.00 USD цены.
// Значения по умолчанию — правило C7; меняются только для проверок в тестере.

input group "── Тихое место ──"
input ENUM_TIMEFRAMES TradingTimeframe = PERIOD_H1;
input int             PlaceBars        = 6;     // Баров в месте
input int             WaitBars         = 12;    // Ждать выхода не дольше N баров
input int             UsualDays        = 20;    // Обычное — медиана за N прошлых дней в этот же час NY
input int             MemoryDays       = 60;    // Порог размера — за N прошлых дней
input double          SizeQuantile     = 0.10;  // Место не больше этого процентиля размеров
input ENUM_QUIET_SIDE TradeSide        = QUIET_SIDE_BOTH;
input int             EntryWindowSec   = 300;   // Войти не позже N секунд после закрытия сигнального бара

input group "── Выход ──"
input int    AtrPeriod        = 14;
input double EarlyStopAtr     = 1.0;   // Ранний стоп, ATR (0 = сразу обычный)
input int    EarlyStopMinutes = 360;   // Сколько минутных баров он действует
input double StopAtrMult      = 3.0;   // Обычный стоп, ATR (от него считается лот)
input double MinSLPoints      = 1000;  // Мин. стоп: более близкий расширяется до этого значения
input int    ExitBars         = 24;    // Закрыть через N баров рабочего ТФ

input group "── Время сервера ──"
input int  ServerUtcOffset = 0;      // Смещение времени сервера от UTC, ч (Exness — 0)
input bool ServerIsNyPlus7 = false;  // Сервер живёт по Нью-Йорку + 7 ч (IC Markets)

input group "── Управление капиталом ──"
input int    MagicNumber      = 71014;
input double RiskPercent      = 0.5;    // Риск на полный стоп 3 ATR, % баланса (ранний стоп — треть от этого)
input double MaxRiskOvershoot = 1.5;
input double MaxAccountRiskPercent = 0; // Общий риск счёта (все боты и символы), % баланса (0 = выкл.)
input double MaxSpreadToSL    = 0.10;   // Спред не больше этой доли обычного стопа
input double MaxSlippageToSL  = 0.10;   // Проскальзывание не больше этой доли обычного стопа

input group "── Сверка с расчётом (только тестер) ──"
input bool RestartTest  = false;        // Каждый час забывать всё, как после перезапуска (так бот и работает на счёте)
input bool WriteSignals = false;        // Писать все сигналы в общую папку терминалов: quiet_signals_<символ>_<дата начала>.csv

//── Состояние ─────────────────────────────────────────────────────────

BrokerContext g_broker;
QuietConfig   g_cfg;
QuietState    g_st;
QuietSignal   g_sig;
bool     g_pending  = false;   // сигнал ждёт входа
long     g_lastMin  = -1;
datetime g_retryAt  = 0;       // после отказа брокера — пауза перед повтором
bool     g_fresh    = false;   // перечитывать историю на каждом новом баре (на счёте — всегда)
datetime g_doneBar  = 0;       // бар, на открытии которого история уже прочитана целиком
int      g_ready    = -1;      // последнее сообщение об истории: 1 — хватает, 0 — нет
int      g_atr      = INVALID_HANDLE;
int      g_file     = INVALID_HANDLE;
int g_cntSignals = 0, g_cntBusy = 0, g_cntSide = 0, g_cntLate = 0, g_cntAcct = 0, g_cntLot = 0, g_cntTrades = 0;
int g_cntWide = 0, g_cntExitBars = 0;

#define RETRY_SECONDS 5

// ATR на закрытом баре, который был последним перед временем t.
double AtrBefore(const datetime t)
  {
   const int sh = iBarShift(_Symbol, TradingTimeframe, t, false);
   double a[];
   if(sh < 0 || CopyBuffer(g_atr, 0, sh + 1, 1, a) < 1 || a[0] == EMPTY_VALUE)
      return 0.0;
   return a[0];
  }

double StopDist(const double mult, const double atr)
  {
   return MathMax(mult * atr, MinSLPoints * g_broker.adjustedPoint);
  }

bool FindPosition(ulong &ticket)
  {
   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      const ulong t = PositionGetTicket(i);
      if(t != 0 && PositionGetString(POSITION_SYMBOL) == _Symbol && PositionGetInteger(POSITION_MAGIC) == MagicNumber)
        {
         ticket = t;
         return true;
        }
     }
   return false;
  }

// Уже входили после этого времени (бот перезапустили сразу после входа и быстрого стопа).
bool AlreadyEntered(const datetime from)
  {
   if(!HistorySelect(from, TimeCurrent() + 60))
      return false;
   for(int i = HistoryDealsTotal() - 1; i >= 0; i--)
     {
      const ulong t = HistoryDealGetTicket(i);
      if(t != 0 && HistoryDealGetString(t, DEAL_SYMBOL) == _Symbol && HistoryDealGetInteger(t, DEAL_MAGIC) == MagicNumber &&
         HistoryDealGetInteger(t, DEAL_ENTRY) == DEAL_ENTRY_IN)
         return true;
     }
   return false;
  }

// Сопровождение: выход по времени и смена раннего стопа на обычный. Всё восстанавливается
// из самой позиции, поэтому перезапуск терминала ничего не ломает.
void Manage(const ulong ticket)
  {
   if(!PositionSelectByTicket(ticket) || TimeCurrent() < g_retryAt || !BrokerIsTradeSessionOpen())
      return;
   const datetime opened = (datetime)PositionGetInteger(POSITION_TIME);
   if(ExitBars > 0 && iBarShift(_Symbol, TradingTimeframe, opened, false) >= ExitBars)
     {
      if(trade.PositionClose(ticket))
        {
         g_cntExitBars++;
         PrintFormat("⏱ Выход через %d бар(ов): #%I64u", ExitBars, ticket);
        }
      else
         g_retryAt = TimeCurrent() + RETRY_SECONDS;
      return;
     }
   if(EarlyStopAtr <= 0.0 || EarlyStopAtr >= StopAtrMult || iBarShift(_Symbol, PERIOD_M1, opened, false) < EarlyStopMinutes)
      return;
   const double atr = AtrBefore(opened);
   if(atr <= 0.0)
      return;
   const int    dir  = (PositionGetInteger(POSITION_TYPE) == POSITION_TYPE_BUY) ? 1 : -1;
   const double sl   = PositionGetDouble(POSITION_SL);
   const double wide = NormalizeDouble(PositionGetDouble(POSITION_PRICE_OPEN) - dir * StopDist(StopAtrMult, atr), _Digits);
   if(sl > 0.0 && dir * (sl - wide) <= _Point)   // уже обычный
      return;
   if(trade.PositionModify(ticket, wide, PositionGetDouble(POSITION_TP)))
     {
      g_cntWide++;
      PrintFormat("↔ Ранний стоп снят: #%I64u SL %.3f → %.3f", ticket, sl, wide);
     }
   else
      g_retryAt = TimeCurrent() + RETRY_SECONDS;
  }

void Enter(const int dir)
  {
   const double atr = AtrBefore(TimeCurrent());
   if(atr <= 0.0)
      return;
   const double pt    = g_broker.adjustedPoint;
   const double entry = (dir == 1) ? SymbolInfoDouble(_Symbol, SYMBOL_ASK) : SymbolInfoDouble(_Symbol, SYMBOL_BID);
   const double full  = StopDist(StopAtrMult, atr);
   const double dist  = (EarlyStopAtr > 0.0) ? MathMin(full, StopDist(EarlyStopAtr, atr)) : full;
   const double sl    = NormalizeDouble(entry - dir * dist, _Digits);
   const double lot   = BrokerCalcLot(g_broker, RiskPercent, full / pt, LOT_BY_TICK_VALUE, MaxRiskOvershoot, false);
   if(lot <= 0.0)
     {
      g_cntLot++;
      PrintFormat("⏭ Пропуск: стоп %.2f USD — мин. лот рискует > %.2f%% баланса", full, RiskPercent * MaxRiskOvershoot);
      return;
     }
   double openPct, newPct;
   if(!AccountRiskAllows(AccountRiskMoney(_Symbol, dir == 1, lot, entry, entry - dir * full), MaxAccountRiskPercent, openPct, newPct))
     {
      g_cntAcct++;
      PrintFormat("⏭ Пропуск: общий риск счёта — открыто %.2f%% + сделка %.2f%% > %.2f%%", openPct, newPct, MaxAccountRiskPercent);
      return;
     }
   TradeOrderRequest req;
   req.orderType       = (dir == 1) ? ORDER_TYPE_BUY : ORDER_TYPE_SELL;
   req.price           = entry;
   req.sl              = sl;
   req.tp              = 0.0;
   req.lot             = lot;
   req.comment         = "HQB";
   req.maxSpreadToSL   = MaxSpreadToSL * full / dist;     // доли заданы от обычного стопа, а не от раннего
   req.maxSlippageToSL = MaxSlippageToSL * full / dist;
   const TradeResult res = TradeExecutorSend(trade, g_broker, req);
   if(!res.success)
      return;
   g_cntTrades++;
   PrintFormat("🚀 %s | вход %.3f SL %.3f (%.2f USD), обычный стоп %.2f USD | место %s, %.3f–%.3f", dir == 1 ? "BUY" : "SELL",
               entry, sl, dist, full, TimeToString(g_sig.boxTime), g_sig.boxLow, g_sig.boxHigh);
  }

void WriteSignal()
  {
   if(g_file == INVALID_HANDLE)
      return;
   FileWrite(g_file, TimeToString(g_sig.barTime), g_sig.dir, TimeToString(g_sig.boxTime), DoubleToString(g_sig.boxHigh, 3),
             DoubleToString(g_sig.boxLow, 3), DoubleToString(g_sig.activity, 5), DoubleToString(g_sig.size, 5),
             DoubleToString(g_sig.limit, 5), DoubleToString(AtrBefore(TimeCurrent()), 4));
  }

// Новый закрытый бар → сигнал. На счёте история перечитывается целиком; пока терминал её докачивает
// или её мало, попытка повторяется каждую минуту.
void CheckSignal()
  {
   const datetime bar = iTime(_Symbol, TradingTimeframe, 0);
   if(g_fresh)
     {
      if(bar == 0 || bar == g_doneBar)
         return;
      if(!MQLInfoInteger(MQL_TESTER) && !SeriesInfoInteger(_Symbol, TradingTimeframe, SERIES_SYNCHRONIZED))
         return;
      QuietReset(g_st);
      if(RestartTest && MQLInfoInteger(MQL_TESTER))   // имитация перезапуска: не помним ничего
        {
         ZeroMemory(g_sig);
         g_pending = false;
         g_retryAt = 0;
        }
     }
   bool ok = false;
   QuietSignal fresh;
   ZeroMemory(fresh);
   const int dir = QuietUpdate(g_st, g_cfg, fresh, ok);
   if(!ok)
      return;
   const int ready = QuietReady(g_st) ? 1 : 0;
   if(ready != g_ready)
     {
      g_ready = ready;
      PrintFormat("История: %d баров с %s, порог размера %s", g_st.n, TimeToString(g_st.bar[0].time),
                  ready == 1 ? "готов" : "ещё не готов — жду, пока терминал докачает историю");
     }
   if(ready == 0)
      return;
   g_doneBar = bar;
   if(dir == 0 || fresh.barTime == g_sig.barTime)   // этот сигнал уже обработан
      return;
   g_sig     = fresh;
   g_pending = true;
   g_cntSignals++;
   WriteSignal();
  }

int OnInit()
  {
   if(PlaceBars < 2 || WaitBars < 1 || UsualDays < 2 || MemoryDays < 2 || SizeQuantile <= 0.0 || SizeQuantile >= 1.0 ||
      StopAtrMult <= 0.0 || AtrPeriod < 1 || ExitBars < 1)
     {
      Print("❌ Неверные параметры места или выхода");
      return INIT_PARAMETERS_INCORRECT;
     }
   trade.SetExpertMagicNumber(MagicNumber);
   BrokerInit(g_broker);
   trade.SetTypeFilling(g_broker.fillType);

   const int perDay  = 23 * 3600 / PeriodSeconds(TradingTimeframe);
   g_cfg.tf          = TradingTimeframe;
   g_cfg.bars        = PlaceBars;
   g_cfg.waitBars    = WaitBars;
   g_cfg.days        = UsualDays;
   g_cfg.memBars     = MemoryDays * perDay;
   g_cfg.quantile    = SizeQuantile;
   g_cfg.utcOffset   = ServerUtcOffset;
   g_cfg.nyPlus7     = ServerIsNyPlus7;
   g_cfg.historyBars = 2 * (g_cfg.memBars + UsualDays * perDay);   // двойной запас: порог и место успевают устояться
   QuietReset(g_st);
   g_doneBar = 0;
   g_ready   = -1;
   g_fresh = !MQLInfoInteger(MQL_TESTER) || RestartTest;

   g_atr = iATR(_Symbol, TradingTimeframe, AtrPeriod);
   if(g_atr == INVALID_HANDLE)
     {
      Print("❌ Не удалось создать ATR");
      return INIT_FAILED;
     }
   if(WriteSignals && MQLInfoInteger(MQL_TESTER))
     {
      string day = TimeToString(TimeCurrent(), TIME_DATE);
      StringReplace(day, ".", "");
      g_file = FileOpen("quiet_signals_" + _Symbol + "_" + day + ".csv", FILE_WRITE | FILE_CSV | FILE_ANSI | FILE_COMMON, ',');
      if(g_file != INVALID_HANDLE)
         FileWrite(g_file, "bar", "dir", "box", "high", "low", "activity", "size", "limit", "atr");
     }
   PrintFormat("✅ Hybrid Quiet Breakout v1.0 | Magic:%d TF:%s | место %d бар., ждать %d | стоп %.2f ATR первые %d мин, потом %.1f ATR | выход %d бар. | риск %.2f%%",
               MagicNumber, EnumToString(TradingTimeframe), PlaceBars, WaitBars, EarlyStopAtr, EarlyStopMinutes, StopAtrMult, ExitBars, RiskPercent);
   return INIT_SUCCEEDED;
  }

void OnDeinit(const int reason)
  {
   PrintFormat("📊 Сигналов: %d | при открытой сделке: %d, стороной: %d, поздно: %d, лот: %d, общий риск: %d | сделок: %d | ранний стоп снят: %d, выходов через N баров: %d",
               g_cntSignals, g_cntBusy, g_cntSide, g_cntLate, g_cntLot, g_cntAcct, g_cntTrades, g_cntWide, g_cntExitBars);
   if(g_file != INVALID_HANDLE)
      FileClose(g_file);
   if(g_atr != INVALID_HANDLE)
      IndicatorRelease(g_atr);
  }

void OnTick()
  {
   // Всё правило живёт на минутах: лишние тики пропускаем, кроме ожидания входа и повтора после отказа.
   const long minute = (long)TimeCurrent() / 60;
   if(minute == g_lastMin && !g_pending && g_retryAt == 0)
      return;
   const bool newMinute = (minute != g_lastMin);
   g_lastMin = minute;
   if(g_retryAt != 0 && TimeCurrent() >= g_retryAt + RETRY_SECONDS)
      g_retryAt = 0;

   ulong ticket = 0;
   bool  busy   = FindPosition(ticket);
   if(busy)
     {
      Manage(ticket);
      busy = FindPosition(ticket);
     }

   if(newMinute)
      CheckSignal();
   if(!g_pending)
      return;

   const datetime closed = g_sig.barTime + PeriodSeconds(TradingTimeframe);
   if(TimeCurrent() - closed >= EntryWindowSec)
     {
      g_pending = false;
      g_cntLate++;
      return;
     }
   if(busy)
     {
      g_pending = false;
      g_cntBusy++;
      return;
     }
   if((TradeSide == QUIET_SIDE_LONG && g_sig.dir != 1) || (TradeSide == QUIET_SIDE_SHORT && g_sig.dir != -1))
     {
      g_pending = false;
      g_cntSide++;
      return;
     }
   if(!BrokerIsTradeSessionOpen())
      return;                  // ждём открытия в пределах окна входа
   g_pending = false;
   if(!AlreadyEntered(closed))
      Enter(g_sig.dir);
  }

void OnTradeTransaction(const MqlTradeTransaction &trans,
                        const MqlTradeRequest     &request,
                        const MqlTradeResult      &result)
  {
   TradeJournalOnTransaction(trans, MagicNumber);
  }

double OnTester()
  {
   return TesterMetric();
  }
//+------------------------------------------------------------------+
