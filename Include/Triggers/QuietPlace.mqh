//+------------------------------------------------------------------+
//|                                                   QuietPlace.mqh |
//|  «Тихое место»: последние N закрытых баров прошли меньше обычного |
//|  при активности ниже обычной. Обычное — медиана за Days прошлых   |
//|  дней в этот же час Нью-Йорка. Сигнал — первое закрытие за        |
//|  границу места не позже WaitBars баров.                           |
//|                                                                  |
//|  Правило то же, что в tester/tools/hidden_liq.py (state, boxes);  |
//|  запись — docs/prereg/2026-12-29-quiet-early-exit-c7.md.          |
//|  Считаются только закрытые бары, по порядку. На счёте бот каждый  |
//|  час сбрасывает состояние (QuietReset) и считает всё заново из    |
//|  истории терминала: бары, докачанные после обрыва связи, не       |
//|  теряются. В тестере состояние накапливается — так быстрее.       |
//+------------------------------------------------------------------+
#ifndef QUIETPLACE_MQH
#define QUIETPLACE_MQH

#include "../Context/NyClock.mqh"

#define QUIET_NONE -1.0   // значение ещё не посчитано (мало истории)

struct QuietConfig
  {
   ENUM_TIMEFRAMES tf;
   int             bars;        // N: баров в месте
   int             waitBars;    // Сколько баров ждать выхода
   int             days;        // За сколько прошлых дней берётся медиана
   int             memBars;     // За сколько прошлых баров берётся порог размера
   double          quantile;    // Порог размера: процентиль (0.10)
   int             utcOffset;   // Смещение времени сервера от UTC, ч
   bool            nyPlus7;     // Время сервера = Нью-Йорк + 7 ч (IC Markets)
   int             historyBars; // Сколько баров истории прочитать при запуске
  };

struct QuietBar
  {
   datetime time;
   int      slot;      // минута суток Нью-Йорка
   double   high, low, close, ticks;
   double   boxHigh, boxLow;       // границы последних N баров
   double   effort, range;         // сумма тиков и ход последних N баров
   double   activity, size;        // они же, делённые на обычные
   double   limit;                 // порог размера
   bool     quiet;
  };

struct QuietSignal
  {
   int      dir;        // +1 / −1 / 0
   datetime barTime;    // открытие сигнального бара
   datetime boxTime;    // последний бар места
   double   boxHigh, boxLow, activity, size, limit;
  };

struct QuietState
  {
   QuietBar bar[];
   int      n;
   int      box;        // индекс последнего бара места, из которого ждём выход (−1 — места нет)
  };

int QuietSlot(const QuietConfig &cfg, const datetime t)
  {
   MqlDateTime d;
   if(cfg.nyPlus7)
     {
      TimeToStruct(t - 7 * 3600, d);
      return d.hour * 60 + d.min;
     }
   TimeToStruct(t, d);
   return NyHour(t, cfg.utcOffset) * 60 + d.min;
  }

// Медиана поля за days прошлых баров того же часа; QUIET_NONE — истории мало.
double QuietUsual(const QuietState &st, const QuietConfig &cfg, const int i, const bool effort)
  {
   double v[];
   ArrayResize(v, cfg.days);
   int k = 0;
   for(int j = i - 1; j >= 0 && k < cfg.days; j--)
     {
      if(st.bar[j].slot != st.bar[i].slot)
         continue;
      const double x = effort ? st.bar[j].effort : st.bar[j].range;
      if(x < 0.0)
         return QUIET_NONE;
      v[k++] = x;
     }
   if(k < cfg.days)
      return QUIET_NONE;
   ArraySort(v);
   return (k % 2 == 1) ? v[k / 2] : 0.5 * (v[k / 2 - 1] + v[k / 2]);
  }

// Процентиль размера за memBars прошлых баров (между соседними значениями — по прямой).
double QuietLimit(const QuietState &st, const QuietConfig &cfg, const int i)
  {
   double v[];
   ArrayResize(v, cfg.memBars);
   int k = 0;
   for(int j = i - 1; j >= 0 && j >= i - cfg.memBars; j--)
      if(st.bar[j].size >= 0.0)
         v[k++] = st.bar[j].size;
   if(k < cfg.memBars / 2)
      return QUIET_NONE;
   ArrayResize(v, k);
   ArraySort(v);
   const double pos = cfg.quantile * (k - 1);
   const int    a   = (int)MathFloor(pos);
   const int    b   = MathMin(a + 1, k - 1);
   return v[a] + (v[b] - v[a]) * (pos - a);
  }

// Добавить закрытый бар и продвинуть поиск выхода. Возврат: +1 / −1, если этот бар дал сигнал.
int QuietPush(QuietState &st, const QuietConfig &cfg, const MqlRates &r, QuietSignal &sig)
  {
   const int i = st.n;
   ArrayResize(st.bar, i + 1, 8192);
   st.n = i + 1;
   QuietBar b;
   ZeroMemory(b);
   b.time  = r.time;
   b.slot  = QuietSlot(cfg, r.time);
   b.high  = r.high;
   b.low   = r.low;
   b.close = r.close;
   b.ticks = (double)r.tick_volume;
   b.effort = b.range = b.activity = b.size = b.limit = QUIET_NONE;
   st.bar[i] = b;
   if(i >= cfg.bars - 1)
     {
      double hi = b.high, lo = b.low, sum = 0.0;
      for(int j = i - cfg.bars + 1; j <= i; j++)
        {
         hi  = MathMax(hi, st.bar[j].high);
         lo  = MathMin(lo, st.bar[j].low);
         sum += st.bar[j].ticks;
        }
      st.bar[i].boxHigh = hi;
      st.bar[i].boxLow  = lo;
      st.bar[i].effort  = sum;
      st.bar[i].range   = hi - lo;
      const double ue = QuietUsual(st, cfg, i, true);
      const double ur = QuietUsual(st, cfg, i, false);
      if(ue > 0.0 && ur > 0.0)
        {
         st.bar[i].activity = sum / ue;
         st.bar[i].size     = (hi - lo) / ur;
         st.bar[i].limit    = QuietLimit(st, cfg, i);
         st.bar[i].quiet    = st.bar[i].limit >= 0.0 && st.bar[i].activity < 1.0 && st.bar[i].size <= st.bar[i].limit;
        }
     }

   int dir = 0;
   if(st.box >= 0)
     {
      const int k = st.box;
      if(i - k > cfg.waitBars)
         st.box = -1;      // срок вышел: этот бар уже не сигнал, но сам может стать местом
      else
        {
         if(st.bar[i].close >= st.bar[k].boxLow && st.bar[i].close <= st.bar[k].boxHigh)
            return 0;      // место ещё ждёт выхода, новое не ищем
         dir = (st.bar[i].close > st.bar[k].boxHigh) ? 1 : -1;
         sig.dir      = dir;
         sig.barTime  = st.bar[i].time;
         sig.boxTime  = st.bar[k].time;
         sig.boxHigh  = st.bar[k].boxHigh;
         sig.boxLow   = st.bar[k].boxLow;
         sig.activity = st.bar[k].activity;
         sig.size     = st.bar[k].size;
         sig.limit    = st.bar[k].limit;
         st.box = -1;
        }
     }
   if(st.bar[i].quiet)
      st.box = i;
   return dir;
  }

// Забыть всё: следующий QuietUpdate прочитает историю заново.
void QuietReset(QuietState &st)
  {
   ArrayResize(st.bar, 0);
   st.n   = 0;
   st.box = -1;
  }

// Дочитать закрытые бары. Возврат: сигнал последнего закрытого бара (сигналы более старых баров — просрочены).
// ok = false — история не готова, вызвать ещё раз.
int QuietUpdate(QuietState &st, const QuietConfig &cfg, QuietSignal &sig, bool &ok)
  {
   ok = false;
   sig.dir = 0;
   MqlRates r[];
   ArraySetAsSeries(r, false);
   int got;
   if(st.n == 0)
     {
      st.box = -1;
      const int have = Bars(_Symbol, cfg.tf);
      if(have < 2)
         return 0;
      got = CopyRates(_Symbol, cfg.tf, 1, MathMin(cfg.historyBars, have - 1), r);
     }
   else
     {
      const datetime last = st.bar[st.n - 1].time;
      const int      sh   = iBarShift(_Symbol, cfg.tf, last, false);
      if(sh < 1)
         return 0;
      ok = true;
      if(sh == 1)
         return 0;          // новых закрытых баров нет
      got = CopyRates(_Symbol, cfg.tf, 1, sh - 1, r);
     }
   if(got <= 0)
     {
      ok = false;
      return 0;
     }
   int dir = 0;
   for(int k = 0; k < got; k++)
     {
      if(st.n > 0 && r[k].time <= st.bar[st.n - 1].time)
         continue;
      dir = QuietPush(st, cfg, r[k], sig);
     }
   if(dir == 0)
      sig.dir = 0;
   ok = true;
   return dir;
  }

// Хватает ли истории для порога размера на последнем баре.
bool QuietReady(const QuietState &st)
  {
   return st.n > 0 && st.bar[st.n - 1].limit >= 0.0;
  }

#endif // QUIETPLACE_MQH
//+------------------------------------------------------------------+
