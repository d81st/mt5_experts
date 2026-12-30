//+------------------------------------------------------------------+
//|                                                 bar-dump.mq5     |
//|  Служебный: в конце прогона тестера записывает бары символов в   |
//|  CSV (общая папка терминала, Common\Files) для анализа в Python: |
//|  проверки на случайных входах, вычитание дрейфа цены и т. п.     |
//|  Не торгует.                                                     |
//+------------------------------------------------------------------+
#property strict
#property description "Bar dump | бары символов в CSV для анализа (не торгует)"

input string          Symbols   = "";            // Символы через запятую (пусто — символ теста)
input ENUM_TIMEFRAMES Timeframe = PERIOD_M5;
input datetime        DumpFrom  = D'1970.01.01'; // С какой даты (по умолчанию — вся история теста)
input bool            ListSymbols = false;     // Записать symbols_info.csv: золото/металлы брокера и их спецификация

bool DumpSymbol(const string sym)
  {
   MqlRates r[];
   const int n = CopyRates(sym, Timeframe, DumpFrom, TimeCurrent(), r);
   if(n <= 0)
     {
      PrintFormat("❌ %s: нет баров (%d)", sym, GetLastError());
      return false;
     }
   const string tf   = StringSubstr(EnumToString(Timeframe), 7);
   const string name = StringFormat("bars_%s_%s.csv", sym, tf);
   const int h = FileOpen(name, FILE_WRITE | FILE_TXT | FILE_ANSI | FILE_COMMON);
   if(h == INVALID_HANDLE)
     {
      PrintFormat("❌ %s: файл не открыт (%d)", name, GetLastError());
      return false;
     }
   const int dg = (int)SymbolInfoInteger(sym, SYMBOL_DIGITS);
   FileWriteString(h, StringFormat("time,open,high,low,close,tick_volume,spread,point=%s\r\n",
                                   DoubleToString(SymbolInfoDouble(sym, SYMBOL_POINT), dg)));
   for(int i = 0; i < n; i++)
      FileWriteString(h, StringFormat("%s,%s,%s,%s,%s,%I64d,%d\r\n", TimeToString(r[i].time, TIME_DATE | TIME_MINUTES),
                                      DoubleToString(r[i].open, dg), DoubleToString(r[i].high, dg),
                                      DoubleToString(r[i].low, dg), DoubleToString(r[i].close, dg),
                                      r[i].tick_volume, r[i].spread));
   FileClose(h);
   PrintFormat("📁 %s: %d баров %s … %s", name, n, TimeToString(r[0].time), TimeToString(r[n - 1].time));
   return true;
  }

// Список символов брокера с золотом/металлами и их спецификацией (для второго брокера: как называется золото,
// размер контракта, шаг цены). Номер счёта и сервер не пишутся — только название компании.
void ListBrokerSymbols()
  {
   const int h = FileOpen("symbols_info.csv", FILE_WRITE | FILE_TXT | FILE_ANSI | FILE_COMMON);
   if(h == INVALID_HANDLE)
      return;
   FileWriteString(h, "company=" + AccountInfoString(ACCOUNT_COMPANY) + "\r\n");
   FileWriteString(h, "test_symbol=" + _Symbol + "\r\n");
   FileWriteString(h, "name,path,digits,point,contract_size,volume_min,volume_step,spread,calc_mode,currency_profit,swap_mode,swap_long,swap_short,swap_3days\r\n");
   const int n = SymbolsTotal(false);
   for(int i = 0; i < n; i++)
     {
      const string s = SymbolName(i, false);
      string u = s;
      StringToUpper(u);
      const string path = SymbolInfoString(s, SYMBOL_PATH);
      string up = path;
      StringToUpper(up);
      if(StringFind(u, "XAU") < 0 && StringFind(u, "XAG") < 0 && StringFind(u, "GOLD") < 0 && StringFind(up, "METAL") < 0)
         continue;
      FileWriteString(h, StringFormat("%s,%s,%d,%s,%s,%s,%s,%d,%d,%s,%d,%s,%s,%d\r\n", s, path,
                                      (int)SymbolInfoInteger(s, SYMBOL_DIGITS),
                                      DoubleToString(SymbolInfoDouble(s, SYMBOL_POINT), 8),
                                      DoubleToString(SymbolInfoDouble(s, SYMBOL_TRADE_CONTRACT_SIZE), 2),
                                      DoubleToString(SymbolInfoDouble(s, SYMBOL_VOLUME_MIN), 2),
                                      DoubleToString(SymbolInfoDouble(s, SYMBOL_VOLUME_STEP), 2),
                                      (int)SymbolInfoInteger(s, SYMBOL_SPREAD),
                                      (int)SymbolInfoInteger(s, SYMBOL_TRADE_CALC_MODE),
                                      SymbolInfoString(s, SYMBOL_CURRENCY_PROFIT),
                                      (int)SymbolInfoInteger(s, SYMBOL_SWAP_MODE),
                                      DoubleToString(SymbolInfoDouble(s, SYMBOL_SWAP_LONG), 4),
                                      DoubleToString(SymbolInfoDouble(s, SYMBOL_SWAP_SHORT), 4),
                                      (int)SymbolInfoInteger(s, SYMBOL_SWAP_ROLLOVER3DAYS)));
     }
   FileWriteString(h, StringFormat("symbols_total=%d\r\n", n));
   FileClose(h);
  }

int OnInit()
  {
   // Другие символы: включаем и запрашиваем историю заранее, чтобы к концу прогона она была загружена.
   string list[];
   const int k = StringSplit(Symbols, ',', list);
   for(int i = 0; i < k; i++)
     {
      string s = list[i];
      StringTrimLeft(s);
      StringTrimRight(s);
      MqlRates r[];
      if(s != "" && SymbolSelect(s, true))
         CopyRates(s, Timeframe, 0, 1, r);
     }
   return INIT_SUCCEEDED;
  }

void OnTick()
  {
  }

void OnDeinit(const int reason)
  {
   if(ListSymbols)
      ListBrokerSymbols();
   string list[];
   const string src = (Symbols == "") ? _Symbol : Symbols;
   const int k = StringSplit(src, ',', list);
   for(int i = 0; i < k; i++)
     {
      string s = list[i];
      StringTrimLeft(s);
      StringTrimRight(s);
      if(s != "")
         DumpSymbol(s);
     }
  }
//+------------------------------------------------------------------+
