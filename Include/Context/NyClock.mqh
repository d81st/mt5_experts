//+------------------------------------------------------------------+
//|                                                     NyClock.mqh |
//|  Час Нью-Йорка по времени UTC (сервер Exness — UTC+0).           |
//|  Летнее время США: со 2-го воскресенья марта 02:00 NY (07:00 UTC)|
//|  до 1-го воскресенья ноября 02:00 NY (06:00 UTC).                |
//|  Окно часов NY для фильтра входа: [start, end), start < end.     |
//+------------------------------------------------------------------+
#ifndef NY_CLOCK_MQH
#define NY_CLOCK_MQH

// День месяца n-го воскресенья (n ≥ 1).
int NyNthSunday(const int year, const int month, const int n)
  {
   MqlDateTime d;
   ZeroMemory(d);
   d.year = year; d.mon = month; d.day = 1;
   const datetime first = StructToTime(d);
   MqlDateTime f;
   TimeToStruct(first, f);
   const int firstSunday = 1 + (7 - f.day_of_week) % 7;
   return firstSunday + 7 * (n - 1);
  }

bool NyIsDst(const datetime utc)
  {
   MqlDateTime t;
   TimeToStruct(utc, t);
   MqlDateTime a;
   ZeroMemory(a);
   a.year = t.year; a.mon = 3; a.day = NyNthSunday(t.year, 3, 2); a.hour = 7;
   MqlDateTime b;
   ZeroMemory(b);
   b.year = t.year; b.mon = 11; b.day = NyNthSunday(t.year, 11, 1); b.hour = 6;
   return utc >= StructToTime(a) && utc < StructToTime(b);
  }

// utcOffsetHours — смещение времени сервера от UTC (Exness: 0).
int NyHour(const datetime serverTime, const int utcOffsetHours = 0)
  {
   const datetime utc = serverTime - (datetime)(utcOffsetHours * 3600);
   const datetime ny  = utc - (datetime)((NyIsDst(utc) ? 4 : 5) * 3600);
   MqlDateTime t;
   TimeToStruct(ny, t);
   return t.hour;
  }

// Вход разрешён: окно выключено (start < 0) или час NY в [start, end).
bool NyHourInWindow(const datetime serverTime, const int start, const int end, const int utcOffsetHours = 0)
  {
   if(start < 0)
      return true;
   const int h = NyHour(serverTime, utcOffsetHours);
   return h >= start && h < end;
  }
#endif
