"""Разбор кирпичиков по предрегистрации 2026-12-31-author-bricks. python3 analyze.py --dir ПАПКА_С_PKL"""
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from bricks_scan import BR, SPREAD, TFS  # noqa: E402
from math import erfc, sqrt
SETS = {1: "модель scalping_lab", 2: "совпадение зон", 3: "инверсия+сессия", 4: "Silver Bullet", 5: "Лондон снял Азию", 6: "NY снял Лондон", 7: "вчерашний край+зона", 8: "сверху вниз", 9: "дневная сторона, дёшево", 10: "SMT",
        11: "лестница стопов", 12: "MMXM", 13: "откат по тренду", 14: "тихое+снятие", 15: "нерастянутый+зона", 16: "тихое+инверсия"}


def combo(k, a):
    z = a.z1 | a.z2; kz = a.ldn | a.ny
    return {1: z & (a.sess | a.old) & a.disp & kz & a.dol, 2: a.conf2 & z & kz & a.dol, 3: a.ifvg & a.sess & a.hasfvg, 4: a.sb & a.hasfvg & a.dol, 5: a.asw & a.ldn & a.dol, 6: a.lsw & a.ny & a.dol, 7: a.pdl & a.z2,
            8: a.d1s & a.h4s & a.h1s & a.sess, 9: a.d1s & a.disc & a.mid0 & a.sess & kz, 10: a.smt & a.sess & kz, 11: a.lrl & a.dol & a.z1 & a.disp, 12: a.z2 & a.multi & a.disp & a.disc & a.dol, 13: a.d1s & a.h4s & a.z2 & a.shallow,
            14: a.quiet & a.sess & a.disp & a.d1s, 15: a.calm & a.z2 & a.d1s, 16: a.quiet & a.ifvg}[k]


def tstat(v, mo):
    """среднее и t с ошибкой по месяцам"""
    v, mo = np.asarray(v, float), np.asarray(mo); ok = np.isfinite(v); v, mo = v[ok], mo[ok]
    if len(v) < 20: return np.nan, np.nan, len(v)
    m = v.mean(); g = np.bincount(mo - mo.min(), v - m); return m, m / max(np.sqrt((g ** 2).sum()) / len(v), 1e-12), len(v)


def diff(v, mo, k):
    a, b = tstat(v[k], mo[k]), tstat(v[~k], mo[~k])
    if not np.isfinite(a[1] * b[1]): return np.nan, np.nan
    d = a[0] - b[0]; return d, d / np.hypot(a[0] / a[1] if a[1] else np.inf, b[0] / b[1] if b[1] else np.inf)


p1 = lambda t: .5 * erfc(t / sqrt(2)) if np.isfinite(t) else 1.


def load(d):
    A = pd.concat([pd.read_pickle(f"{d}/{s}_{t}.pkl") for s in SPREAD for t in TFS], ignore_index=True); A["y"] = A.time.dt.year; A["mo"] = A.y * 12 + A.time.dt.month
    A["per"] = np.select([A.y <= 2022, A.y <= 2025], ["conf", "sel"], "last"); return A


def model(A, y, w=None, l2=30.):
    """ридж-логистика (y — 0/1) или ридж (y — число) на кирпичиках, их парах с местом/временем и ТФ"""
    X = feats(A); mu, sd = X.mean(0), X.std(0) + 1e-9; Z = np.c_[np.ones(len(X)), (X - mu) / sd]; P = l2 * np.eye(Z.shape[1]); P[0, 0] = 0
    if set(np.unique(y)) <= {0., 1.}:
        b = np.zeros(Z.shape[1]); w = np.where(y == 1, (y == 0).sum() / max((y == 1).sum(), 1), 1.); w = w / w.mean()
        for _ in range(25):
            q = 1 / (1 + np.exp(-Z @ b)); W = w * q * (1 - q); b += np.linalg.solve(Z.T @ (Z * W[:, None]) + P, Z.T @ (w * (y - q)) - P @ b)
    else: b = np.linalg.solve(Z.T @ Z + P * 30, Z.T @ np.clip(y, -3, 8))
    return lambda B: np.c_[np.ones(len(B)), (feats(B) - mu) / sd] @ b


def feats(A):
    B = A[BR].to_numpy(float); k = {n: i for i, n in enumerate(BR)}; pairs = [(i, j) for i in ("z1", "z2", "sess", "disp", "ldn", "ny", "conf2", "ifvg", "d1s", "quiet") for j in BR if j > i]
    C = np.column_stack([B[:, k[i]] * B[:, k[j]] for i, j in pairs]); num = np.column_stack([np.clip(A.retr, 0, 1), np.clip(A.leg, 0, 12), np.clip(A.box6, 0, 8), np.clip(A.mv24, -10, 10), np.minimum(A.nsw, 10)])
    return np.nan_to_num(np.c_[B, C, num])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--labels"); a = ap.parse_args(); A = load(a.dir); print("мест", len(A), A.groupby("per").size().to_dict())
    print("\n## Основа: все места с грамматикой автора, R после издержек и минус контроль")
    for tf in TFS:
        for ex in "AFX":
            s = []
            for per in ("sel", "conf", "last"):
                q = A[(A.tf == tf) & (A.per == per)]; m, t, n = tstat(q["R" + ex], q.mo); m2, t2, _ = tstat(q["R" + ex] - q["C" + ex], q.mo); s.append(f"{per}: n={n} R {m:+.3f}, над контролем {m2:+.3f} (t {t2:+.1f})")
            print(f"M{tf} {ex} | " + " | ".join(s))
    print("\n## Кирпичики (выход A, R минус контроль, с признаком против без)"); C = []
    for tf in TFS:
        q = A[(A.tf == tf) & A.RA.notna() & A.CA.notna()]
        for b in BR:
            r = [diff((x := q[q.per == per]).RA.to_numpy() - x.CA.to_numpy(), x.mo.to_numpy(), x[b].to_numpy(bool)) for per in ("sel", "conf", "last")]; C.append((tf, b, *r[0], *r[1], *r[2]))
    C = pd.DataFrame(C, columns="tf b d1 t1 d2 t2 d3 t3".split()); S = C[C.t1.abs() >= 2]; k = len(S); print(f"прошли отбор {k} из {len(C)} (случайно ждали {len(C) * .0455:.0f}); порог подтверждения p ≤ {.05 / max(k, 1):.4f}")
    S = S.assign(p2=[p1(t2 * np.sign(t1)) for t1, t2 in zip(S.t1, S.t2)]); print(S.sort_values("p2").round(4).to_string(index=False)); C.to_csv(f"{a.dir}/bricks.csv", index=False)
    print("\n## Связки")
    for k in SETS:
        m = combo(k, A) & (A.sym != "XAUUSD" if k == 10 else True); best = None
        for tf in TFS:
            for ex in "AFX":
                q = A[m & (A.tf == tf) & (A.per == "sel")]; mm, t, n = tstat(q["R" + ex] - q["C" + ex], q.mo); r = q["R" + ex].mean()
                if n >= 150 and r > 0 and np.isfinite(t) and (best is None or t > best[0]): best = (t, tf, ex, n, r, mm)
        if best is None: print(f"{k:2d} {SETS[k]:26s} на отборе ни одна ячейка не в плюсе после издержек"); continue
        t, tf, ex, n, r, mm = best; s = f"{k:2d} {SETS[k]:26s} M{tf} {ex} отбор n={n} R {r:+.3f} над контр. {mm:+.3f} t {t:+.1f}"
        for per in ("conf", "last"):
            q = A[m & (A.tf == tf) & (A.per == per)]; mm, t, n = tstat(q["R" + ex] - q["C" + ex], q.mo); s += f" | {per} n={n} R {q['R' + ex].mean():+.3f} над контр. {mm:+.3f} p {p1(t):.4f}"
        y = A[m & (A.tf == tf)].groupby("y")["R" + ex].sum(); print(s + f" | лет в плюсе {(y > 0).sum()} из {len(y)}")
    print("\n## Сборка всех кирпичиков")
    A["pub"] = 0.
    if a.labels: A.loc[pd.read_pickle(a.labels), "pub"] = 1.
    for nm, tr, y in (("глаз автора", A[A.per == "sel"], lambda q: q["pub"].to_numpy()), ("учится на R", A[(A.per == "sel") & A.RA.notna() & A.CA.notna()], lambda q: (q.RA - q.CA).to_numpy())):
        if nm == "глаз автора" and not a.labels: continue
        f = model(tr, y(tr)); sc = f(A)
        for per in ("sel", "conf", "last"):
            out = []
            for tf in TFS:
                g = (A.tf == tf) & (A.per == per) & A.RA.notna() & A.CA.notna(); q = A[g]; z = sc[g.to_numpy()]; q = q[z >= np.quantile(z, .95)]; m, t, n = tstat(q.RA, q.mo); m2, t2, _ = tstat(q.RA - q.CA, q.mo); out.append(f"M{tf} n={n} R {m:+.3f} над контр. {m2:+.3f} p {p1(t2):.4f}")
            print(f"{nm} {per}: " + " | ".join(out))


if __name__ == "__main__": main()
