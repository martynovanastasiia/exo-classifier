"""
Конвеєр для дипломної роботи: EDA -> обробка -> ін'єкція синтетичних транзитів (Мандель-Агол) -> класифікація.

Запуск з кореня проєкту (після download_data.py split):
    python scripts/pipeline.py eda
    python scripts/pipeline.py preprocess
    python scripts/pipeline.py train --no-synth --seed 42
    python scripts/pipeline.py inject --n 1000 --seed 42
    python scripts/pipeline.py train --seed 42
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
REP = ROOT / "reports"
RUNS = REP / "runs"
G_BINS, L_BINS = 201, 61  # глобальний і локальний вигляд

BASE_FEATS = ["log_period", "dur_over_period", "local_min", "local_std", "global_min"]
FOURIER_FEATS = ["ls_power", "ls_snr", "ls_period_ratio", "spec_entropy",
                 "h1", "h2", "h3", "h4", "h5", "h2_over_h1"]
ALL_FEATS = BASE_FEATS + FOURIER_FEATS


# ---------- допоміжні функції обробки ----------
def load_lc(mission, sid):
    d = np.load(RAW / "lightcurves" / mission / f"{int(sid)}.npz")
    t, f = d["time"].astype(float), d["flux"].astype(float)
    ok = np.isfinite(t) & np.isfinite(f)
    t, f = t[ok], f[ok]
    o = np.argsort(t)
    return t[o], f[o]


def detrend(t, f, window_days=1.5):
    """Нормалізація + прибирання повільного тренду бігучою медіаною та викидів (спалахів)."""
    f = f / np.nanmedian(f)
    cad = np.median(np.diff(t)) if len(t) > 1 else 1.0
    w = int(max(5, min(len(f) // 2 * 2 - 1, window_days / cad)))
    trend = pd.Series(f).rolling(w, center=True, min_periods=1).median().values
    flat = f / trend
    s = 1.4826 * np.median(np.abs(flat - np.median(flat))) + 1e-12
    keep = flat < 1 + 5 * s  # прибираємо лише верхні викиди, провали (транзити) залишаємо
    return t[keep], flat[keep]


def bin_curve(phase, flux, n_bins, lo, hi):
    edges = np.linspace(lo, hi, n_bins + 1)
    idx = np.clip(np.digitize(phase, edges) - 1, 0, n_bins - 1)
    out = np.full(n_bins, np.nan)
    for b in range(n_bins):
        m = idx == b
        if m.any():
            out[b] = np.median(flux[m])
    ok = np.isfinite(out)
    if ok.sum() < 3:
        return None
    centers = (edges[:-1] + edges[1:]) / 2
    return np.interp(centers, centers[ok], out[ok])


def fold(t, f, period, t0, dur_h):
    phase = ((t - t0 + 0.5 * period) % period) / period - 0.5
    g = bin_curve(phase, f, G_BINS, -0.5, 0.5)
    w = min(0.5, 3 * (dur_h / 24) / period)
    m = np.abs(phase) <= w
    l = bin_curve(phase[m], f[m], L_BINS, -w, w) if m.sum() > 5 else None
    if g is None or l is None:
        return None
    sc = lambda x: np.clip((x - 1.0) * 1000, -50, 50)  # у проміле (ppt)
    return sc(g), sc(l)


def spectral_features(t, f, period):
    from astropy.timeseries import LombScargle
    n = len(t)
    idx = np.linspace(0, n - 1, min(n, 4000)).astype(int)
    tt, ff = t[idx], f[idx]
    base = tt.max() - tt.min()
    fmax, fmin = 1 / 0.5, 1 / min(max(base / 2, 1.0), 100.0)
    freq, power = LombScargle(tt, ff).autopower(
        minimum_frequency=fmin, maximum_frequency=fmax, samples_per_peak=5)
    k = int(np.argmax(power))
    p = power / (power.sum() + 1e-12)
    entropy = float(-(p * np.log(p + 1e-12)).sum() / np.log(len(p)))
    return float(power[k]), float(power[k] / (np.median(power) + 1e-12)), \
        float(np.log((1 / freq[k]) / period)), entropy


def make_features(t, f, g, l, period, dur_h):
    amp = np.abs(np.fft.rfft(g - g.mean()))[1:6] / len(g)  # амплітуди перших 5 гармонік
    lsp, lssnr, lsr, ent = spectral_features(t, f, period)
    return [np.log10(period), (dur_h / 24) / period, float(l.min()), float(l.std()),
            float(g.min()), lsp, lssnr, lsr, ent, *map(float, amp),
            float(amp[1] / (amp[0] + 1e-9))]


def process(t, f, period, t0, dur_h):
    t, f = detrend(t, f)
    if len(t) < 50:
        return None
    r = fold(t, f, period, t0, dur_h)
    if r is None:
        return None
    g, l = r
    return g, l, make_features(t, f, g, l, period, dur_h)


def fix_t0(mission, t0):
    return t0 - 2457000 if (mission == "tess" and t0 > 2.4e6) else t0


def mandel_agol(t, period, t0, dur_h, depth, inc=89.5):
    """Фізична модель транзиту Манделя-Агола через batman із потемнінням до краю диска зорі."""
    import batman
    rp = float(np.sqrt(depth))  # Rp / R*
    dur_days = dur_h / 24.0
    # Наближення великої півосі (a / R*) з геометрії кругової орбіти
    sin_term = np.sin(np.pi * dur_days / period)
    cos_inc = np.cos(np.radians(inc))
    a_rs = np.sqrt(max(((1.0 + rp) ** 2 - cos_inc ** 2) / (sin_term ** 2 + 1e-12) + cos_inc ** 2, 1.5))

    params = batman.TransitParams()
    params.t0 = t0
    params.per = period
    params.rp = rp
    params.a = float(a_rs)
    params.inc = inc
    params.ecc = 0.0
    params.w = 90.0
    params.u = [0.3, 0.2]          # коефіцієнти квадратичного потемніння до краю диска
    params.limb_dark = "quadratic"

    m = batman.TransitModel(params, np.ascontiguousarray(t, dtype=np.float64))
    return m.light_curve(params)


# ---------- команди ----------
def cmd_eda():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    REP.mkdir(exist_ok=True)
    df = pd.read_csv(ROOT / "data" / "splits.csv")
    print(df.groupby(["mission", "split", "label"]).size().unstack(fill_value=0))
    ax = df.groupby(["mission", "label"]).size().unstack(fill_value=0).plot.bar(rot=0)
    ax.set_title("Розподіл класів (1 - планета, 0 - хибний сигнал)")
    plt.tight_layout(); plt.savefig(REP / "eda_classes.png", dpi=150); plt.close()

    fig, axs = plt.subplots(2, 3, figsize=(14, 6))
    for row, lab in enumerate([1, 0]):
        sub = df[df.label == lab].head(3)
        for ax, (_, r) in zip(axs[row], sub.iterrows()):
            try:
                t, f = load_lc(r.mission, r.star_id)
                t, f = detrend(t, f)
                ax.plot(t, f, ".", ms=1)
                ax.set_title(f"{r.mission} {int(r.star_id)} клас={lab}", fontsize=9)
            except Exception:
                pass
    plt.tight_layout(); plt.savefig(REP / "eda_examples.png", dpi=150); plt.close()
    print("Графіки збережено в", REP)


def cmd_preprocess():
    PROC.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / "data" / "splits.csv").sort_values("group")
    G, L, F, rows = [], [], [], []
    cache_key, cache = None, None
    for _, r in df.iterrows():
        try:
            if cache_key != r.group:
                cache = load_lc(r.mission, r.star_id); cache_key = r.group
            t, f = cache
            res = process(t, f, r.period, fix_t0(r.mission, r.t0), r.duration_h)
            if res is None:
                continue
            G.append(res[0]); L.append(res[1]); F.append(res[2])
            rows.append((r.label, r.split, r.group, 0))
        except Exception as e:
            print("пропуск", r.group, e)
    save_dataset(G, L, F, rows)


def save_dataset(G, L, F, rows, name="dataset.npz"):
    y, sp, grp, syn = map(np.array, zip(*rows))
    np.savez_compressed(PROC / name, G=np.array(G), L=np.array(L), F=np.array(F),
                        y=y.astype(int), split=sp, group=grp, synthetic=syn.astype(int))
    (PROC / "feature_names.json").write_text(json.dumps(ALL_FEATS))
    print(f"Збережено {len(y)} прикладів у {name}:",
          pd.Series(list(zip(sp, y))).value_counts().to_dict())


def cmd_inject(n, seed):
    """Накладаємо фізичні транзити Манделя-Агола на справжні криві блиску (лише train)."""
    rng = np.random.default_rng(seed)
    df = pd.read_csv(ROOT / "data" / "splits.csv")
    pool = df[(df.split == "train") & (df.label == 0)].drop_duplicates("group")
    G, L, F, rows = [], [], [], []
    tries = 0
    while len(G) < n and tries < n * 5 and len(pool):
        tries += 1
        r = pool.iloc[rng.integers(len(pool))]
        try:
            t, f = load_lc(r.mission, r.star_id)
            f = f / np.nanmedian(f)
            P = float(np.exp(rng.uniform(np.log(1.0), np.log(30.0))))
            dur = 2.5 * (P / 10) ** (1 / 3) * rng.uniform(0.7, 1.3)
            # Реалістичні глибини транзитів (від надземель ~500 ppm до гарячих юпітерів ~1.5%)
            depth = float(np.exp(rng.uniform(np.log(5e-4), np.log(1.5e-2))))
            inc = float(rng.uniform(87.5, 90.0))
            t0 = t.min() + rng.uniform(0, P)
            flux_syn = f * mandel_agol(t, P, t0, dur, depth, inc=inc)
            res = process(t, flux_syn, P, t0, dur)
            if res is None:
                continue
            G.append(res[0]); L.append(res[1]); F.append(res[2])
            rows.append((1, "train", f"synthetic_{len(G)}", 1))
        except Exception as e:
            print("пропуск", r.group, e)
    save_dataset(G, L, F, rows, name="synthetic.npz")


def load_all(use_synth=True):
    d = np.load(PROC / "dataset.npz", allow_pickle=True)
    out = {k: d[k] for k in d.files}
    s = PROC / "synthetic.npz"
    if use_synth and s.exists():
        e = np.load(s, allow_pickle=True)
        for k in out:
            out[k] = np.concatenate([out[k], e[k]])
    return out


def metrics(y, p, thr=0.5):
    from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                                 recall_score, roc_auc_score, matthews_corrcoef)
    yh = (p >= thr).astype(int)
    ok = len(set(y)) > 1
    return dict(precision=precision_score(y, yh, zero_division=0),
                recall=recall_score(y, yh, zero_division=0),
                f1=f1_score(y, yh, zero_division=0), mcc=matthews_corrcoef(y, yh),
                roc_auc=roc_auc_score(y, p) if ok else np.nan,
                pr_auc=average_precision_score(y, p) if ok else np.nan)


def cmd_train(seed, use_synth=True):
    from sklearn.ensemble import RandomForestClassifier
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import PrecisionRecallDisplay
    REP.mkdir(exist_ok=True)
    RUNS.mkdir(exist_ok=True)
    rows, fig_ax = [], plt.subplots()[1]

    configs = [("базові ознаки, без синтетики", BASE_FEATS, False),
               ("+ Фур'є-ознаки, без синтетики", ALL_FEATS, False)]
    if use_synth:
        configs.append(("+ Фур'є-ознаки + синтетика (batman)", ALL_FEATS, True))

    for name, feats, synth in configs:
        D = load_all(synth)
        cols = [ALL_FEATS.index(c) for c in feats]
        X = np.nan_to_num(D["F"][:, cols])
        tr = D["split"] == "train"
        te = np.isin(D["split"], ["val", "test"]) & (D["synthetic"] == 0)
        if len(set(D["y"][tr])) < 2 or te.sum() == 0:
            print("недостатньо даних для", name); continue
        clf = RandomForestClassifier(300, class_weight="balanced", random_state=seed, n_jobs=-1)
        clf.fit(X[tr], D["y"][tr])
        p = clf.predict_proba(X[te])[:, 1]
        m = metrics(D["y"][te], p)
        rows.append({"модель": f"RandomForest: {name}", **{k: round(v, 3) for k, v in m.items()}})
        if len(set(D["y"][te])) > 1:
            PrecisionRecallDisplay.from_predictions(D["y"][te], p, ax=fig_ax, name=name)

    res = pd.DataFrame(rows)
    print(res.to_string(index=False))
    res.to_csv(REP / "results_baseline.csv", index=False)
    res.to_csv(RUNS / f"baseline_seed{seed}.csv", index=False)
    fig_ax.set_title("Крива precision-recall (val+test)")
    fig_ax.figure.savefig(REP / "pr_curve.png", dpi=150)
    plt.close()
    print("Результати збережено в", REP, "та", RUNS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("eda"); sub.add_parser("preprocess")
    i = sub.add_parser("inject")
    i.add_argument("--n", type=int, default=1000)
    i.add_argument("--seed", type=int, default=42)
    t = sub.add_parser("train")
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--no-synth", action="store_true")
    a = ap.parse_args()
    if a.cmd == "eda":
        cmd_eda()
    elif a.cmd == "preprocess":
        cmd_preprocess()
    elif a.cmd == "inject":
        cmd_inject(a.n, a.seed)
    else:
        cmd_train(a.seed, use_synth=not a.no_synth)