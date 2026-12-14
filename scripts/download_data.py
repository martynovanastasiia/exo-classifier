"""
Завантаження даних для дипломної роботи: мітки (NASA Exoplanet Archive) + криві блиску (MAST).

Ідея: один раз завантажити дані, зафіксувати дату/версію (snapshot) і далі
працювати лише з локальними файлами, щоб результати були відтворюваними.

Запуск (з кореня проєкту exo-classifier/):
    python scripts/download_data.py labels                       # тільки мітки (швидко)
    python scripts/download_data.py lightcurves --mission kepler --max-stars 200
    python scripts/download_data.py lightcurves --mission tess   --max-stars 200
    python scripts/download_data.py split                        # розбиття train/val/test за зорями
"""
import argparse
import hashlib
import io
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
LC_DIR = RAW / "lightcurves"
TAP = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"

QUERIES = {
    "koi": (
        "select kepid, kepoi_name, koi_disposition, koi_period, koi_time0bk, "
        "koi_duration, koi_depth from cumulative"
    ),
    "toi": (
        "select toi, tid, tfopwg_disp, pl_orbper, pl_tranmid, pl_trandurh, "
        "pl_trandep from toi"
    ),
}


def tap_query(adql: str) -> pd.DataFrame:
    r = requests.get(TAP, params={"query": adql, "format": "csv"}, timeout=120)
    r.raise_for_status()
    return pd.read_csv(io.StringIO(r.text))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download_labels():
    RAW.mkdir(parents=True, exist_ok=True)
    manifest = {"downloaded_on": date.today().isoformat(), "files": {}}

    koi = tap_query(QUERIES["koi"])
    koi = koi.rename(columns={
        "kepid": "star_id", "koi_disposition": "disposition", "koi_period": "period",
        "koi_time0bk": "t0", "koi_duration": "duration_h", "koi_depth": "depth_ppm"})
    koi["mission"] = "kepler"
    koi["label"] = koi["disposition"].map({"CONFIRMED": 1, "FALSE POSITIVE": 0})

    toi = tap_query(QUERIES["toi"])
    toi = toi.rename(columns={
        "tid": "star_id", "tfopwg_disp": "disposition", "pl_orbper": "period",
        "pl_tranmid": "t0", "pl_trandurh": "duration_h", "pl_trandep": "depth_ppm"})
    toi["mission"] = "tess"
    toi["label"] = toi["disposition"].map({"CP": 1, "KP": 1, "FP": 0, "FA": 0})

    for name, df in (("koi", koi), ("toi", toi)):
        path = RAW / f"labels_{name}.csv"
        df.to_csv(path, index=False)
        manifest["files"][path.name] = {
            "rows_total": int(len(df)),
            "rows_labeled": int(df["label"].notna().sum()),
            "class_counts": df["label"].value_counts(dropna=True).to_dict(),
            "sha256": sha256(path),
        }
        print(f"{name}: {len(df)} рядків, з мітками: {df['label'].notna().sum()}")

    (RAW / "manifest.json").write_text(json.dumps(manifest, indent=2, default=int))
    print("Знімок міток збережено в", RAW, "(manifest.json містить дату і хеші)")


def download_lightcurves(mission: str, max_stars: int, seed: int):
    import socket

    import lightkurve as lk
    import requests
    from tqdm import tqdm

    try:
        socket.gethostbyname("mast.stsci.edu")
    except OSError:
        raise SystemExit(
            "Не вдається знайти mast.stsci.edu (проблема DNS/мережі). "
            "Перевірте інтернет, VPN, DNS (8.8.8.8) або спробуйте іншу мережу.")

    labels = pd.read_csv(RAW / f"labels_{'koi' if mission == 'kepler' else 'toi'}.csv")
    labels = labels.dropna(subset=["label", "period", "t0"])
    stars = labels.drop_duplicates("star_id")
    stars = pd.concat([
        g.sample(min(len(g), max_stars // 2), random_state=seed)
        for _, g in stars.groupby("label")])
    stars = stars.sample(frac=1, random_state=seed)

    out = LC_DIR / mission
    out.mkdir(parents=True, exist_ok=True)
    prefix, author = ("KIC", "Kepler") if mission == "kepler" else ("TIC", "SPOC")

    net_fails = 0
    for sid in tqdm(stars["star_id"].astype(int)):
        f = out / f"{sid}.npz"
        if f.exists(): 
            continue
        try:
            res = lk.search_lightcurve(
                f"{prefix} {sid}",
                mission="Kepler" if mission == "kepler" else "TESS",
                author=author,
                exptime="long" if mission == "kepler" else "short")
            if len(res) == 0:
                continue
            lcs = res.download_all(flux_column="pdcsap_flux")
            lc = lcs.stitch().remove_nans()
            np.savez_compressed(f, time=lc.time.value, flux=lc.flux.value,
                                flux_err=lc.flux_err.value)
            net_fails = 0
        except requests.exceptions.ConnectionError as e:
            net_fails += 1
            print(f"мережева помилка для {sid}: {e}")
            if net_fails >= 3:
                raise SystemExit("3 мережеві помилки поспіль, зупиняюсь. "
                                 "Виправте з'єднання й запустіть команду знову "
                                 "(вже завантажені зорі буде пропущено).")
        except Exception as e:  # відсутні дані для зорі: пропускаємо
            print(f"пропуск {sid}: {e}")


def make_split(seed: int):
    from sklearn.model_selection import GroupShuffleSplit

    frames = []
    for mission in ("kepler", "tess"):
        lab = RAW / f"labels_{'koi' if mission == 'kepler' else 'toi'}.csv"
        d = LC_DIR / mission
        if not lab.exists() or not d.exists():
            continue
        df = pd.read_csv(lab).dropna(subset=["label"])
        have = {int(p.stem) for p in d.glob("*.npz")}
        frames.append(df[df["star_id"].isin(have)])
    df = pd.concat(frames, ignore_index=True)
    df["group"] = df["mission"] + "_" + df["star_id"].astype(int).astype(str)

    gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=seed)
    train_idx, rest_idx = next(gss.split(df, groups=df["group"]))
    rest = df.iloc[rest_idx]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    val_i, test_i = next(gss2.split(rest, groups=rest["group"]))
    df["split"] = "train"
    df.loc[rest.index[val_i], "split"] = "val"
    df.loc[rest.index[test_i], "split"] = "test"
    df.to_csv(ROOT / "data" / "splits.csv", index=False)
    print(df.groupby(["split", "label"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("labels")
    lc = sub.add_parser("lightcurves")
    lc.add_argument("--mission", choices=["kepler", "tess"], required=True)
    lc.add_argument("--max-stars", type=int, default=200)
    lc.add_argument("--seed", type=int, default=42)
    sp = sub.add_parser("split")
    sp.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if a.cmd == "labels":
        download_labels()
    elif a.cmd == "lightcurves":
        download_lightcurves(a.mission, a.max_stars, a.seed)
    else:
        make_split(a.seed)