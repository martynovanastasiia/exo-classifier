"""
Гібридна модель: гілка GRU (глобальний + локальний вигляд кривої) + гілка Фур'є-ознак.
Запуск (після pipeline.py preprocess і inject):
    python scripts/train_rnn.py --epochs 30 --no-synth --seed 42
    python scripts/train_rnn.py --epochs 30 --seed 42
    python scripts/train_rnn.py --epochs 30 --no-fourier --seed 42
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import ALL_FEATS, BASE_FEATS, REP, RUNS, load_all, metrics  # noqa: E402


class Hybrid(nn.Module):
    def __init__(self, n_feats, hidden=32, use_feats=True):
        super().__init__()
        self.use_feats = use_feats
        self.gru_g = nn.GRU(1, hidden, batch_first=True, bidirectional=True)
        self.gru_l = nn.GRU(1, hidden, batch_first=True, bidirectional=True)
        self.fe = nn.Sequential(nn.Linear(n_feats, 32), nn.ReLU()) if use_feats else None
        d = 4 * hidden + (32 if use_feats else 0)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(d, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, g, l, x):
        _, hg = self.gru_g(g.unsqueeze(-1))
        _, hl = self.gru_l(l.unsqueeze(-1))
        parts = [hg.transpose(0, 1).flatten(1), hl.transpose(0, 1).flatten(1)]
        if self.use_feats:
            parts.append(self.fe(x))
        return self.head(torch.cat(parts, 1)).squeeze(-1)


def main(epochs, no_fourier, no_synth, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    use_synth = not no_synth
    D = load_all(use_synth)
    feats = BASE_FEATS if no_fourier else ALL_FEATS
    cols = [ALL_FEATS.index(c) for c in feats]
    X = np.nan_to_num(D["F"][:, cols]).astype("float32")
    tr = D["split"] == "train"
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    X = (X - mu) / sd
    G, L, y = D["G"].astype("float32"), D["L"].astype("float32"), D["y"].astype("float32")
    ev = np.isin(D["split"], ["val", "test"]) & (D["synthetic"] == 0)

    T = lambda a: torch.tensor(a)
    model = Hybrid(len(cols), use_feats=True)
    opt = torch.optim.Adam(model.parameters(), 1e-3, weight_decay=1e-4)
    pos_w = torch.tensor((1 - y[tr].mean()) / max(y[tr].mean(), 1e-6))
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    idx = np.where(tr)[0]
    for ep in range(epochs):
        model.train(); np.random.shuffle(idx)
        for i in range(0, len(idx), 32):
            b = idx[i:i + 32]
            opt.zero_grad()
            loss = lossf(model(T(G[b]), T(L[b]), T(X[b])), T(y[b]))
            loss.backward(); opt.step()
        if (ep + 1) % 5 == 0:
            print(f"епоха {ep + 1}/{epochs}, loss={loss.item():.3f}")

    model.eval()
    with torch.no_grad():
        p = torch.sigmoid(model(T(G[ev]), T(L[ev]), T(X[ev]))).numpy()

    m = metrics(y[ev].astype(int), p)
    base_name = "GRU + базові ознаки" if no_fourier else "GRU + Фур'є-ознаки"
    suffix = " (без синтетики)" if no_synth else " (+ синтетика batman)"
    name = base_name + suffix

    row = {"модель": name, **{k: round(float(v), 3) for k, v in m.items()}}
    print(pd.DataFrame([row]).to_string(index=False))

    REP.mkdir(exist_ok=True)
    RUNS.mkdir(exist_ok=True)
    for target_file in [REP / "results_rnn.csv", RUNS / f"rnn_seed{seed}.csv"]:
        old = pd.read_csv(target_file) if target_file.exists() else pd.DataFrame()
        pd.concat([old[old["модель"] != name] if len(old) else old, pd.DataFrame([row])]).to_csv(target_file, index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--no-fourier", action="store_true")
    ap.add_argument("--no-synth", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    main(a.epochs, a.no_fourier, a.no_synth, a.seed)