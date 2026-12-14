import glob
import pandas as pd

def read_csv_safe(path):
    try:
        return pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="cp1251")

for pat, out in [("reports/runs/baseline_seed*.csv", "reports/summary_baseline.csv"),
                 ("reports/runs/rnn_seed*.csv", "reports/summary_rnn.csv")]:
    files = sorted(glob.glob(pat))
    if not files:
        print(f"Не знайдено файлів за шаблоном {pat}")
        continue
    df = pd.concat([read_csv_safe(f) for f in files], ignore_index=True)
    g = df.groupby("модель", sort=False).agg(["mean", "std"]).round(3)
    g.to_csv(out, encoding="utf-8-sig")
    print(g.to_string(), "\n")
