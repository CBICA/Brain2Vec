"""Compare predictions vs ground truth brain age CSVs: MAE, MSE, R2 + plots.

Usage:
    python eval_brain_age.py --pred attentive_pooling_preds.csv --gt ground_truth.csv
    python eval_brain_age.py --pred preds.csv --gt gt.csv --out results/attentive
    # defaults: pred column "Prediction", ground truth column "Age" (override with --pred-col / --gt-col)
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="CSV with predictions")
    ap.add_argument("--gt", required=True, help="CSV with ground truth")
    ap.add_argument("--id-col", default="MRID")
    ap.add_argument("--pred-col", default="Prediction")
    ap.add_argument("--gt-col", default="Age")
    ap.add_argument("--out", default="brain_age_eval", help="output prefix")
    ap.add_argument("--title", default="Brain age prediction")
    args = ap.parse_args()

    pred = pd.read_csv(args.pred)[[args.id_col, args.pred_col]].rename(columns={args.pred_col: "pred"})
    gt = pd.read_csv(args.gt)[[args.id_col, args.gt_col]].rename(columns={args.gt_col: "true"})

    df = pred.merge(gt, on=args.id_col, how="inner")
    df = df.dropna(subset=["pred", "true"]).drop_duplicates(args.id_col)

    print(f"pred rows: {len(pred)} | gt rows: {len(gt)} | matched: {len(df)}")
    if len(df) < min(len(pred), len(gt)):
        print(f"WARNING: {min(len(pred), len(gt)) - len(df)} IDs unmatched / NaN / duplicated")

    y, p = df["true"].to_numpy(float), df["pred"].to_numpy(float)
    err = p - y

    mae = mean_absolute_error(y, p)
    mse = mean_squared_error(y, p)
    r2 = r2_score(y, p)
    r, _ = pearsonr(y, p)

    print(f"MAE : {mae:.4f}")
    print(f"MSE : {mse:.4f}")
    print(f"RMSE: {np.sqrt(mse):.4f}")
    print(f"R2  : {r2:.4f}")
    print(f"Pearson r: {r:.4f} | bias (mean err): {err.mean():.4f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [{"MAE": mae, "MSE": mse, "RMSE": np.sqrt(mse), "R2": r2, "Pearson_r": r, "bias": err.mean(), "n": len(df)}]
    ).to_csv(f"{out}_metrics.csv", index=False)
    df.assign(error=err).to_csv(f"{out}_merged.csv", index=False)

    lo, hi = min(y.min(), p.min()) - 2, max(y.max(), p.max()) + 2
    fig, ax = plt.subplots(2, 2, figsize=(12, 10))

    # 1) predicted vs true
    a = ax[0, 0]
    a.scatter(y, p, s=14, alpha=0.6)
    a.plot([lo, hi], [lo, hi], "k--", lw=1, label="y = x")
    m, c = np.polyfit(y, p, 1)
    a.plot([lo, hi], [m * lo + c, m * hi + c], "r-", lw=1.2, label=f"fit (slope={m:.2f})")
    a.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="Chronological age", ylabel="Predicted age", title="Predicted vs true")
    a.text(0.04, 0.96, f"MAE={mae:.2f}\nMSE={mse:.2f}\nR²={r2:.3f}\nr={r:.3f}\nn={len(df)}",
           transform=a.transAxes, va="top", bbox=dict(boxstyle="round", fc="white", alpha=0.8))
    a.legend(loc="lower right")
    a.set_aspect("equal")

    # 2) residuals vs true age
    a = ax[0, 1]
    a.scatter(y, err, s=14, alpha=0.6)
    a.axhline(0, color="k", ls="--", lw=1)
    mc, cc = np.polyfit(y, err, 1)
    a.plot([y.min(), y.max()], [mc * y.min() + cc, mc * y.max() + cc], "r-", lw=1.2,
           label=f"trend (slope={mc:.2f})")
    a.set(xlabel="Chronological age", ylabel="Error (pred - true)", title="Residuals vs age")
    a.legend()

    # 3) error histogram
    a = ax[1, 0]
    a.hist(err, bins=30, edgecolor="k", alpha=0.8)
    a.axvline(0, color="k", ls="--", lw=1)
    a.axvline(err.mean(), color="r", lw=1.2, label=f"mean={err.mean():.2f}")
    a.set(xlabel="Error (pred - true)", ylabel="Count", title="Error distribution")
    a.legend()

    # 4) Bland-Altman
    a = ax[1, 1]
    mean_ = (y + p) / 2
    sd = err.std(ddof=1)
    a.scatter(mean_, err, s=14, alpha=0.6)
    a.axhline(err.mean(), color="r", lw=1.2, label=f"bias={err.mean():.2f}")
    a.axhline(err.mean() + 1.96 * sd, color="gray", ls="--", label="±1.96 SD")
    a.axhline(err.mean() - 1.96 * sd, color="gray", ls="--")
    a.set(xlabel="Mean of true & predicted", ylabel="Error (pred - true)", title="Bland-Altman")
    a.legend()

    fig.suptitle(args.title, fontsize=14)
    fig.tight_layout()
    fig.savefig(f"{out}_plots.png", dpi=200)
    print(f"Saved: {out}_plots.png, {out}_metrics.csv, {out}_merged.csv")
    plt.show()


if __name__ == "__main__":
    main()
