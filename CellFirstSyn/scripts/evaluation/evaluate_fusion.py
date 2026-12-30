"""Combine aligned branch predictions on their original evaluation scale."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


def load_predictions(path: Path, branch: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"sample_id", "y_true", "y_pred"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if frame["sample_id"].isna().any() or frame["sample_id"].duplicated().any():
        raise ValueError(f"{path}: sample_id must be present and unique")
    frame = frame[["sample_id", "y_true", "y_pred"]].copy()
    frame["sample_id"] = frame["sample_id"].astype(str)
    return frame.rename(columns={"y_true": f"y_true_{branch}", "y_pred": f"y_pred_{branch}"})


def combine(dc_path: Path, cf_path: Path) -> tuple[pd.DataFrame, dict]:
    dc = load_predictions(dc_path, "dc")
    cf = load_predictions(cf_path, "cf")
    merged = dc.merge(cf, on="sample_id", how="outer", validate="one_to_one", indicator=True)
    if not (merged["_merge"] == "both").all():
        raise ValueError("The two branches do not contain identical sample IDs")
    y_dc = merged["y_true_dc"].to_numpy(dtype=float)
    y_cf = merged["y_true_cf"].to_numpy(dtype=float)
    p_dc = merged["y_pred_dc"].to_numpy(dtype=float)
    p_cf = merged["y_pred_cf"].to_numpy(dtype=float)
    if not all(np.isfinite(a).all() for a in (y_dc, y_cf, p_dc, p_cf)):
        raise ValueError("Targets and predictions must be finite")
    if not np.allclose(y_dc, y_cf, rtol=0, atol=1e-6):
        raise ValueError("The two branches use different evaluation targets")
    pred = 0.5 * p_dc + 0.5 * p_cf
    error = pred - y_dc
    result = pd.DataFrame({"sample_id": merged["sample_id"], "y_true": y_dc, "y_pred": pred})
    pcc = float(pearsonr(y_dc, pred).statistic) if len(result) > 1 else float("nan")
    scc = float(spearmanr(y_dc, pred).statistic) if len(result) > 1 else float("nan")
    metrics = {
        "n": len(result),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(np.abs(error))),
        "pcc": pcc if np.isfinite(pcc) else None,
        "scc": scc if np.isfinite(scc) else None,
    }
    return result, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dcfirst", type=Path, required=True, help="DCFirst OOF CSV")
    parser.add_argument("--full-cfgraph", type=Path, required=True, help="Full-CFGraph OOF CSV")
    parser.add_argument("--output", type=Path, required=True, help="Fused prediction CSV")
    args = parser.parse_args()
    result, metrics = combine(args.dcfirst, args.full_cfgraph)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    args.output.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
