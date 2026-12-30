"""Five-fold NCI-ALMANAC regression with the CellFirstSyn model branches.

Trains DCFirst and Full-CFGraph independently, then computes the frozen
0.5/0.5 DCFirst/Full-CFGraph prediction. Checkpoints are never overwritten.
"""

import argparse
import importlib.util
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, train_test_split
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parent


def import_script(name, filename):
    path = ROOT / "scripts" / "cfgraph" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dc = import_script("nci_dc", "train_dcfirst_morgan_expression_pairout_v1.py")
cf = import_script("nci_cf", "train_full_cfgraph_v0.py")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_splits(samples, protocol, seed):
    """Shared sample indices for the CellFirstSyn NCI experiments."""
    if protocol == "pairout":
        outer = GroupKFold(n_splits=5).split(samples, groups=samples.pair_key)
    elif protocol == "random":
        outer = KFold(n_splits=5, shuffle=True, random_state=seed).split(samples)
    else:
        raise ValueError(protocol)
    splits = []
    for fold, (train_val_idx, test_idx) in enumerate(outer):
        if protocol == "pairout":
            inner = GroupShuffleSplit(n_splits=1, test_size=0.1,
                                      random_state=seed + fold)
            train_local, val_local = next(inner.split(
                samples.iloc[train_val_idx], groups=samples.iloc[train_val_idx].pair_key))
            train_idx, val_idx = train_val_idx[train_local], train_val_idx[val_local]
            groups = [set(samples.iloc[idx].pair_key) for idx in
                      (train_idx, val_idx, test_idx)]
            if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
                raise RuntimeError(f"Pair leakage in fold {fold}")
        else:
            train_idx, val_idx = train_test_split(
                train_val_idx, test_size=0.1, random_state=seed + fold, shuffle=True)
        if len(set(train_idx) & set(val_idx)) or len(set(train_idx) & set(test_idx)) or len(set(val_idx) & set(test_idx)):
            raise RuntimeError(f"Sample leakage in fold {fold}")
        splits.append((np.asarray(train_idx), np.asarray(val_idx), np.asarray(test_idx)))
    return splits


def load_frozen_splits(samples, protocol, seed):
    """Load archived-OOF-matched test folds and reconstructed inner roles."""
    if seed != 2024:
        raise ValueError("Frozen NCI splits require seed 2024")
    directory = ROOT / "splits" / "NCI_ALMANAC"
    path = directory / f"nci_{protocol}_cv_roles.csv.gz"
    roles = pd.read_csv(path)
    outer = pd.read_csv(directory / f"nci_{protocol}_outer_fold_assignments.csv")
    if len(samples) != 74139 or len(roles) != 5 * len(samples):
        raise ValueError("Frozen split size differs from prepared NCI data")
    if not np.array_equal(outer.sample_id.to_numpy(), samples.sample_id.to_numpy()):
        raise ValueError("Frozen outer sample order differs from prepared NCI data")
    result = []
    for fold in range(5):
        block = roles.loc[roles.fold == fold]
        if not np.array_equal(block.sample_id.to_numpy(), samples.sample_id.to_numpy()):
            raise ValueError(f"Fold {fold}: sample order differs from prepared data")
        indices = tuple(block.loc[block.role == role]
                        .sort_values("role_order").sample_id.to_numpy()
                        for role in ("train", "val", "test"))
        if sum(len(index) for index in indices) != len(samples):
            raise ValueError(f"Fold {fold}: invalid role coverage")
        if not np.array_equal(np.sort(indices[2]),
                              outer.loc[outer.fold == fold, "sample_id"].to_numpy()):
            raise ValueError(f"Fold {fold}: test roles differ from frozen outer assignments")
        if protocol == "pairout":
            groups = [set(samples.iloc[index].pair_key) for index in indices]
            if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
                raise ValueError(f"Fold {fold}: unordered drug-pair leakage")
        result.append(indices)
    return result


def load_assets(prepared):
    data = np.load(prepared / "assets.npz", allow_pickle=False)
    samples = pd.read_csv(prepared / "samples.csv.gz",
                          dtype={"drug_a": str, "drug_b": str, "cell_line": str,
                                 "pair_key": str})
    if samples.sample_id.tolist() != list(range(len(samples))):
        raise ValueError("sample_id must be 0..N-1 in prepared order")
    if samples.duplicated(["drug_a", "drug_b", "cell_line"]).any():
        raise ValueError("Duplicate unordered drug-pair/cell sample")
    morgan = data["morgan"].astype(np.float32)
    expression = data["expression"].astype(np.float32)
    graph_assets = {key: data[key] for key in ("node_features", "edge_index", "edge_attr")}
    graph_extras = {key: data[key] for key in ("padded_index", "valid_mask", "distance_bucket")}
    if morgan.shape[1] != 2048 or expression.shape[1] != 651:
        raise ValueError("Expected 2048-bit Morgan and 651 COSMIC expression features")
    if len(morgan) != len(data["drug_ids"]) or len(expression) != len(data["cell_ids"]):
        raise ValueError("Feature row identity mismatch")
    if samples.drug_a_idx.max() >= len(morgan) or samples.drug_b_idx.max() >= len(morgan):
        raise ValueError("Drug index out of bounds")
    if samples.cell_idx.max() >= len(expression):
        raise ValueError("Cell index out of bounds")
    return samples, morgan, expression, graph_assets, graph_extras


def fold_expression(expression, train_cell_indices):
    unique_cells = np.unique(train_cell_indices)
    mean = expression[unique_cells].mean(axis=0)
    sd = expression[unique_cells].std(axis=0)
    sd = np.where(sd > 1e-6, sd, 1.0)
    return ((expression - mean) / sd).astype(np.float32)


def make_model(kind, morgan, expression, graph_assets, graph_extras):
    if kind == "dcfirst":
        return dc.DCFirstMorganExpression(morgan, expression)
    if kind == "fullgraph":
        return cf.FullCFGraphV0(morgan, expression, graph_assets, graph_extras)
    raise ValueError(kind)


def make_loader(samples, row_indices, y_mean, y_sd, batch_size, shuffle):
    part = samples.iloc[row_indices]
    dataset = TensorDataset(
        torch.as_tensor(part.drug_a_idx.to_numpy(), dtype=torch.long),
        torch.as_tensor(part.drug_b_idx.to_numpy(), dtype=torch.long),
        torch.as_tensor(part.cell_idx.to_numpy(), dtype=torch.long),
        torch.as_tensor((part.y.to_numpy(dtype=np.float64) - y_mean) / y_sd,
                        dtype=torch.float32),
        torch.as_tensor(part.sample_id.to_numpy(), dtype=torch.long),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=0, pin_memory=torch.cuda.is_available())


@torch.no_grad()
def predict(model, loader, device, y_mean, y_sd):
    model.eval()
    ids, predictions = [], []
    for a, b, cell, _, sample_id in loader:
        output = model(a.to(device), b.to(device), cell.to(device))
        predictions.append(output.detach().cpu().numpy() * y_sd + y_mean)
        ids.append(sample_id.numpy())
    return np.concatenate(ids), np.concatenate(predictions).astype(np.float64)


@torch.no_grad()
def max_swap_difference(model, loader, device, y_sd):
    model.eval()
    a, b, cell, _, _ = next(iter(loader))
    a, b, cell = a.to(device), b.to(device), cell.to(device)
    return float(((model(a, b, cell) - model(b, a, cell)).abs().max() * y_sd).item())


def metrics(y, prediction):
    y = np.asarray(y, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    error = y - prediction
    rmse = float(np.sqrt(np.mean(error ** 2)))
    mae = float(np.mean(np.abs(error)))
    pcc = float(np.corrcoef(y, prediction)[0, 1]) if np.std(prediction) else float("nan")
    scc = float(spearmanr(y, prediction).statistic) if np.std(prediction) else float("nan")
    r2 = float(1 - np.sum(error ** 2) / np.sum((y - y.mean()) ** 2))
    return {"rmse": rmse, "mae": mae, "r2": r2, "pcc": pcc, "scc": scc}


def train_or_load(kind, fold, samples, train_idx, val_idx, test_idx,
                  morgan, expression, graph_assets, graph_extras, args, device):
    seed_all(args.seed + fold)
    expr = fold_expression(expression, samples.iloc[train_idx].cell_idx.to_numpy())
    train_y = samples.iloc[train_idx].y.to_numpy(dtype=np.float64)
    y_mean, y_sd = float(train_y.mean()), float(train_y.std(ddof=0))
    if not math.isfinite(y_sd) or y_sd <= 0:
        raise ValueError("Invalid training target standard deviation")
    train_loader = make_loader(samples, train_idx, y_mean, y_sd, args.batch_size, True)
    val_loader = make_loader(samples, val_idx, y_mean, y_sd, args.batch_size, False)
    test_loader = make_loader(samples, test_idx, y_mean, y_sd, args.batch_size, False)
    model = make_model(kind, morgan, expr, graph_assets, graph_extras).to(device)
    ckpt = args.out_dir / "checkpoints" / kind / f"fold_{fold}.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    if ckpt.exists():
        record = torch.load(ckpt, map_location="cpu", weights_only=False)
        if record["kind"] != kind or record["fold"] != fold or record["seed"] != args.seed:
            raise ValueError(f"Checkpoint identity mismatch: {ckpt}")
        if record["n_samples"] != len(samples):
            raise ValueError(f"Checkpoint dataset size mismatch: {ckpt}")
        model.load_state_dict(record["model_state_dict"])
        model.to(device)
        y_mean, y_sd = record["y_mean"], record["y_sd"]
        best_epoch = record["best_epoch"]
        print(f"REUSE {kind} fold={fold} epoch={best_epoch} checkpoint={ckpt}", flush=True)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                      weight_decay=args.weight_decay)
        best_rmse, best_epoch, best_state = float("inf"), -1, None
        stale = 0
        for epoch in range(1, args.max_epochs + 1):
            model.train()
            for a, b, cell, target, _ in train_loader:
                optimizer.zero_grad(set_to_none=True)
                output = model(a.to(device), b.to(device), cell.to(device))
                loss = torch.mean((output - target.to(device)) ** 2)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
            ids, prediction = predict(model, val_loader, device, y_mean, y_sd)
            val = samples.set_index("sample_id").loc[ids].y.to_numpy(dtype=np.float64)
            val_rmse = metrics(val, prediction)["rmse"]
            if val_rmse < best_rmse - 1e-8:
                best_rmse, best_epoch = val_rmse, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
            if epoch == 1 or epoch % 10 == 0 or stale >= args.patience:
                print(f"TRAIN {kind} fold={fold} epoch={epoch} val_rmse={val_rmse:.4f} "
                      f"best={best_rmse:.4f} stale={stale}", flush=True)
            if stale >= args.patience:
                break
        if best_state is None or ckpt.exists():
            raise RuntimeError(f"Training failed or checkpoint appeared: {ckpt}")
        model.load_state_dict(best_state)
        torch.save({"model_state_dict": best_state, "kind": kind, "fold": fold,
                    "seed": args.seed, "best_epoch": best_epoch,
                    "best_val_rmse": best_rmse, "y_mean": y_mean, "y_sd": y_sd,
                    "n_samples": len(samples), "n_drugs": len(morgan),
                    "n_cells": len(expression)}, ckpt)
        print(f"SAVED {ckpt}", flush=True)
    ids, prediction = predict(model, test_loader, device, y_mean, y_sd)
    ordered = samples.set_index("sample_id").loc[ids]
    result = ordered[["drug_a", "drug_b", "cell_line", "pair_key", "y"]].copy()
    result.insert(0, "sample_id", ids)
    result["fold"] = fold
    result["prediction"] = prediction
    result["model"] = kind
    result["swap_max_abs"] = max_swap_difference(model, test_loader, device, y_sd)
    out = args.out_dir / "predictions"
    out.mkdir(parents=True, exist_ok=True)
    result.to_csv(out / f"{kind}_fold{fold}.csv.gz", index=False)
    score = metrics(result.y, result.prediction)
    print(f"RESULT {kind} fold={fold} {score} swap={result.swap_max_abs.iloc[0]:.3g}", flush=True)
    return result, {"model": kind, "fold": fold, "best_epoch": best_epoch,
                    "n_test": len(result), "swap_max_abs": float(result.swap_max_abs.iloc[0]), **score}


def summarize(samples, output):
    pred_dir = output / "predictions"
    expected = set(samples.sample_id)
    all_predictions = {}
    fold_rows = []
    for kind in ("dcfirst", "fullgraph"):
        files = sorted(pred_dir.glob(f"{kind}_fold*.csv.gz"))
        if len(files) != 5:
            raise RuntimeError(f"Expected 5 prediction files for {kind}, found {len(files)}")
        frame = pd.concat((pd.read_csv(p, dtype={"drug_a": str, "drug_b": str})
                           for p in files), ignore_index=True)
        if len(frame) != len(samples) or frame.sample_id.duplicated().any() or set(frame.sample_id) != expected:
            raise RuntimeError(f"Incomplete or duplicate OOF predictions: {kind}")
        frame.sort_values("sample_id", inplace=True)
        all_predictions[kind] = frame
    base = all_predictions["dcfirst"]
    graph = all_predictions["fullgraph"]
    if not np.array_equal(base.sample_id.to_numpy(), graph.sample_id.to_numpy()):
        raise RuntimeError("Branch sample alignment mismatch")
    if not np.array_equal(base.fold.to_numpy(), graph.fold.to_numpy()):
        raise RuntimeError("Branch fold alignment mismatch")
    fusion = base.copy()
    fusion["prediction"] = 0.5 * base.prediction.to_numpy() + 0.5 * graph.prediction.to_numpy()
    fusion["model"] = "cellfirstsyn"
    all_predictions["cellfirstsyn"] = fusion
    fusion.to_csv(output / "cellfirstsyn_oof.csv.gz", index=False)
    for kind, frame in all_predictions.items():
        for fold, sub in frame.groupby("fold"):
            fold_rows.append({"model": kind, "fold": int(fold), "n_test": len(sub),
                              **metrics(sub.y, sub.prediction)})
    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(output / "fold_metrics.csv", index=False)
    summary = {}
    for kind, frame in all_predictions.items():
        fold_rmse = fold_df.loc[fold_df.model.eq(kind), "rmse"]
        summary[kind] = {"n": len(frame), **metrics(frame.y, frame.prediction),
                         "mean_fold_rmse": float(fold_rmse.mean()),
                         "sd_fold_rmse": float(fold_rmse.std(ddof=1))}
    (output / "pooled_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pair_codes, pair_names = pd.factorize(fusion.pair_key, sort=True)
    pair_count = np.bincount(pair_codes, minlength=len(pair_names))
    squared = {kind: np.bincount(
        pair_codes, weights=(frame.y.to_numpy() - frame.prediction.to_numpy()) ** 2,
        minlength=len(pair_names)) for kind, frame in all_predictions.items()}
    rng = np.random.default_rng(2024)
    draws = rng.integers(0, len(pair_names), size=(1000, len(pair_names)))
    denominators = pair_count[draws].sum(axis=1)
    boot = {kind: np.sqrt(values[draws].sum(axis=1) / denominators)
            for kind, values in squared.items()}
    paired = []
    for kind in ("dcfirst", "fullgraph"):
        delta = boot["cellfirstsyn"] - boot[kind]
        paired.append({"comparison": f"cellfirstsyn_minus_{kind}",
                       "pooled_rmse_delta": summary["cellfirstsyn"]["rmse"] - summary[kind]["rmse"],
                       "ci95_low": float(np.quantile(delta, .025)),
                       "ci95_high": float(np.quantile(delta, .975)),
                       "resampling_unit": "unordered drug pair", "n_bootstrap": 1000})
    pd.DataFrame(paired).to_csv(output / "pair_cluster_bootstrap.csv", index=False)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", type=Path,
                        default=ROOT / "data" / "NCI_ALMANAC" / "prepared")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--protocol", choices=["pairout", "random"], default="pairout")
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--folds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    parser.add_argument("--models", nargs="*", default=["dcfirst", "fullgraph"],
                        choices=["dcfirst", "fullgraph"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.out_dir is None:
        args.out_dir = ROOT / "runs" / f"nci_{args.protocol}_seed{args.seed}"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if any(f not in range(5) for f in args.folds):
        raise ValueError("folds must be from 0 to 4")
    samples, morgan, expression, graph_assets, graph_extras = load_assets(args.prepared)
    fold_splits = load_frozen_splits(samples, args.protocol, args.seed)
    manifest = {"dataset": "ALMANAC-COSMIC", "target": "NCI ComboScore",
                "protocol": args.protocol, "seed": args.seed, "n_samples": len(samples),
                "n_pairs": int(samples.pair_key.nunique()), "batch_size": args.batch_size,
                "max_epochs": args.max_epochs, "patience": args.patience,
                "lr": args.lr, "weight_decay": args.weight_decay,
                "grad_clip": args.grad_clip, "fusion": "fixed 0.5 DCFirst + 0.5 Full-CFGraph"}
    manifest["input_sha256"] = json.loads(
        (args.prepared / "data_report.json").read_text(encoding="utf-8"))["source_sha256"]
    config_path = args.out_dir / "config.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if previous != manifest:
            raise ValueError("Output directory has a different experiment configuration")
    else:
        config_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    device = torch.device(args.device)
    for fold in args.folds:
        train_idx, val_idx, test_idx = fold_splits[fold]
        for kind in args.models:
            train_or_load(kind, fold, samples, train_idx, val_idx, test_idx,
                          morgan, expression, graph_assets, graph_extras, args, device)
    if sorted(args.folds) == list(range(5)) and set(args.models) == {"dcfirst", "fullgraph"}:
        summarize(samples, args.out_dir)


if __name__ == "__main__":
    main()
