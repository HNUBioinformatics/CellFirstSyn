"""One real eight-sample forward/backward/optimizer check per formal protocol.

This script uses the release's actual model classes and frozen data. It never
loads or writes formal checkpoints and does not run an epoch.
"""

import argparse
import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def inputs_nci(protocol, batch_size, torch):
    train = import_file("cellfirstsyn_nci_smoke", ROOT / "train_nci.py")
    samples, morgan, expression, graph_assets, extras = train.load_assets(
        ROOT / "data" / "NCI_ALMANAC" / "prepared")
    train_idx, _, test_idx = train.load_frozen_splits(samples, protocol, 2024)[0]
    expression = train.fold_expression(expression, samples.iloc[train_idx].cell_idx.to_numpy())
    y = samples.iloc[train_idx].y.to_numpy(dtype=np.float64)
    mean, sd = float(y.mean()), float(y.std(ddof=0))
    batch = next(iter(train.make_loader(samples, test_idx[:batch_size],
                                             mean, sd, batch_size, False)))
    return (lambda kind: train.make_model(kind, morgan, expression,
                                          graph_assets, extras)), batch, mean, sd


def inputs_oneil(protocol, batch_size, torch):
    suffix = "random" if protocol == "random" else "pairout"
    dc = import_file(f"oneil_dc_{suffix}", ROOT / "scripts" / "dcfirst" /
                     f"train_{suffix}.py")
    cf = import_file(f"oneil_cf_{suffix}", ROOT / "scripts" / "full_cfgraph" /
                     f"train_{suffix}.py")
    benchmark = pd.read_csv(cf.BENCHMARK_DIR / "fold0_all_roles_v1.csv.gz")
    train_df = pd.read_csv(cf.BENCHMARK_DIR / "fold0_train_v1.csv.gz")
    test_df = pd.read_csv(cf.BENCHMARK_DIR / "fold0_test_v1.csv.gz").head(batch_size)
    graph = cf.g0.load_graph_assets(benchmark)
    extras = cf.load_graph_extras(graph)
    morgan = cf.align_morgan_to_graph(benchmark, graph)
    expression, cell_to_row = cf.g0.load_expression(benchmark)
    expression, _, _ = cf.g0.normalize_expression_fold(
        expression, train_df, cell_to_row)
    y = train_df.clipped_y.to_numpy(dtype=np.float64)
    mean, sd = float(y.mean()), float(y.std(ddof=0))
    dataset = cf.g0.G0Dataset(test_df, graph["drug_to_graph"],
                              cell_to_row, mean, sd)
    batch = tuple(torch.stack([dataset[i][j] for i in range(len(dataset))])
                  for j in range(4))
    return (lambda kind: dc.DCFirstMorganExpression(morgan, expression)
            if kind == "dcfirst" else
            cf.FullCFGraphV0(morgan, expression, graph, extras)), batch, mean, sd


def check_case(dataset, protocol, batch_size, device, torch):
    factory, batch, mean, sd = (inputs_nci(protocol, batch_size, torch)
                                if dataset == "nci" else
                                inputs_oneil(protocol, batch_size, torch))
    a, b, cell, target = [value.to(device) for value in batch[:4]]
    if len(a) != batch_size or not math.isfinite(sd) or sd <= 0:
        raise ValueError("Invalid real batch or target scale")
    results = {}
    for kind in ("dcfirst", "fullgraph"):
        model = factory(kind).to(device)
        model.eval()
        with torch.no_grad():
            forward = model(a, b, cell)
            swapped = model(b, a, cell)
        if forward.shape != (batch_size,) or not torch.isfinite(forward).all():
            raise ValueError(f"{kind}: invalid output")
        if not torch.allclose(forward, swapped, rtol=1e-5, atol=1e-5):
            raise ValueError(f"{kind}: eval-mode swap mismatch")
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        optimizer.zero_grad(set_to_none=True)
        output = model(a, b, cell)
        loss = torch.mean((output - target) ** 2)
        if not torch.isfinite(loss):
            raise ValueError(f"{kind}: nonfinite loss")
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.requires_grad]
        if not any(g is not None for g in gradients) or any(
                g is not None and not torch.isfinite(g).all() for g in gradients):
            raise ValueError(f"{kind}: missing or nonfinite gradients")
        optimizer.step()
        model.eval()
        with torch.no_grad():
            results[kind] = model(a, b, cell) * sd + mean
        print(f"PASS {dataset}/{protocol}/{kind}: forward, swap, loss, backward, step")
    fused = 0.5 * results["dcfirst"] + 0.5 * results["fullgraph"]
    if fused.shape != (batch_size,) or not torch.isfinite(fused).all():
        raise ValueError("Invalid evaluation-scale equal-weight fusion")
    print(f"PASS {dataset}/{protocol}: evaluation-scale 0.5:0.5 fusion")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["all", "oneil", "nci"], default="all")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.batch_size != 8:
        raise ValueError("The release smoke test uses exactly eight real samples")
    try:
        import torch
    except ImportError as exc:
        raise SystemExit(f"NOT RUN: PyTorch is unavailable: {exc}") from exc
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("NOT RUN: CUDA is unavailable")
    failed = False
    for dataset in (["oneil", "nci"] if args.dataset == "all" else [args.dataset]):
        for protocol in ("random", "pairout"):
            try:
                check_case(dataset, protocol, args.batch_size, device, torch)
            except Exception:
                import traceback
                print(f"FAIL {dataset}/{protocol}")
                traceback.print_exc()
                failed = True
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
