#!/usr/bin/env python3
"""Train FidelityGNN's fidelity predictor (Fulginiti et al., arXiv:2609.09980) for this benchmark's devices.

    python experiments/train/fidelity_gnn.py                    # full run into checkpoints/FidelityGNN/
    python experiments/train/fidelity_gnn.py --smoke --out /tmp/fgnn   # a pipeline check

Then run the algorithm with `algorithm_params.FidelityGNN.predictor: gnn`.

Steps (the paper's Sec. IV-A/B where it says):
1. Corpus and labels (`learned/ml/fidelity_dataset.py`): MQT Bench families at 2-7 qubits,
   random circuits, and the subcircuits the mandatory cut makes in training workloads
   (seeds 10000+). Each is labelled with Eq. 1 on every machine of generate.yaml; a device too
   small for the circuit gets no label.
2. Split as the paper does: stratified on circuit quality, 30% test, the remaining 70%
   80/20 into training and validation.
3. Training: the paper's Optuna optimum (Table I; `fidelity_gnn.DEFAULT_PARAMS`), up to
   1000 epochs with early stopping (patience 50), keeping the epoch with the lowest
   validation MSE (the paper's objective). Optimizer, loss and batch size are not stated
   in the paper: we use Adam with its lr 1e-3, MSE over the labelled devices, and
   batches of 64.
4. Test metrics per device (MAE, MSE, RMSE, R^2, the paper's Table IV) go to
   train_config.json and test_metrics.csv. The labelled corpus is cached in
   dataset.pt, so a rerun can skip step 1 (--reuse-dataset).
"""

from __future__ import annotations

import argparse
import functools
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from qsched.paths import CHECKPOINTS_DIR

DEFAULT_OUT = CHECKPOINTS_DIR / "FidelityGNN"


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="model directory (default checkpoints/FidelityGNN)")
    parser.add_argument("--random-circuits", type=int, default=3000)
    parser.add_argument("--subcircuit-workloads", type=int, default=300, help="training workloads to take cut pieces from")
    parser.add_argument("--families", nargs="*", default=None, help="MQT families (default: every one)")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4, help="processes labelling circuits (0 = in-process)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto", help="torch device: auto, cpu or cuda")
    parser.add_argument("--reuse-dataset", action="store_true", help="load <out>/dataset.pt instead of labelling")
    parser.add_argument("--smoke", action="store_true", help="a few circuits and epochs: checks the pipeline")
    args = parser.parse_args(argv)
    if args.smoke:
        args.random_circuits, args.subcircuit_workloads, args.families = 30, 3, ["ghz", "dj"]
        args.epochs, args.patience, args.workers = 3, 2, 0
    return args


def build_dataset(args, classes: list[str]) -> dict:
    from qsched.algorithms.learned.ml import fidelity_dataset
    from qsched.algorithms.learned.ml.workloads import TRAIN_SEEDS, check_disjoint, load_matrix

    seeds = list(TRAIN_SEEDS[: args.subcircuit_workloads])
    check_disjoint(seeds, load_matrix())
    corpus = [c for c in fidelity_dataset.mqt_circuits() if args.families is None or c[1].split("/", 1)[1] in args.families]
    corpus += fidelity_dataset.random_circuits(args.random_circuits, seed=args.seed)
    corpus += fidelity_dataset.subcircuits(seeds)
    work = functools.partial(fidelity_dataset.label_item, classes=tuple(classes))
    if args.workers > 0:
        # spawn, not fork: this process already runs torch's threads, and forked workers
        # can deadlock on a lock one of them held (a full run hung for 48 min this way)
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            labels = list(pool.map(work, corpus, chunksize=8))
    else:
        labels = [work(item) for item in corpus]
    return {
        "names": [c[0] for c in corpus], "categories": [c[1] for c in corpus],
        "circuits": [c[2] for c in corpus], "labels": labels, "device_classes": classes,
    }


def _load_or_build_dataset(args, classes) -> dict:
    """The labelled corpus: `dataset.pt` in the output directory if reusable, else built and saved."""
    import torch

    cache = args.out / "dataset.pt"
    if args.reuse_dataset and cache.is_file():
        dataset = torch.load(cache, weights_only=False)
        if dataset["device_classes"] != classes:
            raise ValueError(f"{cache} was labelled for {dataset['device_classes']}, not {classes}.")
        return dataset
    dataset = build_dataset(args, classes)
    torch.save(dataset, cache)
    return dataset


def _test_metrics(prediction, target, devices: list[str], test_log) -> dict:
    """MAE, MSE, RMSE and R^2 per device and overall (unlabelled entries skipped), logged per row."""
    import torch

    metrics = {}
    for d, name in enumerate([*devices, "overall"]):
        mask = ~torch.isnan(target) if name == "overall" else ~torch.isnan(target[:, d])
        p, y = (prediction[mask], target[mask]) if name == "overall" else (prediction[mask, d], target[mask, d])
        error = p - y
        mse = float((error ** 2).mean())
        r2 = 1.0 - float((error ** 2).sum()) / float(((y - y.mean()) ** 2).sum())
        metrics[name] = {"n": int(mask.sum()), "mae": float(error.abs().mean()), "mse": mse,
                         "rmse": mse ** 0.5, "r2": r2}
        test_log.write({"device": name, **{k: round(v, 6) if isinstance(v, float) else v for k, v in metrics[name].items()}})
    return metrics


def main(argv=None) -> int:
    args = parse_args(argv)

    import numpy as np
    import torch
    from torch_geometric.loader import DataLoader

    from qsched.algorithms.learned.ml.fidelity_dataset import device_names, matrix_devices, stratified_split
    from qsched.algorithms.learned.ml.fidelity_gnn import (
        DEFAULT_PARAMS,
        FidelityGNNModel,
        circuit_graph,
        save_checkpoint,
    )
    from qsched.algorithms.learned.ml.training import CsvLog, write_metadata

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if args.device == "auto" else args.device))
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    classes = matrix_devices()
    devices = device_names(classes)
    dataset = _load_or_build_dataset(args, classes)
    label_seconds = time.perf_counter() - started
    labels = np.asarray(dataset["labels"], dtype=np.float32)
    print(f"{len(labels)} circuits labelled on {devices} in {label_seconds:.0f} s")

    graphs = []
    for circuit, row in zip(dataset["circuits"], labels, strict=True):
        graph = circuit_graph(circuit)
        graph.y = torch.from_numpy(row)[None]
        graphs.append(graph)
    train_idx, val_idx, test_idx = stratified_split(labels, seed=args.seed)
    loaders = {
        "train": DataLoader([graphs[i] for i in train_idx], batch_size=args.batch_size, shuffle=True),
        "val": DataLoader([graphs[i] for i in val_idx], batch_size=args.batch_size),
        "test": DataLoader([graphs[i] for i in test_idx], batch_size=args.batch_size),
    }

    model = FidelityGNNModel(len(devices), DEFAULT_PARAMS).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=DEFAULT_PARAMS["lr"])

    def masked_mse(prediction, target):
        mask = ~torch.isnan(target)
        return ((prediction[mask] - target[mask]) ** 2).mean()

    def predictions(loader):
        model.eval()
        outs, ys = [], []
        with torch.no_grad():
            for batch in loader:
                outs.append(model(batch.to(device)).cpu())
                ys.append(batch.y.cpu())
        return torch.cat(outs), torch.cat(ys)

    log = CsvLog(args.out / "train_log.csv")
    best, best_epoch, waited = float("inf"), 0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, count = 0.0, 0
        for cpu_batch in loaders["train"]:
            batch = cpu_batch.to(device)
            loss = masked_mse(model(batch), batch.y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total, count = total + loss.item() * batch.num_graphs, count + batch.num_graphs
        val_mse = masked_mse(*predictions(loaders["val"])).item()
        log.write({"epoch": epoch, "train_mse": round(total / count, 8), "val_mse": round(val_mse, 8),
                   "seconds": round(time.perf_counter() - started, 1)})
        if val_mse < best:
            best, best_epoch, waited = val_mse, epoch, 0
            save_checkpoint(args.out / "model.pt", model.cpu(), devices)
            model.to(device)
        else:
            waited += 1
        if epoch % 10 == 0 or epoch == 1:
            print(f"[epoch {epoch:>4}] train MSE {total / count:.6f}, val MSE {val_mse:.6f} (best {best:.6f} @ {best_epoch})",
                  flush=True)
        if waited >= args.patience:
            print(f"Early stop at epoch {epoch}: no improvement for {args.patience} epochs")
            break

    model.load_state_dict(torch.load(args.out / "model.pt", weights_only=True)["state_dict"])
    metrics = _test_metrics(*predictions(loaders["test"]), devices, CsvLog(args.out / "test_metrics.csv"))

    categories = dataset["categories"]
    write_metadata(args.out, {
        "algorithm": "FidelityGNN",
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "model_params": DEFAULT_PARAMS, "device_names": devices, "device_classes": classes,
        "optimizer": "Adam", "loss": "MSE over labelled devices",
        "corpus": {c: categories.count(c) for c in sorted(set(categories))},
        "split": {"train": len(train_idx), "validation": len(val_idx), "test": len(test_idx)},
        "best_epoch": best_epoch, "best_val_mse": best, "test_metrics": metrics,
        "label_seconds": round(label_seconds, 1), "train_seconds": round(time.perf_counter() - started, 1),
        "torch_device": str(device),
    })
    overall = metrics["overall"]
    print(f"Test: MAE {overall['mae']:.4f}, RMSE {overall['rmse']:.4f}, R^2 {overall['r2']:.4f} "
          f"(best epoch {best_epoch}) -> {args.out / 'model.pt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
