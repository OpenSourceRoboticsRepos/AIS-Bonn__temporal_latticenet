#!/usr/bin/env python3
"""Evaluate the released Temporal LatticeNet model on the SemanticKITTI validation split (seq 08).

test_ln.py only runs on the test split (11-21, labels hidden) and writes .label files for the
benchmark server. This script uses the same model construction, lazy checkpoint loading and
per-sequence lattice reset as test_ln.py, but reads split "valid" (sequence 08, labels public)
and accumulates the IoU with the repository's own callbacks/scores.py (classes with an empty
union are skipped). It also prints the per-class IoU, a mIoU over all 25 classes in the
SemanticKITTI-API convention (absent classes count as 0) and the forward time.

usage: python docker/eval_valid.py [--max-scans N] [--config CFG]
Results are written to $OSRR_OUT (default: a new temporary directory).
"""
import argparse
import json
import os
import sys
import tempfile
import time

import numpy as np
import torch
from tqdm import tqdm

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from cfgParser import cfgParser  # noqa: E402
from callbacks.scores import Scores  # noqa: E402
from dataloader.kitti_dataloader import SemanticKittiDataset  # noqa: E402
from latticenet import Lattice, ModelParams  # noqa: E402
from seq_lattice.models import LNN_SEQ  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(REPO, "seq_config", "lnn_eval_semantic_kitti.cfg"))
    ap.add_argument("--max-scans", type=int, default=-1, help="evaluate only the first N scans of seq 08")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        sys.exit("[eval] the GPU is not available")
    out_dir = os.environ.get("OSRR_OUT") or tempfile.mkdtemp(prefix="tln_eval_")
    os.makedirs(out_dir, exist_ok=True)

    cfg = args.config
    parser = cfgParser(cfg)
    model_cfg = parser.get_model_vars()
    eval_cfg = parser.get_eval_vars()
    loader_cfg = parser.get_loader_semantic_kitti_vars()
    unlabeled = loader_cfg["label_mngr"]["unlabeled_idx"]
    labels_file = loader_cfg["label_mngr"]["labels_file"]
    names = [ln.strip() for ln in open(labels_file) if ln.strip() and not ln.startswith("#")]

    nr_classes = 26 if loader_cfg["include_moving_classes"] else 20
    model_params = ModelParams.create(cfg)
    model = LNN_SEQ(nr_classes, model_params, parser).to("cuda")
    model.train(False)
    model_path = os.path.join(eval_cfg["checkpoint_path"], eval_cfg["load_checkpoint_model"])
    print("[eval] model: %s (%s, rnn_modules=%s, frames=%d, scope=%d)" % (
        os.path.basename(model_path), "26 classes" if nr_classes == 26 else "20 classes",
        model_cfg["rnn_modules"], loader_cfg["frames_per_seq"], loader_cfg["cloud_scope"]), flush=True)

    dataset = SemanticKittiDataset(split="valid", config_parser=parser,
                                   sequence_learning=model_cfg["sequence_learning"])
    n = len(dataset) if args.max_scans < 0 else min(args.max_scans, len(dataset))
    loader = torch.utils.data.DataLoader(dataset, num_workers=args.workers, batch_size=1,
                                         shuffle=False, sampler=list(range(n)))
    print("[eval] SemanticKITTI valid split (seq 08): evaluating %d of %d scans" % (n, len(dataset)), flush=True)

    scores = Scores()
    conf = np.zeros((nr_classes, nr_classes), dtype=np.int64)  # rows gt, cols pred
    lattice = Lattice.create(cfg, "lattice")
    loaded = False
    t_last, t_seq = [], []
    with torch.no_grad():
        for positions_seq, values_seq, target_seq, _paths, _lens in tqdm(loader, total=n, mininterval=30):
            last = len(positions_seq) - 1
            if not loaded:
                # parameters are created lazily in the first forward pass (as in test_ln.py)
                for k in range(len(positions_seq)):
                    model(lattice, positions_seq[k].squeeze(0).cuda(), values_seq[k].squeeze(0).cuda(),
                          k != last, False)
                model.load_state_dict(torch.load(model_path, map_location="cuda"))
                model.train(False)
                model.reset_sequence()
                lattice = Lattice.create(cfg, "lattice")
                loaded = True
            torch.cuda.synchronize()
            t0 = time.time()
            for k in range(len(positions_seq)):
                if k == last:
                    torch.cuda.synchronize()
                    t1 = time.time()
                pred, _raw, lattice = model(lattice, positions_seq[k].squeeze(0).cuda(),
                                            values_seq[k].squeeze(0).cuda(), k != last, False)
            torch.cuda.synchronize()
            t2 = time.time()
            t_last.append(t2 - t1)
            t_seq.append(t2 - t0)
            target = target_seq[last].squeeze(0).cuda()
            scores.accumulate_scores(pred, target, unlabeled)
            p = pred.argmax(1).cpu().numpy()
            g = target.cpu().numpy()
            conf += np.bincount(g * nr_classes + p, minlength=nr_classes ** 2).reshape(nr_classes, nr_classes)
            model.reset_sequence()
            lattice = Lattice.create(cfg, "lattice")

    miou_repo, iou_dict = scores.compute_stats()
    # SemanticKITTI-API convention: unlabeled ignored, predictions on unlabeled points not counted
    c = conf[1:, 1:]
    tp = np.diag(c)
    fp = c.sum(0) - tp
    fn = c.sum(1) - tp
    iou_api = tp / np.maximum(tp + fp + fn, 1)
    present = c.sum(1) > 0
    acc = tp.sum() / max(c.sum(), 1)

    print("\n[eval] per-class IoU (seq 08):")
    for i in range(1, nr_classes):
        tag = "" if present[i - 1] else "  (not in GT)"
        print("  %-22s %5.1f%s" % (names[i] if i < len(names) else str(i), 100 * iou_api[i - 1], tag))
    res = {
        "scans": n,
        "miou_repo_scores": miou_repo,
        "miou_api_all_classes": float(iou_api.mean()),
        "miou_api_present_classes": float(iou_api[present].mean()),
        "accuracy": float(acc),
        "classes_present": int(present.sum()),
        "iou_per_class": {names[i]: float(iou_api[i - 1]) for i in range(1, nr_classes)},
        "ms_forward_last_cloud": 1000 * float(np.mean(t_last[1:] or t_last)),
        "ms_forward_4_clouds": 1000 * float(np.mean(t_seq[1:] or t_seq)),
        "max_gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
    }
    with open(os.path.join(out_dir, "eval_valid.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("[eval] scans=%d  mIoU(repo Scores)=%.1f  mIoU(API, %d present classes)=%.1f  "
          "mIoU(API, all 25)=%.1f  acc=%.1f" % (
              n, 100 * miou_repo, present.sum(), 100 * res["miou_api_present_classes"],
              100 * res["miou_api_all_classes"], 100 * acc))
    print("[eval] forward: %.0f ms last cloud, %.0f ms all %d clouds; max GPU mem %.1f GB" % (
        res["ms_forward_last_cloud"], res["ms_forward_4_clouds"], len(positions_seq), res["max_gpu_mem_gb"]))
    print("[eval] results written to %s" % os.path.join(out_dir, "eval_valid.json"))
    min_miou = float(os.environ.get("MIN_MIOU", "0.30"))
    ok = np.isfinite(miou_repo) and miou_repo >= min_miou
    print("[demo] RESULT: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
