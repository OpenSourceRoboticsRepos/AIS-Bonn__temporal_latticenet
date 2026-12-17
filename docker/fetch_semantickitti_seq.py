#!/usr/bin/env python3
"""Fetch one SemanticKITTI sequence (velodyne scans, labels, poses, calib) without
downloading the 80 GB KITTI odometry velodyne zip.

The official KITTI odometry zips on the public avg-kitti S3 bucket support HTTP range
requests, so only the members of the requested sequence are read (remotezip).
Labels and poses come from the public SemanticKITTI label zip (179 MB).

usage: fetch_semantickitti_seq.py <out_dir> [--seq 08] [--step 1 | --first N]
Result: <out_dir>/dataset/sequences/<seq>/{velodyne/*.bin,labels/*.label,poses.txt,calib.txt}
"""
import argparse
import os
import shutil
from concurrent.futures import ThreadPoolExecutor

from remotezip import RemoteZip

KITTI = "https://s3.eu-central-1.amazonaws.com/avg-kitti/"
LABELS = "http://www.semantic-kitti.org/assets/data_odometry_labels.zip"


def extract(url, prefix, out_dir, step=1, first=-1, workers=8):
    with RemoteZip(url) as z:
        members = sorted((i for i in z.infolist()
                          if i.filename.startswith(prefix) and not i.is_dir()),
                         key=lambda i: i.filename)
    scans = [m for m in members if m.filename.endswith((".bin", ".label"))]
    other = [m for m in members if m not in scans]
    scans = scans[::step] if first < 0 else scans[:first]
    todo = [m for m in other + scans
            if not (os.path.exists(os.path.join(out_dir, m.filename))
                    and os.path.getsize(os.path.join(out_dir, m.filename)) == m.file_size)]
    print("[fetch] %s: %d members (%d to fetch, %.2f GB)" % (
        url.rsplit("/", 1)[-1], len(other) + len(scans), len(todo),
        sum(m.compress_size for m in todo) / 1e9), flush=True)

    def get(chunk):
        with RemoteZip(url) as zz:
            for m in chunk:
                zz.extract(m, out_dir)  # CRC is checked on read
        return len(chunk)

    chunks = [todo[i::workers] for i in range(workers)]
    done = 0
    with ThreadPoolExecutor(workers) as ex:
        for n in ex.map(get, chunks):
            done += n
    print("[fetch] extracted %d files" % done, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--seq", default="08")
    ap.add_argument("--step", type=int, default=1,
                    help="keep every N-th scan (1 = full sequence)")
    ap.add_argument("--first", type=int, default=-1,
                    help="keep only the first N scans (overrides --step)")
    a = ap.parse_args()
    prefix = "dataset/sequences/%s/" % a.seq
    extract(KITTI + "data_odometry_calib.zip", prefix + "calib.txt", a.out_dir)
    extract(LABELS, prefix, a.out_dir, a.step, a.first)
    extract(KITTI + "data_odometry_velodyne.zip", prefix + "velodyne/", a.out_dir, a.step, a.first)
    seq_dir = os.path.join(a.out_dir, prefix)
    n_bin = len(os.listdir(os.path.join(seq_dir, "velodyne")))
    n_lab = len(os.listdir(os.path.join(seq_dir, "labels")))
    print("[fetch] sequence %s: %d scans, %d labels, free disk %.1f GB" % (
        a.seq, n_bin, n_lab, shutil.disk_usage(a.out_dir).free / 1e9))


if __name__ == "__main__":
    main()
