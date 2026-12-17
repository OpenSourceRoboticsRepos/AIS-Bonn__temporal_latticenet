# CLAUDE.md

## What this is

Official PyTorch/CUDA code of "Abstract Flow for Temporal Semantic Segmentation on the
Permutohedral Lattice" (Schütt, Rosu, Behnke, ICRA 2022). It extends LatticeNet (sparse
convolutions on a permutohedral lattice) to sequences of LiDAR scans: recurrent fusion modules
(GRU/LSTM/AFlow/...) at four positions of the U-Net, where AFlow ("Abstract Flow") matches lattice
vertices with similar features in the previous time step. Evaluated on SemanticKITTI with
25 moving/static classes (paper Table I/II: 47.1 test mIoU for GRU-GRU-AFlow-GRU).
A pretrained GRU-GRU-AFlow-GRU model (26 outputs incl. unlabeled) is in `pretrained_models/`.

## Layout

- `train_ln.py`, `test_ln.py`: training and test-set prediction loops (configs in `seq_config/`;
  both hard-code `/workspace/temporal_latticenet/...` and `/workspace/Data/SemanticKitti/dataset`).
- `dataloader/kitti_dataloader.py`: pure-Python SemanticKITTI loader; returns `frames_per_seq` (4)
  clouds `cloud_scope` (3) scans apart, transformed into the frame of the first one using poses.
- `seq_lattice/models.py` (`LNN_SEQ`), `seq_lattice/lattice_modules.py` (GRU/LSTM/AFlow on the lattice).
- `callbacks/scores.py`: IoU accumulation (classes with empty union skipped).
- External C++/CUDA deps (not in this repo): `easy_pbr` (Mesh, LabelMngr, viewer), `data_loaders`,
  and `lattice_net` branch `sequenceLearning` (Lattice, HashTable, jitify CUDA kernels, Python modules
  in `latticenet_py`). They are found through `easypbr.egg-link`/`dataloaders.egg-link` in site-packages.

## Docker (replication)

- `seq_docker/` (upstream): builds PyTorch 1.7.1 from source and needs an interactive container with an
  SSH key to clone the deps; its easy_pbr fork (`peerschuett/easy_pbr`) no longer exists.
- `docker/Dockerfile.demo`: `nvcr.io/nvidia/pytorch:22.04-py3` (torch 1.12, CUDA 11.6, conda Python 3.8,
  C++11 ABI, needed to link against apt OpenCV 4), torch-scatter 2.0.9 built from source; builds easy_pbr
  `e68f092` (pybind11 bumped to v2.9.2 to match torch, PCL off), data_loaders `dba3aca` (OpenCV-3 constants
  defined via CXXFLAGS), lattice_net `bedee4c` (CPATH=/usr/include/opencv4 so NGC's OpenCV 3.4 headers in
  /usr/include are not picked), all with `setup.py develop`. `LD_LIBRARY_PATH` puts HPC-X's OpenMPI first
  (apt OpenCV pulls in Ubuntu's OpenMPI, which otherwise breaks `import torch`).
- `docker/fetch_semantickitti_seq.py`: fetches one sequence (velodyne from the public KITTI S3 zip by HTTP
  range requests, labels+poses from the SemanticKITTI label zip, calib) without the 80 GB download.
- `docker/eval_valid.py`: evaluates the pretrained model on the validation split (seq 08), same model
  loading as `test_ln.py`; prints per-class IoU, mIoU and forward time; writes JSON to `$OSRR_OUT`.
- `docker/run_demo.sh` (default CMD): fetches the first 40 scans of seq 08 if missing, evaluates them,
  prints `[demo] RESULT: PASS|FAIL`.

```
docker build -f docker/Dockerfile.demo -t osrr/ais-bonn__temporal_latticenet:demo .
docker run --rm --gpus all -v <data>:/workspace/Data/SemanticKitti osrr/ais-bonn__temporal_latticenet:demo
docker run --rm --gpus all --shm-size 8g -v <data>:/workspace/Data/SemanticKitti \
    osrr/ais-bonn__temporal_latticenet:demo python docker/eval_valid.py      # full seq 08
```

GPU only (no CPU implementation). Training needs ~20 GB GPU memory per the paper (Table III).
Replication result (RTX 3080 Laptop): seq 08, 4071 scans, mIoU 47.1 (25 classes, SemanticKITTI-API
convention) / 50.6 (repo Scores), 116 ms per time step; see `docker/results/`.
