---
venue: ICRA
year: 2022
repo: AIS-Bonn__temporal_latticenet
url: https://github.com/AIS-Bonn/temporal_latticenet
commit: 02b60a6
paper: Abstract Flow for Temporal Semantic Segmentation on the Permutohedral Lattice
languages: Python (PyTorch), C++/CUDA (external lattice_net, easy_pbr, data_loaders)
ros: none
upstream_docker: "Dockerfile broken (seq_docker/: builds PyTorch 1.7.1 from source, then needs an interactive container with an SSH key to clone the deps; the easy_pbr fork it names, peerschuett/easy_pbr, is gone)"
replication_files: "CLAUDE.md, docker/Dockerfile.demo, docker/run_demo.sh, docker/eval_valid.py, docker/fetch_semantickitti_seq.py, docker/results/"
base_image: nvcr.io/nvidia/pytorch:22.04-py3
gpu_required: "yes"
data: "downloaded: SemanticKITTI seq 08 (validation split), 4071 scans, 8.0 GB velodyne read by HTTP range requests from the public KITTI odometry zip (avg-kitti S3) + labels/poses from the public SemanticKITTI label zip (179 MB) + calib; released checkpoint bundled in the repo (18 MB)"
demo: "run_demo.sh: fetches the first 40 scans of seq 08 if missing, evaluates the released GRU-GRU-AFlow-GRU model (4 frames, scope 3, 25 classes incl. moving) and prints per-class IoU, mIoU and forward time; eval_valid.py runs the whole of seq 08"
run_command: "docker build -f docker/Dockerfile.demo -t osrr/ais-bonn__temporal_latticenet:demo . && docker run --rm --gpus all --shm-size 8g -v <data>:/workspace/Data/SemanticKitti osrr/ais-bonn__temporal_latticenet:demo [python docker/eval_valid.py]"
result: success
result_detail: "Released GRU-GRU-AFlow-GRU checkpoint on SemanticKITTI val seq 08 (all 4071 scans, 25 classes): mIoU 47.1 (SemanticKITTI-API convention, all 25 classes, 2 absent classes count 0), 51.2 over the 23 classes present, 50.6 with the repo's Scores; accuracy 91.0. Paper reports only test-set mIoU 47.1 (benchmark server), no validation figure, so the numbers are not directly comparable. Forward 116 ms per time step (paper 154 ms on RTX 3090). No training run"
fixes: "pip torch wheels use the old C++ ABI and fail to link with apt OpenCV -> NGC PyTorch 22.04 (C++11 ABI); peerschuett/easy_pbr gone -> upstream RaduAlexandru/easy_pbr e68f092; easy_pbr pybind11 bumped to v2.9.2 (torch headers need py::module_); PCL disabled in easy_pbr; data_loaders: OpenCV-3 constants (CV_LOAD_IMAGE_ANYDEPTH, CV_BGR2GRAY ...) defined via CXXFLAGS; lattice_net: CMAKE_PREFIX_PATH for Torch and CPATH=/usr/include/opencv4 (NGC's OpenCV 3.4 headers in /usr/include gave an undefined cv::String symbol); LD_LIBRARY_PATH puts HPC-X OpenMPI before Ubuntu's (pulled in by libopencv-dev) to fix import torch; validation-split evaluation script added (test_ln.py only predicts the unlabeled test split)"
image_size: 20.2 GB
build_minutes: 20
work_minutes: 150
date: "2026-12-17"
---

## Summary

Temporal LatticeNet extends LatticeNet (sparse convolutions on a permutohedral lattice) to
sequences of LiDAR scans. Recurrent fusion modules (GRU, LSTM, or the new Abstract Flow (AFlow)
module, which matches lattice vertices with similar features in the previous time step) sit at four
places in the U-Net. The paper's main claim is that SemanticKITTI multi-scan semantic segmentation
(25 classes, moving and static) reaches 47.1 mIoU on the test set with GRU-GRU-AFlow-GRU.

The repository ships the trained GRU-GRU-AFlow-GRU checkpoint. Evaluating it answers the claim, so
**no training was run**. Training would also not fit this machine: Table III gives 20 GB of GPU
memory for training, and the full SemanticKITTI training set is about 80 GB. The test-set labels are
hidden, so I evaluated on the official validation sequence 08 (labels public). That sequence was
fetched by HTTP range requests from the public KITTI zip, without registration.

Over all 4071 validation scans the model gets **47.1 mIoU** (SemanticKITTI-API convention, 25
classes, the 2 classes absent from seq 08 count as 0), 51.2 mIoU over the 23 classes present, and
50.6 with the repository's own `Scores`. Inference takes 116 ms per time step on the RTX 3080 Laptop.

## Repository

- `test_ln.py` / `train_ln.py`: evaluation (test split only; writes `.label` files for the
  benchmark server) and training loops. Configs are in `seq_config/`. Paths are hard-coded to
  `/workspace/temporal_latticenet` and `/workspace/Data/SemanticKitti/dataset`.
- `dataloader/kitti_dataloader.py`: pure-Python loader. Each sample is 4 scans, 3 apart (`frames_per_seq`,
  `cloud_scope`), moved into a common frame with the poses.
- `seq_lattice/`: `LNN_SEQ` model and the GRU/LSTM/AFlow lattice modules.
- External dependencies (not submodules): `easy_pbr`, `data_loaders`, and `lattice_net` branch
  `sequenceLearning`. They are C++/CUDA with pybind and are found through `*.egg-link` files.
- `pretrained_models/02062022_2037_multi_Kitti_Ref_sigma0.6_typegru-gru-aflow-gru_frames4_scope3_epoch2.pt`
  (18 MB).

## Steps

1. **Paper.** arXiv 2203.15469. Table I/II: GRU-GRU-AFlow-GRU 47.1 mIoU on the *test* set (benchmark
   server, 25 classes). The paper gives no validation-set mIoU. Table III: forward 154 ms, training
   memory 20 GB (RTX 3090).
2. **Data.** The KITTI odometry velodyne zip on the public `avg-kitti` S3 bucket (84.8 GB) answers range
   requests. Seq 08 is 4071 stored (uncompressed) members, 7.99 GB. `docker/fetch_semantickitti_seq.py` (remotezip,
   8 threads) extracts only those members, plus seq 08 labels and `poses.txt` from
   `semantic-kitti.org/assets/data_odometry_labels.zip` and `calib.txt` from `data_odometry_calib.zip`.
   One worker thread hung on a stalled read after 4040 files. I killed it and re-ran the script, which
   skips complete files and fetched the last 31. CRCs were checked by zipfile.
3. **First image attempt** (`nvidia/cuda:11.8.0-devel-ubuntu20.04` + pip torch 1.13.1+cu117 in a venv):
   - `Your installed Caffe2 version uses cuDNN but I cannot find the cuDNN libraries`. Fixed by adding the
     nvidia-cudnn-cu11 wheel headers.
   - Then two errors. Link: `undefined reference to cv::error(int, std::string const&, ...)` (pip torch is
     built with `_GLIBCXX_USE_CXX11_ABI=0`, apt OpenCV with the new ABI). Compile:
     `torch/csrc/utils/pybind.h: error: 'py::module_' has not been declared` (easy_pbr's pybind11 is older
     than 2.6).
4. **Switched to NGC `nvcr.io/nvidia/pytorch:22.04-py3`.** It has torch 1.12.0a0, CUDA 11.6, cuDNN 8.4,
   conda Python 3.8, and `torch._C._GLIBCXX_USE_CXX11_ABI == True`.
   - Set easy_pbr's `deps/pybind11` to v2.9.2 (the version torch 1.12 uses).
   - torch-scatter 2.0.9 is built from source for sm_86.
   - easy_pbr `e68f092` (2022-03-28; the fork named in the README is gone, its commit 0444e56 is not in upstream).
   - data_loaders `dba3aca`. It failed on `'CV_LOAD_IMAGE_ANYDEPTH' was not declared` and then on `CV_BGR2GRAY`
     (OpenCV 4). Fixed by defining the old constants in `CXXFLAGS`.
   - lattice_net `bedee4c`. `find_package(Torch)` failed, fixed with `CMAKE_PREFIX_PATH`.
5. **Runtime.**
   - `import torch` with `--gpus all`: `libmpi.so.40: undefined symbol: opal_hwloc201_hwloc_get_type_depth`.
     The cause was Ubuntu's OpenMPI, pulled in by libopencv-dev through VTK/HDF5, which shadows HPC-X's
     libopen-pal. Leaving out libpcl-dev and libboost-all-dev was not enough. Putting `/opt/hpcx/ompi/lib`
     first in `LD_LIBRARY_PATH` fixed it.
   - `import latticenet`: `undefined symbol: _ZN2cv6String10deallocateEv`. lattice_net does not search
     the opencv4 include dir, so it compiled against NGC's own OpenCV 3.4 headers in `/usr/include/opencv2`.
     Fixed with `CPATH=/usr/include/opencv4`.
6. **Evaluation script.** `test_ln.py` only reads the test split and computes no metric, and I did not
   edit tracked files. So `docker/eval_valid.py` follows its loop on split `valid`:
   - It builds the same `LNN_SEQ`, loads the checkpoint after the lazy first forward pass, and resets the
     sequence and lattice after each sample.
   - It accumulates IoU with the repo's `callbacks/scores.py` and with an independent confusion matrix
     (SemanticKITTI-API convention).
7. **Smoke demo** (first 40 scans): PASS, mIoU 38.9 (repo Scores).
8. **Full seq 08 run** in a detached container: 4071 scans in 18 min, exit 0.

## Result

Full validation run (`docker/results/eval_valid_seq08.log`, `eval_valid_seq08.json`):

```
[eval] model: 02062022_2037_multi_Kitti_Ref_sigma0.6_typegru-gru-aflow-gru_frames4_scope3_epoch2.pt (26 classes, rnn_modules=['gru', 'gru', 'aflow', 'gru'], frames=4, scope=3)
[eval] SemanticKITTI valid split (seq 08): evaluating 4071 of 4071 scans
  car 92.9  bicycle 37.9  motorcycle 54.6  truck 52.9  other-vehicle 37.2  person 18.3
  bicyclist 0.0  motorcyclist 0.0  road 92.6  parking 33.8  sidewalk 77.8  other-ground 1.3
  building 89.2  fence 59.3  vegetation 87.8  trunk 62.0  terrain 75.7  pole 60.8  traffic-sign 48.6
  moving-car 61.8  moving-bicyclist 74.5  moving-person 58.0  moving-motorcyclist 0.0 (not in GT)
  moving-truck 0.0  moving-other-vehicle 0.0 (not in GT)
[eval] scans=4071  mIoU(repo Scores)=50.6  mIoU(API, 23 present classes)=51.2  mIoU(API, all 25)=47.1  acc=91.0
[eval] forward: 116 ms last cloud, 245 ms all 4 clouds; max GPU mem 1.1 GB
[demo] RESULT: PASS
```

| | this run (val seq 08) | paper |
|---|---|---|
| mIoU, 25 classes, SemanticKITTI-API convention | 47.1 (absent classes = 0) / 51.2 (23 present) | 47.1 (test set, Table I/II) |
| forward time per time step | 116 ms (RTX 3080 Laptop) | 154 ms (RTX 3090, Table III) |

**Which mIoU is the paper's.** The paper's 47.1 comes from the SemanticKITTI benchmark server on the
test set. The server uses the API convention: IoU = TP/(TP+FP+FN) for each of the 25 classes, unlabeled
points ignored, mean over all 25 classes. The repository's `Scores` class is a different metric. It
counts predictions on unlabeled points in the union and averages over every class with a non-empty
union, so it is not the paper's number. The comparable figure here is the API mIoU.

On seq 08, two classes (moving-motorcyclist, moving-other-vehicle) have no points, so the all-25 mean
counts them as 0. The 47.1 match with the paper is therefore partly a coincidence: 51.2 over the 23
present classes is the fairer validation figure. Validation and test sets are different, and the paper
reports no validation mIoU, so this shows the released model performs at the level the paper reports. It
is not an exact reproduction of the table.

Per class, the pattern agrees with Table II: strong on road, vegetation, building, car and pole, weak on
bicyclist, motorcyclist, other-ground and moving-truck. The forward time is 116 ms per time step. The
benchmark loader re-runs all 4 clouds for each sample (245 ms); the paper's recurrent online inference
only runs the newest cloud.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/AIS-Bonn__temporal_latticenet.git
cd AIS-Bonn__temporal_latticenet
docker build -f docker/Dockerfile.demo -t osrr/ais-bonn__temporal_latticenet:demo .
# smoke demo: fetches the first 40 scans of seq 08 into <data> (must be writable by uid 1000)
docker run --rm --gpus all --shm-size 8g -v <data>:/workspace/Data/SemanticKitti osrr/ais-bonn__temporal_latticenet:demo
# full validation sequence (8 GB, ~1-2 h download; remotezip is in the image)
docker run --rm -v <data>:/workspace/Data/SemanticKitti osrr/ais-bonn__temporal_latticenet:demo \
    python docker/fetch_semantickitti_seq.py /workspace/Data/SemanticKitti --seq 08
docker run --rm --gpus all --shm-size 8g -v <data>:/workspace/Data/SemanticKitti -v <out>:/out -e OSRR_OUT=/out \
    osrr/ais-bonn__temporal_latticenet:demo python docker/eval_valid.py
```

## Limitations / notes

- No training was done: the released checkpoint was evaluated. Retraining the paper's model needs about
  20 GB of GPU memory (Table III) and the full 80 GB training set. Both exceed this machine's limits.
- Only the validation split was evaluated. Test-set scores need the hidden labels (benchmark server).
- The dependencies differ from the authors' setup:
  - easy_pbr is the upstream repo, since the authors' fork no longer exists.
  - Torch is 1.12 instead of 1.7.1.
  - PCL is disabled in easy_pbr (unused by this code).
  - The deps are built at 2022 commits close to the paper release; the exact commits the authors used are unknown.
- The in-container fetch path of `run_demo.sh` was not exercised here: the smoke run used the already
  fetched sequence. The same script fetched the data on the host.
- The image is large (20.2 GB) because of the NGC base.
- The fetch script has no read timeout. One thread hung once; re-running resumes.
- Tracked upstream files are unchanged.

## Review note (2026-12-17)

Kept as success, with an indirect comparison:
- **Evaluation:** the released checkpoint runs end to end and gives a plausible validation mIoU, 51.2 over the classes present in sequence 08.
- **Not comparable:** the paper reports only the test-server figure (47.1). The exact 47.1 on the validation set is partly a coincidence of the 25-class mean, so it does not confirm the test-set number.
- **Not checked:**
  - training, which was out of scope for this machine's memory and data limits;
  - the paper's ablations;
  - the demo's own in-container download step.
