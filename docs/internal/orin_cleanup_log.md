# Orin (nesl-orin-3) cleanup and restore log, 2026-12-16

Rules: delete only (1) re-downloadable or rebuildable model weights/caches, (2) datasets with a verified sha256 copy on flash/H100
or re-downloadable, (3) items explicitly listed in step 3 of the user task. Never results, code, git repos, reports, experiment logs.
Every deletion is recorded here BEFORE it happens: path, size, category, copy/source.

## Step 1: restore ~/fm-switching (no deletion of user data)
- git clone https://github.com/nesl/fm-switching.git, checkout of tip 2b9d21e0 was interrupted (kill -9, to protect disk), then
  `git reset --hard 86088e8e`, branch `main` tracking origin/main at 86088e8e.
- Removed with `git clean -fd`: 9,320 untracked files that were only leftovers of the interrupted tip checkout.
  Category: own restore artefacts. Source: all 9,320 are tracked in GitHub commit 2b9d21e0 (verified: 0 of them absent from `git ls-tree origin/main`;
  none of them is among the 118 original untracked files).
- Restored from /mnt/ssd/claspr/archive/orin/: fm-switching_uncommitted (118 untracked files, tgz sha256 OK), fm-switching_ignored (31 files, sha256 31/31 OK).
- data/infinithor NOT restored: dataset, verified copy on flash; data/infinithor/WHERE.md written.
- hf-token moved back to ~/fm-switching/hf-token.txt, mode 600.
- .venv rebuilt: python3.10.12, torch 2.8.0/torchvision 0.23.0 from the Jetson index, the rest pinned from requirements.txt.

## Step 3 deletions
(see rows below, each written before the delete)

| path | bytes | category | copy / source |
|---|---|---|---|
| /home/nesl/data/d14_n1 | 7,378,304,429 | (2)/(3b) dataset frames | /mnt/ssd/claspr/archive/orin/data_d14_n1 (20,274 files); sha256 re-checked on the Orin against that flash manifest 2026-12-16: 0 mismatches |
| /home/nesl/data/study_e7_d2_frames | 615,109,689 | (2)/(3b) dataset frames | /mnt/ssd/claspr/archive/orin/study_e7_d2_frames (4,522 files); same re-check, 0 mismatches |
| /home/nesl/.vscode-server | 2,366,132,458 | (3c) rebuildable IDE server | re-created by VS Code on next connect; no process running |
| /home/nesl/.cache/pip | 1,816,168 | (3d) pip cache | rebuilt on demand |
| /dev/shm/claspr/hf/xet | 460,561 | (3d) HF download temp/logs | rebuilt on demand |
| ~/claspr/repo/**/__pycache__ (8 dirs) | 396,313 | (3d) bytecode | regenerated |
| orphan tegrastats processes (9: 4 timeout wrappers and 5 children, ppid 1, from restarted yolo11m_trt services) | n/a | (3d) kill | service.py on the Orin is byte-identical to main (sha256 f4b5d449...); the leak persists on `pkill` of the service (see report) |

## Left for the user (not deleted)
yolo11m_fp16_orin.engine (in use), ~/.cache/clip ViT-B-32.pt 338 MB, ~/.cache/vllm 109 MB, ~/llama.cpp 763 MB, ~/cuda_local 615 MB,
~/.antigravity-ide-server 674 MB, ~/.local/share/claude 1.4 GB, ~/.cache/fm-overnight-cells 108 MB, claspr/state logs 62 MB.
Kept: ~/orin3_vllm_venv, ~/.local (used by runners).
