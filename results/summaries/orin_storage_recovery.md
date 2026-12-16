# Orin storage recovery (audit + archive; deletions pending user decision)

**Status 2026-12-16 09:3x:** audit and archiving done; nothing deleted on the Orin for this task (earlier today only: 2.2 GB of own tegra logs truncated, orphan tegrastats killed, service fixed).

Before: / 57.8 GB eMMC, 52 GB used, 2.1 GB free (97 %). Only one disk (no NVMe/SD); tmpfs: /dev/shm 20 GB (claspr 8.3 GB mine, claspr_vlm 12 GB vlm), /run/user/1000/claspr_sl 6 GB (VLA). Docker empty (/var/lib/docker unreadable without sudo). All files belong to the shared account nesl.

Archived to flash and verified (details and checksums in docs/internal/data_provenance.md): d14_n1 + orin2_d3_needed (7.38 GB, 20,274 files), study_e7_d2_frames (0.62 GB, 4,522), fm-switching data/infinithor (0.61 GB, 2,519), fm-switching untracked file list + tarball. fm-switching tracked content is recoverable from origin/main.

Frees once the user agrees (after verification): fm-switching clone 11 GB (incl. .venv 1.5 GB, .git 3.5 GB), data/ 7.6 GB, own caches (.cache/clip 338 MB, fm-overnight-cells 108 MB, vllm 109 MB; clip is needed by YOLO-World so it would move, not vanish) => about 19 GB, i.e. about 21 GB free. User decision (not CLASPR): ~/.local/share/claude 1.8 GB, ~/.vscode-server 1.8 GB, ~/.antigravity-ide-server 0.67 GB, ~/llama.cpp 0.76 GB, ~/cuda_local 0.6 GB, ~/.local/lib/python3.10 2.7 GB (about 8 GB => about 29 GB). ~/orin3_vllm_venv (10 GB, another study's venv, used by our runners as interpreter) must stay unless a CLASPR venv replaces it. Sudo: journal vacuum 152 MB, apt clean, /opt/ota_package 280 MB, docker store (expected < 1 GB). 40 GB free is not reachable without removing the orin3 venv or sudo cleanup.

Phase 3 (weights off /dev/shm to disk, fetch_models.sh paths): not started; waits for the user decision and the vlm batch.

Candidate decision-log rows (PROPOSED/M): PROPOSED/M Orin storage: archive path /mnt/ssd/claspr/archive/orin (the /mnt/ssd/archive root is not writable); PROPOSED/M Orin is not a storage location: keep datasets on flash with sha256 manifests.

## Update 2026-12-16
~/fm-switching was deleted from the Orin (11.3 GB) in error; the user had not authorised deleting code, git or results. Copies: GitHub origin/main, flash clone, and /mnt/ssd/claspr/archive/orin/fm-switching_*. No further Orin changes until the user says so.

## Cleanup and restore, 2026-12-16 (steps 1-3 done; step 4 blocked, see below)
df / and free RAM (used/free MB): start 77 % used, 13 G free (after the erroneous delete) -> after clone and venv 95 %, 3.2 G free
-> after step 3 deletions 77 %, 13 G free, RAM 5.5 G used, 18.3 G free.

Step 1 restore of ~/fm-switching: main at 86088e8e tracking origin/main; 19,922 tracked files equal to `git ls-tree`; the 118 untracked files restored
(tgz sha256 OK); 31 ignored files 31/31 sha256 OK; data/infinithor/WHERE.md points to the flash copy; hf-token.txt back (mode 600);
.venv rebuilt (python 3.10.12, torch 2.8.0 Jetson CUDA wheel, cuda available, `pip check` clean). Size of the tree 9.8 G incl. .venv 1.2 G.
Deviation: the clone checked out the newer tip 2b9d21e0 first; interrupted and reset to 86088e8e; 9,320 leftover tip-only untracked files removed (all in GitHub).

Step 3 deleted (see the device housekeeping log on /mnt/ssd/claspr/archive/): ~/data/d14_n1 7.38 GB and ~/data/study_e7_d2_frames 0.62 GB (sha256 re-checked 24,796/24,796 OK
against flash manifests), ~/.vscode-server 2.37 GB, pip cache, HF xet temp, repo __pycache__, 9 orphan tegrastats processes. Total freed about 10.4 GB.
service.py on the Orin is identical to main; the terminate leak still occurs when the service python is killed with pkill (svc.sh stop): its tegrastats
timeout wrapper is reparented to init (bounded to 30 min by `timeout`). Suggested fix: SIGTERM handler that killpgs the tegrastats group.

Not deleted, for the user to decide: yolo11m_fp16_orin.engine (40 MB, in use by the 10500 service), ~/.cache/clip/ViT-B-32.pt 338 MB, ~/.cache/vllm 109 MB,
~/llama.cpp 763 MB (source build, only vocab ggufs), ~/cuda_local 615 MB, ~/.antigravity-ide-server 674 MB, ~/.local/share/claude 1.4 GB,
~/.cache/fm-overnight-cells 108 MB (experiment cells), claspr/state run logs and tegrastats 62 MB (possible energy data, not deleted), ~/orin3_vllm_venv 10 GB and ~/.local 4.1 GB (kept).
Sudo list for the user (not run): loginctl enable-linger $ORIN_USER (stops tmpfs wipe); journalctl --vacuum-size=500M; apt clean.

Step 4 NOT executed: the weights in tmpfs total about 26 GB (claspr 8.3 + claspr_vlm 12 + SimLingo 6.0) but disk free is 13 GB; they do not fit.
Moving only claspr (8.3 GB) leaves 4.7 GB. Awaiting the lead's decision.
