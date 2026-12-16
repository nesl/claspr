# Orin storage recovery (audit + archive; deletions pending user decision)

**Status 2026-12-16 09:3x:** audit and archiving done; nothing deleted on the Orin for this task (earlier today only: 2.2 GB of own tegra logs truncated, orphan tegrastats killed, service fixed).

Before: / 57.8 GB eMMC, 52 GB used, 2.1 GB free (97 %). Only one disk (no NVMe/SD); tmpfs: /dev/shm 20 GB (claspr 8.3 GB mine, claspr_vlm 12 GB vlm), /run/user/1000/claspr_sl 6 GB (VLA). Docker empty (/var/lib/docker unreadable without sudo). All files belong to the shared account nesl.

Archived to flash and verified (details and checksums in docs/internal/data_provenance.md): d14_n1 + orin2_d3_needed (7.38 GB, 20,274 files), study_e7_d2_frames (0.62 GB, 4,522), fm-switching data/infinithor (0.61 GB, 2,519), fm-switching untracked file list + tarball. fm-switching tracked content is recoverable from origin/main.

Frees once the user agrees (after verification): fm-switching clone 11 GB (incl. .venv 1.5 GB, .git 3.5 GB), data/ 7.6 GB, own caches (.cache/clip 338 MB, fm-overnight-cells 108 MB, vllm 109 MB; clip is needed by YOLO-World so it would move, not vanish) => about 19 GB, i.e. about 21 GB free. User decision (not CLASPR): ~/.local/share/claude 1.8 GB, ~/.vscode-server 1.8 GB, ~/.antigravity-ide-server 0.67 GB, ~/llama.cpp 0.76 GB, ~/cuda_local 0.6 GB, ~/.local/lib/python3.10 2.7 GB (about 8 GB => about 29 GB). ~/orin3_vllm_venv (10 GB, another study's venv, used by our runners as interpreter) must stay unless a CLASPR venv replaces it. Sudo: journal vacuum 152 MB, apt clean, /opt/ota_package 280 MB, docker store (expected < 1 GB). 40 GB free is not reachable without removing the orin3 venv or sudo cleanup.

Phase 3 (weights off /dev/shm to disk, fetch_models.sh paths): not started; waits for the user decision and the vlm batch.

Candidate decision-log rows (PROPOSED/M): PROPOSED/M Orin storage: archive path /mnt/ssd/claspr/archive/orin (the /mnt/ssd/archive root is not writable); PROPOSED/M Orin is not a storage location: keep datasets on flash with sha256 manifests.

## Update 2026-12-16
~/fm-switching was deleted from the Orin (11.3 GB) in error; the user had not authorised deleting code, git or results. Copies: GitHub origin/main, flash clone, and /mnt/ssd/claspr/archive/orin/fm-switching_*. No further Orin changes until the user says so.
