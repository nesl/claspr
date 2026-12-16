# Data provenance: Orin datasets archived to flash (2026-12-16)

Source host: nesl@172.17.13.100 (Jetson AGX Orin, single 57.8 GB eMMC). Destination: flash /mnt/ssd/claspr/archive/orin/<name>/ (/mnt/ssd/archive is not writable by the CLASPR account). Method: sha256sum manifest created on the Orin, rsync -a, then sha256sum -c on flash (runners/orin/archive_from_orin.sh). Nothing was deleted on the Orin as part of this step.

| name | source path (Orin) | destination (flash) | bytes | files | MANIFEST.sha256 sha256 | verified |
|---|---|---|---|---|---|---|
| data_d14_n1 (Nexar PNG frames of study D14 + orin2_d3_needed.jsonl; originally copied from a Mac, sha256-verified then) | /home/nesl/data/d14_n1, /home/nesl/data/orin2_d3_needed.jsonl | /mnt/ssd/claspr/archive/orin/data_d14_n1/ | 7,379,486,217 | 20,274 | a0d7573b03990939bf054e08183caa641d4fa5c53b4a775297fa484bd9734daa | sha256sum -c all OK |
| study_e7_d2_frames | /home/nesl/data/study_e7_d2_frames | /mnt/ssd/claspr/archive/orin/study_e7_d2_frames/ | 615,113,785 | 4,522 | 3011800af6810f8dc6786e49226cb65014788313993857519943c8d765248169 | all OK |
| fm-switching_data_infinithor (untracked, not in git) | /home/nesl/fm-switching/data/infinithor | /mnt/ssd/claspr/archive/orin/fm-switching_data_infinithor/ | 612,251,001 | 2,519 | 5f9c36ce13f8b1312f6bc1961531c174796b127c5673cdf965c3d7337af33da3 | all OK |
| fm-switching_uncommitted (list of the 118 untracked files, tarball, empty git diff) | /home/nesl/fm-switching (git status) | /mnt/ssd/claspr/archive/orin/fm-switching_uncommitted/ | 1,093,266 | 3 | 8b96e7fc7d8131786eabdc04e30d81d1e39747c7df9eddd13b64d30ab9da72fb | all OK |

Not archived because already recoverable: the tracked content of /home/nesl/fm-switching (HEAD 86088e8e = origin/main of github.com/nesl/fm-switching, 0 ahead; flash clone /home/pragya/Desktop/FM-switching has the commit; results/orchestration, 15,334 files, is tracked). The stale 1.1 GB .git/objects/pack/tmp_pack_* (interrupted pack) was not archived. StudyF1: results/sember/study_f1 (11 MB) is tracked in git; no separate F1 frame set was found on the Orin (open question for the user). The H100 was not checked.
