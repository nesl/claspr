# CLASPR detector and VLM accuracy: merged summary

Sources: frames200 dumps and the 36 SB sequences from the A6000, H100, Thor v3 and orin3, scored with one scorer against CARLA GT (IoU 0.5, conf 0.25, 5 SB classes, true-BGR input for ultralytics). Details: `gt/xdev/xdev_table.md`, `gt/xdev/xseq_table.md`, `gt/jpeg/*`, `gt/vlm/vlm_table.md`.

## 1. Detectors, frames200 (185 frames common to every dump; hits per distance bin 58-100 / 100-150 / 150-221 m, bins hold 38 / 47 / 99 frames)

PyTorch FP32 and TRT FP16 per device (Thor's PyTorch is FP16, there is no FP32 there). `-` = not run.

| model | A6000 PT | A6000 TRT | H100 PT | H100 TRT | Thor PT16 | Thor TRT | orin3 PT | orin3 TRT |
|---|---|---|---|---|---|---|---|---|
| gdino_base | 38/47/89 | 38/47/89 | 38/47/88 | - | 38/47/92 | 38/47/89 | - | - |
| gdino_tiny | 38/47/37 | 38/47/37 | 38/47/37 | - | 38/47/41 | 38/47/37 | - | - |
| ovdeim_l | 38/47/14 | - | 38/47/8 | - | 38/47/14 | - | - | - |
| ovdeim_m | 38/47/22 | - | 38/47/24 | - | 38/47/22 | - | - | - |
| ovdeim_s | 38/47/2 | - | 38/47/2 | - | 38/47/2 | - | - | - |
| rfdetr_2xl | 38/47/94 | 38/47/94 | 38/47/94 | 38/47/94 | 38/47/94 | 38/47/94 | 38/47/94 | 38/47/94 |
| rfdetr_large | 38/46/25 | 38/46/26 | 38/46/25 | 38/46/25 | 38/46/25 | 38/46/25 | 38/46/26 | 38/46/26 |
| rfdetr_medium | 37/43/14 | 37/43/14 | 37/43/14 | 38/43/14 | 37/43/14 | 37/43/14 | 38/43/14 | 38/43/15 |
| rfdetr_nano | 38/20/0 | 38/20/1 | 38/20/0 | 38/20/0 | 38/20/1 | 38/20/1 | 38/20/0 | 38/20/0 |
| rfdetr_small | 32/30/5 | 32/30/6 | 32/30/5 | 32/30/5 | 32/30/6 | 32/30/6 | 32/30/5 | 32/30/6 |
| rfdetr_xl | 38/47/87 | 38/47/87 | 38/47/87 | 38/47/87 | 38/47/87 | 38/47/87 | 38/47/88 | 38/47/88 |
| yolo11l | 38/3/0 | 38/3/0 | 38/3/0 | 38/6/0 | 38/3/0 | 38/3/0 | - | - |
| yolo11m | 31/0/0 | 31/0/0 | 31/0/0 | 33/0/0 | 31/0/0 | 31/0/0 | - | - |
| yolo11n | 19/0/0 | 19/0/0 | 19/0/0 | 11/0/0 | 19/0/0 | 19/0/0 | - | - |
| yolo11x | 38/2/0 | 37/3/0 | 38/2/0 | 38/12/0 | 37/2/0 | 37/2/0 | - | - |
| yolo26l | 38/16/0 | 38/16/0 | 38/16/0 | 38/19/0 | 38/16/0 | 38/16/0 | - | - |
| yolo26m | 38/11/0 | 38/11/0 | 38/11/0 | 38/11/0 | 38/10/0 | 38/10/0 | - | - |
| yolo26n | 21/0/0 | 21/0/0 | 21/0/0 | 20/0/0 | 21/0/0 | 21/0/0 | - | - |
| yolo26s | 34/0/0 | 34/0/0 | 34/0/0 | 32/0/0 | 34/0/0 | 34/0/0 | - | - |
| yolo26x | 38/39/0 | 38/40/0 | 38/39/0 | 38/44/3 | 38/40/0 | 38/40/0 | - | - |
| yoloe26l | 38/21/0 | 38/20/0 | 38/21/0 | - | 38/22/1 | 38/22/0 | - | - |
| yoloe26m | 38/18/0 | 38/18/0 | 38/18/0 | - | 38/19/0 | 38/19/0 | - | - |
| yoloe26n | 11/0/0 | 11/0/0 | 11/0/0 | - | 11/0/0 | 11/0/0 | - | - |
| yoloe26s | 27/1/0 | 27/1/0 | 27/1/0 | - | 27/0/0 | 27/0/0 | - | - |
| yoloe26x | 38/16/0 | 38/16/0 | 38/16/0 | - | 38/16/0 | 38/16/0 | - | - |
| yolov8l-worldv2 | 38/44/0 | 38/43/0 | 38/44/0 | - | 38/43/0 | 38/43/0 | - | - |
| yolov8m-worldv2 | 38/43/0 | 38/44/0 | 38/43/0 | - | 38/43/0 | 38/43/0 | 38/47/0 | 38/47/0 |
| yolov8s | 20/0/0 | 20/0/0 | 20/0/0 | 25/0/0 | 19/0/0 | 19/0/0 | - | - |
| yolov8s-worldv2 | 37/33/0 | 37/33/0 | 37/33/0 | - | 37/34/0 | 37/34/0 | - | - |
| yolov8x | 38/15/0 | 38/15/0 | 38/15/0 | 38/20/0 | 38/15/0 | 38/15/0 | - | - |

TRT losses of 3 hits or more vs the device's own PyTorch: H100 yolo11n trt16: 8 hits lost vs PT (match 0.9412); H100 yolo11n trt32: 8 hits lost vs PT (match 0.9412); Thor gdino_base trt16: 3 hits lost vs PT (match 0.9662); Thor gdino_tiny trt16: 4 hits lost vs PT (match 0.9705). Everything else is within 2 hits (A6000, Thor, orin3 TRT match their PyTorch at .97-1.00).

**Reading:** no YOLO-family model sees anything beyond 150 m (far bin at most 3 of 99); only RF-DETR 2XL (94) and XL (87-88), GDINO base (88-92) and, partly, GDINO tiny (37-41) reach 150-221 m; RF-DETR large (25) , medium (14), OV-DEIM l/m (14-24) reach it only in a few frames. In the 100-150 m bin RF-DETR 2XL/XL, GDINO and OV-DEIM hit all 47 frames, RF-DETR large 46, medium 43, small 30, nano 20; YOLO and YOLOE models hit 0 to about 40 (yolo26x best). Devices agree to 1-2 points per bin; the A6000, Thor and orin3 sequence first-detection distances agree to about 1 m (yolo26x 150.2-152.2 m).

## 2. JPEG payload (w640 images, reference = lossless PNG at 345 kB/frame)

Chroma subsampling, not quality, is the loss: 4:2:0 JPEG fails even at q100. Lossless WebP (252 kB) is identical to the reference; 4:4:4 q100 (259 kB) passes frames200 recall and sequence first-det; 4:4:4 q95 (87 kB) passes first/confirmed detection on the sequences (YOLO26m -4 %/-5 %, RF-DETR 0 %) but loses YOLO26m recall in the 100-150 m bin (-17 % frames200, -35 % sequences). Under first-det alone the pick is 4:4:4 q95; under first-det and per-bin recall, lossless WebP. GDINO and Qwen sets were not delivered when this was written.

## 3. VLM yes/no (correct answer is yes on every frames200 frame)

Accuracy is set by range: every model says yes at 58-100 m and almost none at 150-221 m. Qwen3.5 0.8b/2b/4b/9b score .30/.32/.37/.42 on orin3 vLLM (HF the same within .02; H100 .31/.33/.41/.45), 32b .32, 35b .23, Gemma 3 4B .35. Strict parsing (first token exactly yes/no): invalid answers are 0 % everywhere except InternVL3.5 2B, 39 % invalid (strict accuracy .265 instead of .515). Gemma 4 E2B on orin3 HF answers a valid but wrong no on all 200 frames (0.000). H100 dumps cannot show invalid answers. Thor (vLLM bf16, one-token answers) scores Qwen3.5 0.8b/2b/4b/9b .265/.325/.345/.450, Gemma 3 4B .360, InternVL3.5 2B .250 with 0 % invalid by construction; it agrees with orin3 and the H100 on .94-.995 of frames (InternVL .75 against orin3's lenient reading).

## 4. Open items and caveats

- H100 TRT YOLO/YOLOE rows still differ from the H100's own PyTorch (match .78-.96), identical at FP16 and FP32, so most likely an engine input-geometry difference; engine shapes not recorded in the dumps.
- orin3 frames200 true-BGR dumps are missing (YOLO26 only from the 36 sequences); H100 YOLOE TRT FP16 dumps are empty.
- Not yet scored: GDINO base and Qwen JPEG sets, Thor VLM dumps.
- Precision of the VLM runs is not recorded in the files; H100 PyTorch default precision is assumed FP32.
