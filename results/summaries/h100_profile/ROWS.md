# H100 GPU2 (shared host) coverage: timed (T) / outputs saved (O); "-" = no row, INVALID rows excluded

| model | PT32 | PT16 | TRT16 | TRT32 | TRTTF32 | native(bf16/default) |
|---|---|---|---|---|---|---|
| alpamayo15 | - | - | - | - | - | To- |
| epona | - | - | - | - | - | To- |
| gdino_base | TO | t-O | TO | TO | TO | - |
| gdino_tiny | TO | t-O | TO | TO | TO | - |
| gemma4_e4b | - | - | - | - | - | TO |
| ovdeim_l | TO | - | - | - | - | - |
| ovdeim_m | TO | - | - | - | - | - |
| ovdeim_s | TO | - | - | - | - | - |
| qwen35_0.8b | - | - | - | - | - | TO |
| qwen35_2b | - | - | - | - | - | TO |
| qwen35_32b | - | - | - | - | - | TO |
| qwen35_35b | - | - | - | - | - | TO |
| qwen35_4b | - | - | - | - | - | TO |
| qwen35_9b | - | - | - | - | - | TO |
| rfdetr_2xl | TO | - | TO | TO | - | - |
| rfdetr_large | TO | - | TO | TO | - | - |
| rfdetr_medium | TO | - | TO | TO | - | - |
| rfdetr_nano | TO | - | TO | TO | - | - |
| rfdetr_small | TO | - | TO | TO | - | - |
| rfdetr_xl | TO | - | TO | TO | - | - |
| simlingo | - | - | - | - | - | To- |
| yolo11l | TO | To- | TO | TO | - | - |
| yolo11m | TO | To- | TO | TO | - | - |
| yolo11n | TO | To- | TO | TO | - | - |
| yolo11x | TO | To- | TO | TO | - | - |
| yolo26l | TO | To- | TO | To- | - | - |
| yolo26m | TO | To- | TO | To- | - | - |
| yolo26n | TO | To- | TO | To- | - | - |
| yolo26s | TO | To- | TO | To- | - | - |
| yolo26x | TO | To- | TO | To- | - | - |
| yoloe26l | TO | To- | TO | TO | - | - |
| yoloe26m | TO | To- | TO | TO | - | - |
| yoloe26n | TO | To- | TO | TO | - | - |
| yoloe26s | TO | To- | TO | TO | - | - |
| yoloe26x | TO | To- | TO | TO | - | - |
| yolov8l-worldv2 | TO | To- | - | - | - | - |
| yolov8m-worldv2 | TO | To- | - | - | - | - |
| yolov8s | TO | To- | TO | TO | - | - |
| yolov8s-worldv2 | TO | To- | - | - | - | - |
| yolov8x | TO | To- | TO | TO | - | - |

Legend: TO = timed and outputs saved; T o- = timed, outputs not saved; t- O = outputs only (untimed).
VLA/WAM backends return no detections by design (no output dump possible); VLM dumps are the synthetic yes/no box. Dump of 100+ frames required for O.
INVALID (excluded): yoloe26_trt_fp16_INVALID_ptfallback.csv (engines not loaded).
PT16 = half=True via local wrapper (ultralytics) or half() (GDINO). TRTTF32 = TF32 engine. FastWorld not run.

Missing cells (T/O): alpamayo15 native(bf16/default) no outputs; epona native(bf16/default) no outputs; gdino_base PT16 not timed; gdino_tiny PT16 not timed; simlingo native(bf16/default) no outputs; yolo11l PT16 no outputs; yolo11m PT16 no outputs; yolo11n PT16 no outputs; yolo11x PT16 no outputs; yolo26l PT16 no outputs; yolo26l TRT32 no outputs; yolo26m PT16 no outputs; yolo26m TRT32 no outputs; yolo26n PT16 no outputs; yolo26n TRT32 no outputs; yolo26s PT16 no outputs; yolo26s TRT32 no outputs; yolo26x PT16 no outputs; yolo26x TRT32 no outputs; yoloe26l PT16 no outputs; yoloe26m PT16 no outputs; yoloe26n PT16 no outputs; yoloe26s PT16 no outputs; yoloe26x PT16 no outputs; yolov8l-worldv2 PT16 no outputs; yolov8m-worldv2 PT16 no outputs; yolov8s PT16 no outputs; yolov8s-worldv2 PT16 no outputs; yolov8x PT16 no outputs
