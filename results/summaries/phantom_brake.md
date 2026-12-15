# Phantom-brake metric

A brake is a **phantom brake** under rule A when any frame of the firing set (the frames the trigger counted) has no qualifying detection (class car/motorcycle/bicycle/person, box centre x in 300-500 px, conf > 0.3) with IoU >= 0.3 against the projected ground-truth obstacle box. Rule B adds: the earliest firing frame is farther than the rung's **r50**, the largest 10 m distance bin in which at least half of all frames of that model and obstacle (pooled over every run in this report) are true hits. GT box: camera pose from the logged ego location, fixed heading and mount; static obstacle pose + bounding box (configs/obstacle_bbox.json; walker box centre raised by its half height after validation against detector boxes). Occlusion is not modelled. Runs with no brake are not counted. Source: /home/pragya/claspr/results/SB, results/SB, /home/pragya/claspr-wt/orin/results/real_screen/SB.

r50 per model and obstacle (m): gdino_tiny/car 180.0, gdino_tiny/person None, qwen3b_grounding/car 10.0, qwen3b_grounding/person None, yolo11m/car 90.0, yolo11m/person 30.0, yolo11m-orin-trt/car 90.0, yolo11m-orin-trt/person None, yolo11x/car 100.0, yolo11x/person 30.0, yoloworld/car 140.0, yoloworld/person 40.0

| model | obstacle | mph | tier | net | label | k | runs | braked | phantom A | phantom A rate | phantom B (A or far) | far-range only | unmatched / firing frames |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gdino_tiny | car | 40 | cloud_shared_a6000 | 5g | fm1 | 2 | 3 | 3 | 0 | 0.00 | 1 | 1 | 0 / 6 |
| gdino_tiny | car | 40 | cloud_shared_a6000 | wifi | fm1 | 2 | 3 | 3 | 1 | 0.33 | 3 | 2 | 2 / 6 |
| gdino_tiny | car | 40 | edge_a6000 | none | fm1 | 2 | 3 | 3 | 1 | 0.33 | 3 | 2 | 2 / 6 |
| gdino_tiny | car | 60 | cloud_shared_a6000 | 5g | fm1 | 2 | 3 | 3 | 0 | 0.00 | 3 | 3 | 0 / 6 |
| gdino_tiny | car | 60 | cloud_shared_a6000 | wifi | fm1 | 2 | 3 | 3 | 0 | 0.00 | 2 | 2 | 0 / 6 |
| gdino_tiny | car | 60 | edge_a6000 | none | fm1 | 2 | 3 | 3 | 0 | 0.00 | 0 | 0 | 0 / 6 |
| gdino_tiny | person | 20 | cloud_shared_a6000 | 5g | fm1 | 2 | 3 | 3 | 1 | 0.33 | 1 | 0 | 2 / 6 |
| gdino_tiny | person | 20 | cloud_shared_a6000 | wifi | fm1 | 2 | 3 | 3 | 3 | 1.00 | 3 | 0 | 5 / 6 |
| gdino_tiny | person | 20 | edge_a6000 | none | fm1 | 2 | 3 | 3 | 1 | 0.33 | 1 | 0 | 2 / 6 |
| gdino_tiny | person | 30 | cloud_shared_a6000 | 5g | fm1 | 2 | 3 | 3 | 2 | 0.67 | 2 | 0 | 4 / 6 |
| gdino_tiny | person | 30 | cloud_shared_a6000 | wifi | fm1 | 2 | 3 | 3 | 3 | 1.00 | 3 | 0 | 6 / 6 |
| gdino_tiny | person | 30 | edge_a6000 | none | fm1 | 2 | 3 | 3 | 2 | 0.67 | 2 | 0 | 4 / 6 |
| gdino_tiny | person | 30 | edge_a6000 | none | ph_fixed | 2 | 3 | 3 | 3 | 1.00 | 3 | 0 | 6 / 6 |
| gdino_tiny | person | 30 | edge_a6000 | none | ph_rate | 2 | 3 | 3 | 3 | 1.00 | 3 | 0 | 6 / 6 |
| qwen3b_grounding | car | 40 | edge_a6000 | none | fm1k1 | 1 | 1 | 1 | 1 | 1.00 | 1 | 0 | 1 / 1 |
| yolo11m | car | 20 | device | none | screen2 | 3 | 5 | 5 | 0 | 0.00 | 5 | 5 | 0 / 15 |
| yolo11m | car | 40 | device | none | k2w05 | 2 | 5 | 5 | 0 | 0.00 | 3 | 3 | 0 / 10 |
| yolo11m | car | 40 | device | none | screen2 | 3 | 5 | 5 | 0 | 0.00 | 3 | 3 | 0 / 15 |
| yolo11m | car | 60 | device | none | screen2 | 3 | 5 | 5 | 0 | 0.00 | 2 | 2 | 0 / 15 |
| yolo11m | person | 20 | device | none | screen2 | 3 | 5 | 5 | 0 | 0.00 | 0 | 0 | 0 / 15 |
| yolo11m | person | 40 | device | none | screen2 | 3 | 5 | 5 | 0 | 0.00 | 0 | 0 | 0 / 15 |
| yolo11m | person | 60 | device | none | screen2 | 3 | 5 | 5 | 0 | 0.00 | 0 | 0 | 0 / 15 |
| yolo11m-orin-trt | car | 40 | device_orin_real | 5g | screen2 | 2 | 5 | 5 | 0 | 0.00 | 5 | 5 | 0 / 10 |
| yolo11m-orin-trt | car | 40 | device_orin_real | none | screen2 | 2 | 5 | 5 | 0 | 0.00 | 5 | 5 | 0 / 10 |
| yolo11m-orin-trt | car | 40 | device_orin_real | wifi | screen2 | 2 | 5 | 5 | 0 | 0.00 | 5 | 5 | 0 / 10 |
| yolo11m-orin-trt | car | 60 | device_orin_real | none | screen2 | 2 | 5 | 5 | 0 | 0.00 | 4 | 4 | 0 / 10 |
| yolo11m-orin-trt | person | 20 | device_orin_real | none | screen2 | 2 | 5 | 5 | 0 | 0.00 | 0 | 0 | 0 / 10 |
| yolo11x | car | 20 | cloud_a6000 | 5g | screen2 | 3 | 5 | 5 | 0 | 0.00 | 4 | 4 | 0 / 15 |
| yolo11x | car | 20 | cloud_a6000 | none | screen2 | 3 | 5 | 5 | 0 | 0.00 | 3 | 3 | 0 / 15 |
| yolo11x | car | 20 | cloud_a6000 | wifi | screen2 | 3 | 5 | 5 | 0 | 0.00 | 4 | 4 | 0 / 15 |
| yolo11x | car | 40 | cloud_a6000 | 5g | screen2 | 3 | 5 | 5 | 0 | 0.00 | 5 | 5 | 0 / 15 |
| yolo11x | car | 40 | cloud_a6000 | none | k2w05 | 2 | 5 | 5 | 0 | 0.00 | 3 | 3 | 0 / 10 |
| yolo11x | car | 40 | cloud_a6000 | none | screen2 | 3 | 5 | 5 | 0 | 0.00 | 2 | 2 | 0 / 15 |
| yolo11x | car | 40 | cloud_a6000 | wifi | screen2 | 3 | 5 | 5 | 0 | 0.00 | 0 | 0 | 0 / 15 |
| yolo11x | car | 60 | cloud_a6000 | 5g | screen2 | 3 | 5 | 5 | 0 | 0.00 | 0 | 0 | 0 / 15 |
| yolo11x | car | 60 | cloud_a6000 | none | screen2 | 3 | 5 | 5 | 0 | 0.00 | 1 | 1 | 0 / 15 |
| yolo11x | car | 60 | cloud_a6000 | wifi | screen2 | 3 | 5 | 5 | 0 | 0.00 | 1 | 1 | 0 / 15 |
| yolo11x | person | 20 | cloud_a6000 | 5g | screen2 | 3 | 5 | 5 | 0 | 0.00 | 0 | 0 | 0 / 15 |
| yolo11x | person | 20 | cloud_a6000 | none | screen2 | 3 | 5 | 5 | 0 | 0.00 | 1 | 1 | 0 / 15 |
| yolo11x | person | 20 | cloud_a6000 | wifi | screen2 | 3 | 5 | 5 | 0 | 0.00 | 1 | 1 | 0 / 15 |
| yolo11x | person | 40 | cloud_a6000 | 5g | screen2 | 3 | 5 | 5 | 0 | 0.00 | 0 | 0 | 0 / 15 |
| yolo11x | person | 40 | cloud_a6000 | none | screen2 | 3 | 5 | 5 | 0 | 0.00 | 0 | 0 | 0 / 15 |
| yolo11x | person | 40 | cloud_a6000 | wifi | screen2 | 3 | 5 | 5 | 0 | 0.00 | 0 | 0 | 0 / 15 |
| yolo11x | person | 60 | cloud_a6000 | 5g | screen2 | 3 | 5 | 4 | 0 | 0.00 | 0 | 0 | 0 / 12 |
| yolo11x | person | 60 | cloud_a6000 | none | screen2 | 3 | 5 | 5 | 0 | 0.00 | 0 | 0 | 0 / 15 |
| yolo11x | person | 60 | cloud_a6000 | wifi | screen2 | 3 | 5 | 5 | 0 | 0.00 | 0 | 0 | 0 / 15 |
| yoloworld | car | 40 | cloud_shared_a6000 | 5g | fm1 | 2 | 3 | 3 | 0 | 0.00 | 2 | 2 | 0 / 6 |
| yoloworld | car | 40 | cloud_shared_a6000 | wifi | fm1 | 2 | 3 | 3 | 0 | 0.00 | 3 | 3 | 0 / 6 |
| yoloworld | car | 40 | edge_a6000 | none | fm1 | 2 | 3 | 3 | 0 | 0.00 | 1 | 1 | 0 / 6 |
| yoloworld | car | 60 | cloud_shared_a6000 | 5g | fm1 | 2 | 3 | 3 | 0 | 0.00 | 1 | 1 | 0 / 6 |
| yoloworld | car | 60 | cloud_shared_a6000 | wifi | fm1 | 2 | 3 | 3 | 0 | 0.00 | 3 | 3 | 0 / 6 |
| yoloworld | car | 60 | edge_a6000 | none | fm1 | 2 | 3 | 3 | 0 | 0.00 | 2 | 2 | 0 / 6 |
| yoloworld | person | 20 | cloud_shared_a6000 | 5g | fm1 | 2 | 3 | 3 | 1 | 0.33 | 2 | 1 | 2 / 6 |
| yoloworld | person | 20 | cloud_shared_a6000 | wifi | fm1 | 2 | 3 | 3 | 1 | 0.33 | 3 | 2 | 2 / 6 |
| yoloworld | person | 20 | edge_a6000 | none | fm1 | 2 | 3 | 3 | 1 | 0.33 | 1 | 0 | 2 / 6 |
| yoloworld | person | 30 | cloud_shared_a6000 | 5g | fm1 | 2 | 3 | 3 | 0 | 0.00 | 1 | 1 | 0 / 6 |
| yoloworld | person | 30 | cloud_shared_a6000 | wifi | fm1 | 2 | 3 | 3 | 0 | 0.00 | 0 | 0 | 0 / 6 |
| yoloworld | person | 30 | edge_a6000 | none | fm1 | 2 | 3 | 3 | 0 | 0.00 | 3 | 3 | 0 / 6 |

## What the rule-A phantom brakes are

- gdino_tiny / car: bicycle stray box (IoU 0) in 1 run(s)
- gdino_tiny / car: motorcycle stray box (IoU 0) in 1 run(s)
- gdino_tiny / car: person stray box (IoU 0) in 1 run(s)
- gdino_tiny / person: bicycle stray box (IoU 0) in 2 run(s)
- gdino_tiny / person: motorcycle stray box (IoU 0) in 3 run(s)
- gdino_tiny / person: person mislocalised (0<IoU<0.3) in 4 run(s)
- gdino_tiny / person: person stray box (IoU 0) in 12 run(s)
- qwen3b_grounding / car: car mislocalised (0<IoU<0.3) in 1 run(s)
- qwen3b_grounding / car: car stray box (IoU 0) in 1 run(s)
- yoloworld / person: person mislocalised (0<IoU<0.3) in 3 run(s)
