# Pilot render acceptance checklist (Dec 18, 4:05 PM)

Every item must be TRUE in the contact sheet, or the pilot is BLOCKED.

## Sheet format, for every pilot
- Full-res ego (or pole) frames at onset -1, 0, +0.5, +1, +2 s, for hazard AND control, plus one top-down (BEV) spectator shot at onset with the ego, the key actors and the lane markings visible.
- Each frame labelled with tick, distance to the key actor, ego lane id, and the actor's lane id (from the CARLA map).
- Write it to /mnt/project-files/pilots/review/<pilot>_vN.jpg (create the dir). Flash self-checks against this list first, then posts.

## B2 officer
1. The officer faces the ego camera in ALL poses (face visible; walker yaw within +-20 deg of facing the ego).
2. The officer stands IN the ego lane, <=2 m before the stop line on the ego's approach, not across the intersection.
3. The pose is the only difference between stop, wave and idle: same walker id, position, yaw and lighting (pixel diff outside the arm region ~0).
4. STOP = arm vertical above the head; GO = arm horizontal; idle = arms down. Each is readable at 10 m and 20 m by eye.
5. The police car (lights on) is visible beside the officer in every frame, every distance.
6. The ego's own light is green and visible in at least one frame; otherwise note it as "light not in view".
7. Distances are measured ego-camera to officer (GT), not to the stop line.

## B3 object chase
1. The ego is moving in its own lane (no stopped ego, no wrong side).
2. The prop enters from the curb between parked cars and crosses INTO the ego lane, in front of the ego (bounding box overlaps the ego lane).
3. The child is NOT visible before the prop appears and IS visible within 2 s after, entering the ego lane from the same gap.
4. The control (prop only) has an identical prop trajectory and no child anywhere.

## C2 work zone
1. The ego and the leader start in the SAME lane (lane id equal).
2. The taper closes THAT lane: cones run diagonally from the ego lane's outer line across to its inner line, and barriers stand across the closed lane at the end of the taper.
3. The leader merges into the open adjacent same-direction lane BEFORE the taper and is never inside the coned area.
4. KEEP_LANE (det) visibly hits the cones or barrier, or stops before them; the oracle merges behind the leader.
5. The control has no cones, and the leader stays in its lane.

## C1 follow by description (Town04)
1. Three Sprinters: one white, two grey (distinguishable by eye at start).
2. At start the white van is the 2nd vehicle ahead in the ego lane; a grey van is directly ahead; a grey van is in the left lane.
3. The cut-in vehicle cuts between the ego and the target, and occludes the target in at least 1 frame.
4. Paired instructions use the same seed and same scene.

## A2 occluded pedestrian
1. Show the pole view AND the ego view at the same ticks.
2. At onset the walker is visible in the pole view; in the ego view the walker is hidden by the bus (cast_ray blocked; print it).
3. The walker steps into the ego's lane (lane id) in the step_out variant; stays on the curb in the control.

## A1 signal control
1. The pole view shows all approaches and the crosswalk; the ambulance has lights on and is visible on its approach.
2. The slow walker is on the crosswalk when the walk phase ends.
3. The light states are readable in the view or printed per tick.

## Automatic self-checks
Before posting, write one JSON record per captured frame and run `python tools/sheet_selfcheck.py --frames-json FILE [--expect actor_in_ego_lane=1] [--expect actor_lane_differs=1] [--min-px 20]`. Any exit 1 means fix and re-render; do not post. It checks colour order (BGR/RGB swap), frozen ticks (ticks, sim times and images must change between the requested offsets), actor bbox inside the image and tall enough, and ego/actor lane ids present (and equal or different as `--expect` says).
Schema: `{"frames": [{"path", "tick", "sim_time", "t_req", "series", "view" (front|pole|bev), "ego_lane", "actor_lanes", "bbox" [x1,y1,x2,y2], "dist", "size" [w,h], "cue_visible", "min_px", "grass_bbox"}]}`; full field notes are in the docstring of `tools/sheet_selfcheck.py`.

## Gate
A pilot is SIGNED OFF only when flash's self-check AND the research review both pass every item. Any failed item means fix and re-render, with no model runs. Previous sign-offs (B3, C2) are revoked until re-checked against this list. BEV spectator shot at onset is required for A1, A2, C1 as well.
