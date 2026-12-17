# Scenario params

tracker_type    = 'sort' # ['sort', 'deep_sort']
prediction_type = 'linear' # ['linear', 'r2p2']
planner_type    = 'waypoints' # ['waypoints', 'fot', 'hybrid', 'rrtstar']
controller_type = 'pid' # ['pid', 'mpc']

distributed = True # [True, False]
perception_loc  = 'local' # ['local', 'cloud']
control_loc = 'local' # ['local', 'cloud']

local_server = '127.0.0.1'
local_port = 10200
cloud_server = '127.0.0.1'
cloud_port = 10201

deadline_enforcement = 'none' # ['none', 'static', 'dynamic']
tracking_deadline = None
planning_deadline = None

detector_type = 'yolo' 

# Simulator params

simulator_host = '127.0.0.1'
simulator_port = 2300
simulator_timeout = 10

simulator_camera_frequency = -1

camera_image_width = 960
camera_image_height = 512
camera_fov = 90.0

simulator_control_frequency = -1
simulator_fps = 10

# Service params

host="0.0.0.0"
port=5010

device='cpu' # used by torch for r2p2 computation

# Taken from control/flags.py

min_pid_steer_waypoint_distance = 5
min_pid_speed_waypoint_distance = 5

stop_for_traffic_lights = False
stop_for_people = False
stop_for_vehicles = False
stop_at_uncontrolled_junctions = False

traffic_light_min_distance = 5
traffic_light_max_distance = 20
traffic_light_max_angle = 0.6
vehicle_max_distance = 15
vehicle_max_angle = 0.4
person_distance_hit_zone = 35
person_angle_hit_zone = 0.15
person_distance_emergency_zone = 15
person_angle_emergency_zone = 0.5

throttle_max = 1.0
steer_gain = 0.5
brake_max = 1.0
coast_factor = 1.75

# Taken from prediction/flags.py

prediction_radius = 50
prediction_num_past_steps = 5
prediction_num_future_steps = 30
prediction_ego_agent = False
r2p2_model_path = '/home/erdos/workspace/pylot/dependencies/models/prediction/r2p2/r2p2-model.pt'

# Taken from planning/flags.py
target_speed = 10.0
obstacle_radius = 1.0
num_waypoints_ahead = 30
num_waypoints_behind = 10
obstacle_filtering_distance = 1.0

# Taken from perception/flags.py

static_obstacle_distance_threshold = 50.0
dynamic_obstacle_distance_threshold = 75.0

traffic_light_det_min_score_threshold = 0.3

tracking_num_steps = 10

min_matching_iou=0.5
obstacle_track_max_age=3
deep_sort_tracker_weights_path=__import__('os').path.expandvars('$CLASPR_MODELS/deep-sort-carla/feature_extractor')

obstacle_detection_gpu_index = 0
obstacle_detection_model_paths="/home/erdos/workspace/pylot/dependencies/models/obstacle_detection/faster-rcnn"
path_coco_labels = None
obstacle_detection_min_score_threshold = 0.5

timestamp_log_file = '/tmp/claspr_sc_timestamp_log.txt'

# CLASPR additions (not in Ch3): detector weights as a parameter, run directory,
# and overrides from a JSON object in $CLASPR_SC_PARAMS (set by the orchestrator).
detector_weights = 'yolov8x.pt'
detector_device = 0
log_dir = '/tmp/claspr_sc_logs'
detector_input_channel_order = 'rgb_to_bgr_swapped'  # Ch3 passes frame[:, :, ::-1] (RGB) to a BGR-expecting model; kept for parity
import json as _json, os as _os
if _os.environ.get('CLASPR_SC_PARAMS'):
    globals().update(_json.loads(_os.environ['CLASPR_SC_PARAMS']))

# CLASPR constant-time-headway gap law (gap_law False = Ch3 parity)
gap_law = False
gap_d0 = 15.0        # m, target gap at standstill (desired gap = d0 + h * v_ego)
gap_h = 1.5          # s
gap_kg = 0.6         # (m/s) per m of gap error
gap_hold_s = 1.0     # s of frame time to reuse the last good waypoints/gap when perception drops out
ego_half_length = 2.45  # lincoln mkz bounding box extent.x
gap_pid_kp = 0.06    # throttle per km/h of speed error
gap_pid_ki = 0.01
gap_v21 = False      # v2.1 variant: slew-limited command and v_ref, integral on gap error
gap_ki = 0.05        # (m/s) per m*s of gap error (v2.1)
gap_vref_slew = 2.0  # m/s^2 (v2.1)
gap_u_slew = 0.12    # throttle-brake units per control update (v2.1)
gap_fallback = 'coast'     # 'coast' (default) | 'ch3_stop' (v2/v3: hold gap_hold_s then brake)
gap_coast_s = 2.0        # s the leader keeps its last estimated speed after loss
gap_coast_decel = 1.5    # m/s^2 reference ramp-down after gap_coast_s
gap_integral = False     # integral on gap error (run_sc turns it on by default; gap_v21 also uses it)
gap_int_clamp = 1.5      # m/s anti-windup clamp
gap_int_lo = -3.0        # m: integrate only while the gap error is within [lo, hi]
gap_int_hi = 6.0
gap_vcap = 15.0      # m/s, ego speed cap
frame_encoding = 'zlib'   # 'jpeg' (quality jpeg_quality) or 'zlib' (Ch3)
jpeg_quality = 90
depth_encoding = '16bit1000'   # depth code of the jpeg path, see runners/depth_codec.py
if _os.environ.get('CLASPR_SC_PARAMS'):
    globals().update(_json.loads(_os.environ['CLASPR_SC_PARAMS']))
