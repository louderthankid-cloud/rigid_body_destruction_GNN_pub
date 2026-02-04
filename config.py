import os
import logging
import sys
#import json
#import h5py
#import torch

# Пути
#base_dir = r"C:\Users\admin\Desktop\proj2\dataset" #r"C:\Users\vikin\OneDrive\Рабочий стол\nikitaproekt\dataset" #

base_dir = os.path.dirname(os.path.abspath(__file__))

dataset_dir = os.path.join(base_dir, "dataset")
checkpoints_dir = os.path.join(base_dir, "checkpoints")

if sys.platform == "win32":
    blender_exe = r"D:\GP\Blender\blender.exe"
else:
    blender_exe = "blender"

blend_file = os.path.join(base_dir, "test_of_radius_and_fps_changes.blend")
python_script = os.path.join(base_dir, "blender_run.py")

if os.path.exists(dataset_dir):
    build_dirs = sorted([os.path.join(dataset_dir, d) for d in os.listdir(dataset_dir) if d.startswith('build_') and os.path.isdir(os.path.join(dataset_dir, d))])
    cache_path = os.path.join(dataset_dir, "indices_cache.json")
else:
    build_dirs = []

if build_dirs:
    first_build_dir = build_dirs[0]
    meta_dir = os.path.join(first_build_dir, 'metadata')
    data_dirs = [os.path.join(b, 'data') for b in build_dirs]
else:
    first_build_dir = None
    meta_dir = None
    data_dirs = []
    graphs_dir = None

# Гиперпараметры
loss_mode = 'single'  # 'single', 'rollout', 'combined'
use_rollout = False
sequence_length = 6
rollout_seq_len = 60
num_epochs = 100
patience = 20 # 20
scaler_patience = 5 # 5
batch_size = 8 #из-за усложнённого графа упираемся в 16 гб на видюхе
effective_batch = 8
learning_rate = 1e-4
validation_epoch = 1
val_interval_steps = 5000

generator_seed = 7
save_interval_hours = 1 / 3#0#12

# оркестратор
default_start_seed = 0
default_count = 20   
default_workers = 2 #15  

# сим
base_fps = 24
sim_frames = 100
start_frame = 1
current_build_name = "build_252_speed_test_opt"

ball_radius = 10.0 # важно изменять под модельку
ball_radius_jitter = 0.15
ball_height_offset = 1.0
ball_speed_range = (40.0, 50.0)
min_release_distance = 0.15

# граф
spatial_max_neighbors = 16
expansion_hops = 1
activator_threshold = 0.3
collision_epsilon = 0.5
safety_factor = 0.05
stop_patience = 2
min_sim_frames = 1

spatial_radius = 2.0
spatial_table_size = 10000
stop_vel_threshold = 0.05 
stop_ang_threshold = 0.1

curriculum_stages = [
    {
        "name": "Early_Dynamics",
        "slice": slice(0, 20 - sequence_length + 1),     
        "patience": 5,            
        "stop_loss": 1.2,
        "batch_size": 128,          
    },
    #{
    #    "name": "Late_Stability",
    #    "slice": slice(20 - sequence_length + 1, None),  
    #    "patience": 10,
    #    "stop_loss": 0.5,
    #    "batch_size": 32,  
    #},
    {
        "name": "Full_Sequence",
        "slice": slice(None),      
        "patience": 15,            
        "stop_loss": 0.0,
        "batch_size": 16,             
    }
]

break_point = 0.1

# валидационная выборка 
val_target_build_id = 0
val_target_seed_id = 0

# параметры модели
node_input_size=15
latent_size=256
hidden_size=256
num_message_passing_steps=6
output_size=6
edge_feat_size=10 # 3 + 3 от rel_vel

has_rel_quat = True

try:
    import torch
    has_torch = True
except ImportError:
    has_torch = False

num_threads = max(1, os.cpu_count() // 2 if os.cpu_count() else 1)

if has_torch:
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cpu':
        torch.set_num_threads(num_threads)
else:
    device = 'cpu'

acc_loss_multiplier = 1.0

transform_types = {
    #'edge_threshold': 'none',
    # мб те, что ниже:
    #'mass': 'log1p',
    #'vel': 'log1p',  
    #'ang_vel': 'log1p',     
    #'acc': 'log1p',       
    #'ang_acc': 'log1p',   
}
use_normalize = {
    'pos': True,
    'vel': True,
    'rot': False, #False
    'ang_vel': True,
    'mass': True,
    'edge_dynamic': True,
    'edge_threshold': True,
    'edge_use_breaking': False,
    'edge_rel_quat': False,
    'acc': True,
    'ang_acc': True
}

# веса
single_weight = 0.7   
rollout_weight = 0.3   
rollout_pos_weight = 0.0  
rollout_vel_weight = 0.0
rollout_rot_weight = 1.0 
rollout_ang_weight = 0.0 

rel_edge_weight = 1.0
rel_dist_weight = 1.0
rel_quat_weight = 1.0

# Logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
logger.addHandler(handler)

'''
# Load metadata
meta_path = os.path.join(meta_dir, "metadata_seed_0.json")
with open(meta_path, 'r') as f:
    meta = json.load(f)
dt = 1.0 / float(meta['fps'])
'''

floor_pos = [0.0, 0.0, 0.0]
floor_rot = [1.0, 0.0, 0.0, 0.0]

logger.info(f"Detected has_rel_quat={has_rel_quat}")
