import os
import numpy as np
import torch
import h5py
import json
import re
import random
import glob
from tqdm import tqdm
from torch_geometric.data import Batch
from torch.amp import autocast
import torch.nn.functional as F
from torch_geometric.utils import degree
import time
import sys
from functools import lru_cache

from config import dataset_dir, device, logger, sequence_length  # импорт из config

eps = 1e-8

class SmartProgress:
    def __init__(self, iterable, desc="Progress", log_interval=30, **kwargs):
        self.iterable = iterable
        self.desc = desc
        self.log_interval = log_interval  # В секундах (для режима без tqdm)
        
        self.is_interactive = sys.stdout.isatty()
        
        if os.environ.get('NO_TQDM') == '1':
            self.is_interactive = False

        self.postfix = {}
        self.n = 0
        try:
            self.total = len(iterable)
        except:
            self.total = None
            
        self.start_time = time.time()
        self.last_log_time = time.time()
        
        if self.is_interactive:
            # Создаем обычный tqdm
            self.pbar = tqdm(iterable, desc=desc, **kwargs)
        else:
            self.pbar = None
            logger.info(f"Начало цикла: {desc} (Total: {self.total if self.total else '?'})")

    def __iter__(self):
        if self.is_interactive:
            for item in self.pbar:
                self.n += 1
                yield item
        else:
            # для докера, чтобы не спамил
            for item in self.iterable:
                self.n += 1
                yield item
                
                current_time = time.time()
                if current_time - self.last_log_time > self.log_interval:
                    self._log_status()
                    self.last_log_time = current_time
                    for handler in logger.handlers:
                        handler.flush()
            
            self._log_status(final=True)

    def set_postfix(self, ordered_dict=None, **kwargs):
        if ordered_dict:
            self.postfix.update(ordered_dict)
        self.postfix.update(kwargs)
        
        if self.is_interactive:
            self.pbar.set_postfix(self.postfix)
    
    def set_description(self, desc):
        self.desc = desc
        if self.is_interactive:
            self.pbar.set_description(desc)

    def _log_status(self, final=False):
        elapsed = time.time() - self.start_time
        
        metrics_str = ", ".join([f"{k}={v}" for k, v in self.postfix.items()])
        
        if self.total:
            percent = (self.n / self.total) * 100
            status_msg = f"[{self.desc}] {self.n}/{self.total} ({percent:.0f}%) | Time: {elapsed:.0f}s | {metrics_str}"
        else:
            status_msg = f"[{self.desc}] Step {self.n} | Time: {elapsed:.0f}s | {metrics_str}"
            
        logger.info(status_msg)
        
        for handler in logger.handlers:
            handler.flush()
            
        sys.stdout.flush()
        sys.stderr.flush()

def check_has_rel_quat(seed_ids, steps_per_seed, base_dir):
    if not seed_ids:
        return False
    first_key = seed_ids[0]
    b_id, s_id = first_key
    steps_list = steps_per_seed[first_key]
    if not steps_list:
        return False
    first_step_key = steps_list[0]
    first_step_data = get_step_data(b_id, s_id, first_step_key, base_dir=dataset_dir)
    return first_step_data.get('edge_rel_quat') is not None

def load_seed_graph(build_id, seed_id, base_dir=dataset_dir):
    build_dir = os.path.join(base_dir, build_id)
    graphs_dir = os.path.join(build_dir, 'graphs')
    centers_graph_file = os.path.join(graphs_dir, f"seed_{seed_id}_graph_fractured_centers.h5")
    with h5py.File(centers_graph_file, 'r') as f:
        edges_np = f['edges'][:]
        static_edge_attr_np = f['edge_attr'][:]
        objects = f['objects'][:]
        active_np = objects['active']
    edge_index = torch.tensor(edges_np.T, dtype=torch.long, device=device)
    static_edge_attr = torch.tensor(static_edge_attr_np, dtype=torch.float32, device=device)
    breaking_threshold = static_edge_attr[:, 1:2]
    meta_dir = os.path.join(base_dir, build_id, 'metadata')
    meta_path = os.path.join(meta_dir, f"metadata_seed_{seed_id}.json")
    with open(meta_path, 'r') as f:
        meta = json.load(f)
    dt_build = 1.0 / float(meta['fps'])
    return edge_index, static_edge_attr, breaking_threshold, dt_build, active_np

def load_build_graph(build_id, base_dir=dataset_dir):
    build_dir = os.path.join(base_dir, build_id)
    graphs_dir = os.path.join(build_dir, 'graphs')
    centers_graph_file = os.path.join(graphs_dir, "graph_fractured_centers.h5")
    with h5py.File(centers_graph_file, 'r') as f:
        edges_np = f['edges'][:]
        static_edge_attr_np = f['edge_attr'][:]
    edge_index = torch.tensor(edges_np.T, dtype=torch.long, device=device)
    static_edge_attr = torch.tensor(static_edge_attr_np, dtype=torch.float32, device=device)
    breaking_threshold = static_edge_attr[:, 1:2]
    meta_dir = os.path.join(os.path.join(base_dir, build_id), 'metadata')
    meta_path = os.path.join(meta_dir, "metadata_seed_0.json")
    with open(meta_path, 'r') as f:
        meta = json.load(f)
    dt_build = 1.0 / float(meta['fps'])
    #fps = meta.get('fps', 24.0)  # Default if missing
    #if isinstance(fps, list): fps = fps[0]  # If list, take first (or average?)
    #dt_build = 1.0 / float(fps)  # Ensure scalar
    return edge_index, static_edge_attr, breaking_threshold, dt_build

def load_static_data(build_id, seed_id, base_dir=dataset_dir):
    """
    Загружает данные, которые НЕ меняются между шагами симуляции (массы, радиусы, имена, констрэйнты).
    """
    seed_clean = str(seed_id)
    if seed_clean.startswith("seed_"):
        seed_clean = seed_clean[len("seed_"):]

    build_dir = os.path.join(base_dir, build_id)
    graphs_dir = os.path.join(build_dir, 'graphs')
    default_centers_path = os.path.join(graphs_dir, "default_centers.h5")
    constraint_path = os.path.join(graphs_dir, "constraints.h5")
    metadata_dir = os.path.join(build_dir, "metadata")
    meta_path = os.path.join(metadata_dir, f"metadata_seed_{seed_clean}.json")

    # Metadata
    with open(meta_path, 'r') as f:
        meta = json.load(f)
    fps = meta['fps']
    dt = 1.0 / fps

    # Default Centers
    with h5py.File(default_centers_path, 'r') as df:
        d_names_bytes = df['names'][:]
        d_names = [n.decode('utf-8') for n in d_names_bytes]
        d_positions = df['positions'][:]     # (N_total, 3)
        d_quaternions = df['quaternions'][:] # (N_total, 4)
        d_masses = df['masses'][:]           # (N_total,)
        d_radii = df['radii'][:]             # (N_total,)
        d_roles_str = [r.decode('utf-8') for r in df['roles'][:]]
        
        global_name_to_idx = {n: i for i, n in enumerate(d_names)}
        N_total = len(d_names)
        d_roles = np.array([0 if r == 'fractured' else 1 if r == 'projectile' else 2 for r in d_roles_str], dtype=np.int64)

    # Constraints
    if os.path.exists(constraint_path):
        with h5py.File(constraint_path, 'r') as f:
            edges_c = f['edges'][:]
            thr_c = f['thr'][:]
            use_break_c = f['use_breaking'][:]
        diffs = d_positions[edges_c[:,0]] - d_positions[edges_c[:,1]]
        initial_dists_c = np.linalg.norm(diffs, axis=1)
    else:
        edges_c = np.zeros((0,2), dtype=np.int32)
        thr_c = np.zeros((0,), dtype=np.float32)
        use_break_c = np.zeros((0,), dtype=np.bool_)
        initial_dists_c = np.zeros((0,), dtype=np.float32)

    return {
        'dt': dt,
        'd_positions': d_positions,
        'd_quaternions': d_quaternions,
        'd_masses': d_masses,
        'd_radii': d_radii,
        'd_roles': d_roles,
        'global_name_to_idx': global_name_to_idx,
        'N_total': N_total,
        'edges_c': edges_c,
        'thr_c': thr_c,
        'use_break_c': use_break_c,
        'initial_dists_c': initial_dists_c,
        'seed_clean': seed_clean 
    }

def get_step_data(build_id, seed_id, step_key, base_dir=dataset_dir, static_data=None):
    seed_clean = str(seed_id)
    if seed_clean.startswith("seed_"):
        seed_clean = seed_clean[len("seed_"):]

    build_dir = os.path.join(base_dir, build_id)
    data_dir = os.path.join(build_dir, 'data')
    file_path = os.path.join(data_dir, f"seed_{seed_clean}.h5")
    
    if static_data is None:
        static_data = load_static_data(build_id, seed_id, base_dir)

    dt = static_data['dt']
    d_positions = static_data['d_positions']
    d_quaternions = static_data['d_quaternions']
    d_masses = static_data['d_masses']
    d_radii = static_data['d_radii']
    d_roles = static_data['d_roles']
    global_name_to_idx = static_data['global_name_to_idx']
    N_total = static_data['N_total']
    
    seed_clean = static_data['seed_clean']
    
    full_pos = d_positions.copy()
    full_vel = np.zeros((N_total, 3), dtype=np.float32)
    full_rot = d_quaternions.copy()
    full_ang = np.zeros((N_total, 3), dtype=np.float32)
    full_mass = d_masses.reshape(-1, 1).astype(np.float32)
    full_active = np.full((N_total, 1), -1.0, dtype=np.float32) # Default = -1 

    with h5py.File(file_path, 'r') as f:
        if step_key not in f:
            raise ValueError(f"Step {step_key} not found in {file_path}")
        grp = f[step_key]
        
        obj_table = grp['objects/table'][:]
        step_names = [row['name'].decode('utf-8') for row in obj_table]
        
        step_global_indices = [global_name_to_idx[n] for n in step_names]
        step_global_indices = np.array(step_global_indices, dtype=np.int64)
        
        s_pos = grp['objects/positions'][:]
        s_vel = grp['objects/velocities'][:]
        s_rot = grp['objects/rotations'][:]
        s_ang = grp['objects/ang_velocities'][:]
        
        if 'active' in obj_table.dtype.names:
            s_active = obj_table['active'][:].astype(np.float32).reshape(-1, 1)
        else:
            s_active = np.ones((len(step_names), 1), dtype=np.float32)

        full_pos[step_global_indices] = s_pos
        full_vel[step_global_indices] = s_vel
        full_rot[step_global_indices] = s_rot
        full_ang[step_global_indices] = s_ang
        full_active[step_global_indices] = s_active

        x_full = np.hstack((full_pos, full_vel, full_rot, full_ang, full_mass, full_active))

        edges_local = grp['graph/edges'][:] 
        
        if edges_local.shape[0] > 0:
            edges_global = step_global_indices[edges_local] 
        else:
            edges_global = np.zeros((0, 2), dtype=np.int32)

        edge_attr_raw = grp['graph/edge_attr'][:] 
        edge_dists = grp['graph/edge_dists'][:]
        
        edge_use_breaking = (edge_attr_raw[:, 0] > 0).astype(np.uint8)
        edge_threshold = edge_attr_raw[:, 1]  
        
        edge_rel_quat = None
        if 'graph/edge_rel_quat' in grp:
            edge_rel_quat = grp['graph/edge_rel_quat'][:]

    step_data = {
        'x': x_full,                   
        'edges': edges_global,         
        'edge_dists': edge_dists,
        'edge_use_breaking': edge_use_breaking,
        'edge_threshold': edge_threshold,
        'edge_rel_quat': edge_rel_quat,
        'dt': dt,
        
        'masses': d_masses,
        'radii': d_radii,
        'roles': d_roles,
        'initial_pos': d_positions,   
        
        'constraint_edges': static_data['edges_c'],
        'constraint_thr': static_data['thr_c'],
        'constraint_use_breaking': static_data['use_break_c'],
        'initial_constraint_dists': static_data['initial_dists_c'],
        
        'N_total': N_total
    }
    
    return step_data

# вариант для модуля датасета, при котором не открываем постоянно одни и те же файлы, надо посмотреть по памяти
def get_sequence_dynamic_data(build_id, seed_id, step_keys, base_dir, static_data):
    seed_clean = str(seed_id)
    if seed_clean.startswith("seed_"):
        seed_clean = seed_clean[len("seed_"):]

    build_dir = os.path.join(base_dir, build_id)
    file_path = os.path.join(build_dir, 'data', f"seed_{seed_clean}.h5")
    
    global_name_to_idx = static_data['global_name_to_idx']
    
    sequence_results = {} # Словарь для временного хранения, чтобы вернуть в нужном порядке
    
    # Сортируем ключи, чтобы читать файл линейно 
    sorted_keys = sorted(step_keys)
    
    try:
        with h5py.File(file_path, 'r') as f:
            for key in sorted_keys:
                if key not in f:
                    continue
                    
                grp = f[key]
                
                # 1. Индексы
                obj_table = grp['objects/table'][:]
                step_names = [row['name'].decode('utf-8') for row in obj_table]
                step_global_indices = [global_name_to_idx[n] for n in step_names]
                
                # 2. Динамика
                s_pos = grp['objects/positions'][:]
                s_vel = grp['objects/velocities'][:]
                s_rot = grp['objects/rotations'][:]
                s_ang = grp['objects/ang_velocities'][:]
                
                if 'active' in obj_table.dtype.names:
                    s_active = obj_table['active'][:].astype(np.float32).reshape(-1, 1)
                else:
                    s_active = np.ones((len(step_names), 1), dtype=np.float32)

                # 3. Граф
                edges_local = grp['graph/edges'][:]
                if edges_local.shape[0] > 0:
                    s_g_idxs_np = np.array(step_global_indices, dtype=np.int64)
                    edges_global = s_g_idxs_np[edges_local]
                else:
                    edges_global = np.zeros((0, 2), dtype=np.int32)
                    
                edge_attr_raw = grp['graph/edge_attr'][:] 
                edge_dists = grp['graph/edge_dists'][:]
                
                edge_rel_quat = None
                if 'graph/edge_rel_quat' in grp:
                    edge_rel_quat = grp['graph/edge_rel_quat'][:]

                sequence_results[key] = {
                    'indices': step_global_indices,
                    'pos': s_pos, 'vel': s_vel, 'rot': s_rot, 'ang': s_ang,
                    'active': s_active,
                    'edges': edges_global,
                    'edge_attr': edge_attr_raw,
                    'edge_dists': edge_dists,
                    'edge_rel_quat': edge_rel_quat
                }
    except Exception as e:
        print(f"Error reading sequence {build_id}/{seed_id}: {e}")
        raise e
            
    final_list = []
    for k in step_keys:
        if k in sequence_results:
            final_list.append(sequence_results[k])
        else:
             raise ValueError(f"Step {k} missing in read sequence for {seed_id}")
             
    return final_list

def is_valid_data(step_data):
    for key in ['x', 'edge_attr', 'edge_use_breaking']:
        if key in step_data:
            if np.any(np.isnan(step_data[key])) or np.any(np.isinf(step_data[key])):
                return False
        if 'edge_rel_quat' in step_data and step_data['edge_rel_quat'] is not None:
            if np.any(np.isnan(step_data['edge_rel_quat'])) or np.any(np.isinf(step_data['edge_rel_quat'])):
                return False
    return True

def is_dynamic_step(current_data, next_data, epsilon_pos=1e-4, epsilon_vel=1e-4, epsilon_rot=1e-4, epsilon_ang=1e-4):
    if next_data is None:
        return False  
    
    curr_x = torch.tensor(current_data['x'], dtype=torch.float32)
    next_x = torch.tensor(next_data['x'], dtype=torch.float32)
    
    pos_diff = torch.mean(torch.abs(next_x[:, 0:3] - curr_x[:, 0:3]))  
    vel_diff = torch.mean(torch.abs(next_x[:, 3:6] - curr_x[:, 3:6]))
    rot_diff = torch.mean(torch.abs(next_x[:, 6:10] - curr_x[:, 6:10]))
    ang_diff = torch.mean(torch.abs(next_x[:, 10:13] - curr_x[:, 10:13]))
    
    return (pos_diff > epsilon_pos) or (vel_diff > epsilon_vel) or (rot_diff > epsilon_rot) or (ang_diff > epsilon_ang)

def get_num_steps(base_dir, build_dirs):
    num_steps_per_seed = {}
    for build_dir in build_dirs:
        data_dir = os.path.join(build_dir, 'data')
        seed_files = sorted([f for f in os.listdir(data_dir) if f.startswith('seed_') and f.endswith('.h5')])
        build_id = os.path.basename(build_dir)
        for seed_file in seed_files:
            seed_id = int(seed_file.split('_')[1].split('.')[0])
            file_path = os.path.join(data_dir, seed_file)
            with h5py.File(file_path, 'r') as f:
                timestep_keys = [key for key in f.keys() if key.startswith('step_')]
                num_steps_per_seed[(build_id, seed_id)] = len(timestep_keys)
    return num_steps_per_seed

def get_steps_per_seed(base_dir, build_dirs):
    steps_per_seed = {}
    for build_dir in build_dirs:
        data_dir = os.path.join(build_dir, 'data')
        seed_files = sorted([f for f in os.listdir(data_dir) if f.startswith('seed_') and f.endswith('.h5')])
        build_id = os.path.basename(build_dir)
        for seed_file in seed_files:
            seed_id = int(seed_file.split('_')[1].split('.')[0])
            file_path = os.path.join(data_dir, seed_file)
            with h5py.File(file_path, 'r') as f:
                timestep_keys = sorted([key for key in f.keys() if key.startswith('step_')])  # Сортируем для последовательности
                steps_per_seed[(build_id, seed_id)] = timestep_keys  # Список строк, напр. ['step_0003', 'step_0004', ...]
    return steps_per_seed

class SequenceList(list):
    pass

def custom_collate(batch):
    if not batch:
        return []

    # хз абсолютно зач
    #class SequenceList(list):
    #    pass
    
    seq_len = len(batch[0])
    batch_meta = [item[0][0].meta for item in batch]
    
    sequence_data = SequenceList()
    for t in range(seq_len):
        graphs = [item[t][0] for item in batch]
        for g in graphs:
            if hasattr(g, "edge_index") and isinstance(g.edge_index, torch.Tensor):
                if g.edge_index.dtype != torch.long:
                    g.edge_index = g.edge_index.long()
            num_nodes = g.x.shape[0]
            # чтобы проблем не было с dt
            #if g.dt.numel() == 1:
            #    g.dt = g.dt.view(-1).expand(num_nodes).unsqueeze(-1)
        batch_graph = Batch.from_data_list(graphs)
        sequence_data.append(batch_graph)
    sequence_data.meta = batch_meta
    
    return sequence_data

def find_resume_checkpoint(checkpoint_dir):
    """
    Ищет чекпоинт с максимальным global_step.
    Имя файла: physics_model_epoch_{E}_step_{S}.pth
    """
    if not os.path.exists(checkpoint_dir):
        return None

    files = glob.glob(os.path.join(checkpoint_dir, "physics_model_epoch_*_step_*.pth"))
    if not files:
        return None
        
    checkpoints = []
    pattern = re.compile(r'.*physics_model_epoch_(\d+)_step_(\d+)\.pth')
    
    for f in files:
        match = pattern.match(f)
        if match:
            step = int(match.group(2))
            checkpoints.append((step, f))
            
    if not checkpoints:
        return None

    latest_file = max(checkpoints, key=lambda x: x[0])[1]
    return latest_file

def filter_indices_by_stage(indices, stage_slice):
    filtered = []
    start = stage_slice.start if stage_slice.start is not None else 0
    stop = stage_slice.stop if stage_slice.stop is not None else float('inf')
    
    for item in indices:
        s = item[2]
        if start <= s < stop:
            filtered.append(item)
    return filtered

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def augment_data(pos, vel):
    noise_pos = torch.randn_like(pos) * 0.01  
    noise_vel = torch.randn_like(vel) * 0.01
    return pos, vel

def quat_abs_dot(q1, q2):
    d = torch.sum(q1 * q2, dim=-1)
    return torch.abs(d.clamp(-1.0, 1.0))

def quat_angle_rad(q1, q2):
    ad = quat_abs_dot(q1, q2)
    ad = ad.clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    return 2.0 * torch.acos(ad)

def quat_mse_angle(q_pred, q_true):
    angle = quat_angle_rad(q_pred, q_true)
    return torch.mean(angle * angle)

def quat_mult(q1, q2):
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return torch.stack([w, x, y, z], dim=-1)

def quat_conjugate(q):
    return torch.stack([q[...,0], -q[...,1], -q[...,2], -q[...,3]], dim=-1)

def integrate_quat(rot, ang, dt):
    omega = torch.cat([torch.zeros_like(ang[..., :1]), ang], dim=-1)  # (N,4)
    rot_delta = 0.5 * dt * quat_mult(rot, omega)
    rot_new = rot + rot_delta
    rot_new = rot_new / torch.norm(rot_new, dim=-1, keepdim=True).clamp(min=1e-6)
    return rot_new

def edge_relative_loss_from_states(pred_pos, pred_rot, true_pos, true_rot, edge_index, normalizer,
                                   active,
                                   use_batched=False, batch_vec=None,
                                   distance_weight=1.0, quat_weight=1.0,
                                   edge_weights_dist=None, edge_weights_quat=None):
    
    row, col = edge_index  # (E,), (E,)
    if row.numel() > 0 and col.numel() > 0:
        vec = pred_pos[row] - pred_pos[col]   # (E,3)
        pred_dists = torch.norm(vec, dim=-1)  # (E,)
        vec_t = true_pos[row] - true_pos[col]
        true_dists = torch.norm(vec_t, dim=-1)
    else: 
        pred_dists = torch.zeros((0,), dtype=torch.float32, device=pred_pos.device) 
        true_dists = torch.zeros((0,), dtype=torch.float32, device=pred_pos.device)

    node_valid_mask = active > -0.1
    active_edge_mask = node_valid_mask[row] & node_valid_mask[col]
    
    per_dist = (pred_dists - true_dists) ** 2
    if edge_weights_dist is None:
        if active_edge_mask.any():
            dist_loss = torch.mean(per_dist[active_edge_mask])
        else:
            dist_loss = torch.tensor(0.0, device=pred_pos.device)
    else:
        w = edge_weights_dist.view(-1) * active_edge_mask.float()
        if w.sum() > 0:
            w = w / (w.sum() + eps)
            dist_loss = torch.dot(per_dist, w)
        else:
            dist_loss = torch.tensor(0.0, device=pred_pos.device)

    q_i = pred_rot[row]
    q_j = pred_rot[col]
    q_pred_rel = quat_mult(quat_conjugate(q_i), q_j)

    q_i_t = true_rot[row]
    q_j_t = true_rot[col]
    q_true_rel = quat_mult(quat_conjugate(q_i_t), q_j_t)

    quat_loss_angle = quat_angle_rad(q_pred_rel, q_true_rel)
    per_quat = quat_loss_angle ** 2
    if edge_weights_quat is None:
        if active_edge_mask.any():
            quat_loss = torch.mean(per_quat[active_edge_mask])
        else:
            quat_loss = torch.tensor(0.0, device=pred_pos.device)
    else:
        w = edge_weights_quat.view(-1) * active_edge_mask.float()
        if w.sum() > 0:
            w = w / (w.sum() + eps)
            quat_loss = torch.dot(per_quat, w)
        else:
            quat_loss = torch.tensor(0.0, device=pred_pos.device)

    total = distance_weight * dist_loss + quat_weight * quat_loss
    dist_loss = distance_weight * dist_loss
    quat_loss = quat_weight * quat_loss
    return total, dist_loss, quat_loss # не нормализированные пока. нужно исправить

def combined_acc_loss_magnitude_weighted(pred_acc, true_acc, normalizer, active, lin_dim=3, ang_dim=3, node_weights_lin=None, node_weights_ang=None):
    """
    Взвешенный Loss (Magnitude-Weighted MSE).
    Чем больше реальное ускорение (true_acc), тем выше вес ошибки для этой частицы.
    """
    # Распаковка предсказанных и реальных значений
    lin_pred_n = pred_acc[:, :lin_dim]
    lin_true_n = true_acc[:, :lin_dim]
    ang_pred_n = pred_acc[:, lin_dim: lin_dim+ang_dim]
    ang_true_n = true_acc[:, lin_dim: lin_dim+ang_dim]

    # Маска активных частиц (> -0.1 включает и Active(1), и Passive(0))
    valid_mask = (active > -0.1).float().view(-1, 1)
    
    # ---------------------------------------------------------
    # 1. Линейное ускорение (Linear Acceleration)
    # ---------------------------------------------------------
    
    # Считаем магнитуду реального ускорения (насколько сильный пинок был в реальности)
    # .detach() обязателен! Мы не хотим учить модель уменьшать само ускорение, 
    # мы используем его только как коэффициент важности.
    lin_mag = torch.norm(lin_true_n, dim=-1, keepdim=True).detach()
    
    # Формируем вес. 
    # 1.0 - базовый вес для спокойных частиц.
    # 5.0 * log(...) - добавочный вес для ударов. 
    # log1p используется для плавного роста, чтобы не перевзвесить выбросы.
    lin_impact_weight = 1.0 + 5.0 * torch.log1p(lin_mag)
    
    # Комбинируем маску активности и вес удара
    final_lin_weight = valid_mask * lin_impact_weight
    
    # Если переданы внешние веса (из конфига), домножаем на них
    if node_weights_lin is not None:
        final_lin_weight = final_lin_weight * node_weights_lin.view(-1, 1)

    # Считаем взвешенный MSE
    lin_sq_diff = (lin_pred_n - lin_true_n) ** 2
    # Суммируем взвешенные квадраты ошибок и делим на сумму весов (взвешенное среднее)
    lin_loss_n = torch.sum(lin_sq_diff * final_lin_weight) / (torch.sum(final_lin_weight) + 1e-8)

    # ---------------------------------------------------------
    # 2. Угловое ускорение (Angular Acceleration)
    # ---------------------------------------------------------
    
    ang_mag = torch.norm(ang_true_n, dim=-1, keepdim=True).detach()
    ang_impact_weight = 1.0 + 5.0 * torch.log1p(ang_mag)
    
    final_ang_weight = valid_mask * ang_impact_weight
    
    if node_weights_ang is not None:
        final_ang_weight = final_ang_weight * node_weights_ang.view(-1, 1)

    ang_sq_diff = (ang_pred_n - ang_true_n) ** 2
    ang_loss_n = torch.sum(ang_sq_diff * final_ang_weight) / (torch.sum(final_ang_weight) + 1e-8)

    # ---------------------------------------------------------
    # Итог
    # ---------------------------------------------------------
    total_loss = lin_loss_n + ang_loss_n
    
    return total_loss, lin_loss_n, ang_loss_n

import torch
import torch.nn.functional as F

def decoupled_physics_loss(pred_acc, true_acc, normalizer, active, 
                           lin_dim=3, ang_dim=3, 
                           node_weights_lin=None, node_weights_ang=None):
    """
    Decoupled Loss: Разделяет ошибку магнитуды (силы) и ошибку направления (косинус).
    Заменяет combined_acc_loss_magnitude_weighted.
    
    Аргументы те же, что и раньше, для совместимости.
    """
    eps = 1e-8
    
    # 1. Разделяем линейную и угловую части
    lin_pred = pred_acc[:, :lin_dim]
    lin_true = true_acc[:, :lin_dim]
    
    ang_pred = pred_acc[:, lin_dim : lin_dim + ang_dim]
    ang_true = true_acc[:, lin_dim : lin_dim + ang_dim]

    # 2. Формируем маску обучения
    # active имеет размерность (N, 1) или (N,). Приводим к (N,)
    active_flat = active.view(-1)
    
    # Считаем магнитуды истинных векторов для определения движения
    lin_true_mag = torch.norm(lin_true, dim=1)
    ang_true_mag = torch.norm(ang_true, dim=1)
    
    # Маска 1: Те, кто официально Active (> 0.5)
    is_active = (active_flat > 0.5)
    
    # Маска 2: Те, кто Passive, но РЕАЛЬНО движется (получил удар)
    # Порог движения (можно настроить, например 0.01 или 0.05 в зависимости от нормализации)
    is_moving_lin = lin_true_mag > 0.05 
    is_moving_ang = ang_true_mag > 0.05
    
    # Итоговые маски для Lin и Ang (обучаем Active ИЛИ тех, кто проснулся)
    mask_lin = is_active | is_moving_lin
    mask_ang = is_active | is_moving_ang

    # --- Вспомогательная функция расчета компоненты ---
    def compute_component_loss(pred, true, true_mag, mask, node_weights, name="component"):
        if not mask.any():
            return torch.tensor(0.0, device=pred.device)
            
        # Фильтруем по маске
        p_masked = pred[mask]
        t_masked = true[mask]
        t_mag_masked = true_mag[mask]
        
        # A. Magnitude Loss (Log Space L1)
        # Учим логарифм длины вектора. Это спасает от доминирования огромных скоростей.
        p_mag_masked = torch.norm(p_masked, dim=1)
        
        # L1 Loss между log(1 + mag). 
        # Log1p сглаживает разницу между ошибкой на малых и больших значениях.
        mag_loss = F.l1_loss(torch.log1p(p_mag_masked), torch.log1p(t_mag_masked), reduction='none')
        
        # B. Direction Loss (Cosine Similarity)
        # Считаем ТОЛЬКО там, где есть реальное движение. 
        # Пытаться угадать направление вектора длиной 0.0001 бессмысленно и вредно.
        significant_motion_mask = t_mag_masked > 1e-4
        
        dir_loss = torch.zeros_like(mag_loss)
        if significant_motion_mask.any():
            # Косинусное расстояние: 1 - cos(angle)
            # F.cosine_similarity возвращает значения от -1 до 1.
            # 1.0 - cos -> диапазон [0, 2] (0 - совпадение, 2 - противонаправлены)
            cos_sim = F.cosine_similarity(p_masked[significant_motion_mask], 
                                          t_masked[significant_motion_mask], 
                                          dim=1, eps=eps)
            dir_loss[significant_motion_mask] = 1.0 - cos_sim

        # Комбинируем: 1.0 * Mag + 1.0 * Dir 
        # Можно настроить веса, например mag=1.0, dir=0.5
        per_node_loss = mag_loss + dir_loss
        
        # Применяем внешние веса (node_weights), если есть (например, impact weights)
        if node_weights is not None:
            weights_masked = node_weights.view(-1)[mask]
            # Нормализуем веса, чтобы сумма лосса не зависела от кол-ва элементов
            weighted_loss = (per_node_loss * weights_masked).sum() / (weights_masked.sum() + eps)
            return weighted_loss
        else:
            return per_node_loss.mean()

    # 3. Вычисляем потери
    lin_loss_n = compute_component_loss(lin_pred, lin_true, lin_true_mag, mask_lin, node_weights_lin, "linear")
    ang_loss_n = compute_component_loss(ang_pred, ang_true, ang_true_mag, mask_ang, node_weights_ang, "angular")
    
    # 4. Суммируем
    total_loss = lin_loss_n + ang_loss_n
    
    return total_loss, lin_loss_n, ang_loss_n

def combined_acc_loss(pred_acc, true_acc, normalizer, active, lin_dim=3, ang_dim=3, node_weights_lin=None, node_weights_ang=None):
    lin_pred_n = pred_acc[:, :lin_dim]
    lin_true_n = true_acc[:, :lin_dim]
    ang_pred_n = pred_acc[:, lin_dim: lin_dim+ang_dim]
    ang_true_n = true_acc[:, lin_dim: lin_dim+ang_dim]

    valid_mask = active > -0.1 # НУЖНО ВЕРНУТЬ БУДЕТ
    
    if node_weights_lin is None:
        if valid_mask.any():
            lin_loss_n = torch.mean((lin_pred_n[valid_mask] - lin_true_n[valid_mask])**2)
        else:
            lin_loss_n = torch.tensor(0.0, device=pred_acc.device)
    else:
        w = node_weights_lin.view(-1) * valid_mask.float()
        if w.sum() > 0:
            w = w / (w.sum() + eps)
            per_node_lin = torch.mean((lin_pred_n - lin_true_n)**2, dim=-1)
            lin_loss_n = torch.dot(per_node_lin, w) 
        else:
            lin_loss_n = torch.tensor(0.0, device=pred_acc.device)

    if node_weights_ang is None:
        if valid_mask.any():
            ang_loss_n = torch.mean((ang_pred_n[valid_mask] - ang_true_n[valid_mask])**2)
        else:
            ang_loss_n = torch.tensor(0.0, device=pred_acc.device)
    else:
        w = node_weights_ang.view(-1) * valid_mask.float()
        if w.sum() > 0:
            w = w / (w.sum() + eps)
            per_node_ang = torch.mean((ang_pred_n - ang_true_n)**2, dim=-1)
            ang_loss_n = torch.dot(per_node_ang, w)
        else:
            ang_loss_n = torch.tensor(0.0, device=pred_acc.device)
            
    total_norm_loss = lin_loss_n + ang_loss_n
    return total_norm_loss, lin_loss_n, ang_loss_n

def compute_physics_loss(
                        model, batch_or_state, normalizer=None, single_weight=1.0,
                        rel_edge_weight=1.0,
                        node_lin_weight=1.0, node_ang_weight=1.0,
                        edge_dist_weight=100.0, edge_rot_weight=100.0,
                        is_batch=True, mode='single'):
    
    device = next(model.parameters()).device
    total_loss = torch.tensor(0.0, device=device, requires_grad=True)
    lin_accum, ang_accum, count = 0.0, 0.0, 0
    e_dist_accum, e_quat_accum = 0.0, 0.0

    if is_batch:
        sequence = batch_or_state
        seq_len = len(sequence)
    else:
        sequence = [batch_or_state]
        seq_len = 1

    if mode == 'single':
        for k in range(seq_len - 1):
            state = sequence[k].clone().to(device)
            if state.y is None:
                continue
            
            #ei = getattr(state, 'edge_index', None)
            #print("DEBUG: state.edge_index type/ dtype/shape/device:",
            #      type(ei), getattr(ei, 'dtype', None), getattr(ei, 'shape', None), getattr(ei, 'device', None))

            a_pred = model(state)
            a_true_k = state.y.to(device)

            active = state.x[:, 14]

            valid_nodes = (active > -0.1).float()

            node_weights_lin = valid_nodes * node_lin_weight
            node_weights_ang = valid_nodes * node_ang_weight

            single_l, lin_l_norm, ang_l_norm = combined_acc_loss(
                a_pred, a_true_k, normalizer, active,
                node_weights_lin=None,
                node_weights_ang=None
            )

            weighted_step_loss = (node_lin_weight * lin_l_norm) + (node_ang_weight * ang_l_norm)

            total_loss = total_loss + single_weight * weighted_step_loss

            #total_loss = total_loss + single_weight * single_l
            lin_accum += lin_l_norm.item() * single_weight * node_lin_weight
            ang_accum += ang_l_norm.item() * single_weight * node_ang_weight

            count += 1

            if rel_edge_weight > 0.0:
                #dt_local = state.dt
                #if isinstance(dt_local, torch.Tensor):
                #    dt_val = float(dt_local.mean().item())
                #else:
                #    dt_val = float(dt_local)

                if state.dt.ndim == 1:
                    dt_per_node = state.dt.unsqueeze(-1)
                else:
                    dt_per_node = state.dt


                pos_n = state.x[:, 0:3]
                vel_n = state.x[:, 3:6]
                rot_n = state.x[:, 6:10]
                ang_n = state.x[:, 10:13]
                pos_raw = normalizer.denormalize('pos', pos_n)
                vel_raw = normalizer.denormalize('vel', vel_n)
                rot_raw = normalizer.denormalize('rot', rot_n)
                ang_raw = normalizer.denormalize('ang_vel', ang_n)

                lin_acc_n = a_pred[:, :3]
                ang_acc_n = a_pred[:, 3:]
                lin_acc_raw = normalizer.denormalize('acc', lin_acc_n)
                ang_acc_raw = normalizer.denormalize('ang_acc', ang_acc_n)

                next_vel_raw = vel_raw + lin_acc_raw * dt_per_node
                next_pos_raw = pos_raw + 0.5 * (vel_raw + next_vel_raw) * dt_per_node

                next_ang_raw = ang_raw + ang_acc_raw * dt_per_node
                avg_ang_raw = 0.5 * (ang_raw + next_ang_raw)
                next_rot_raw = integrate_quat(rot_raw, avg_ang_raw, dt_per_node)

                true_next = sequence[k + 1].to(device)
                pos_true_next_raw = normalizer.denormalize('pos', true_next.x[:, 0:3])
                rot_true_next_raw = normalizer.denormalize('rot', true_next.x[:, 6:10])
                active_next = true_next.x[:, 14]

                active_curr = state.x[:, 14]  
                active_for_edges = (active_curr > -0.1) & (active_next > -0.1)

                active_for_edges_float = torch.where(active_for_edges, torch.tensor(1.0, device=device), torch.tensor(-1.0, device=device))

                e_total, e_dist, e_quat = edge_relative_loss_from_states(
                    next_pos_raw, next_rot_raw,
                    pos_true_next_raw, rot_true_next_raw,
                    state.edge_index, normalizer,
                    active=active_for_edges_float,   
                    use_batched=hasattr(state, 'batch') and state.batch is not None,
                    batch_vec=getattr(state, 'batch', None),
                    distance_weight=edge_dist_weight,
                    quat_weight=edge_rot_weight,
                    edge_weights_dist=None,
                    edge_weights_quat=None
                )

                total_loss = total_loss + rel_edge_weight * e_total
                e_dist_accum += e_dist * rel_edge_weight
                e_quat_accum += e_quat * rel_edge_weight
                
    elif mode == "rollout": # неа, другой надо придумать, метрика нерепрезентативная
        current_state = sequence[0].clone().to(device)
        batch_vec = getattr(current_state, 'batch', None)
        
        cum_loss = 0.0
        cum_pos_err = 0.0      
        cum_frozen_err = 0.0   
        cum_ratio = 0.0        
        cum_cos_sim = 0.0      
        cum_active_f1 = 0.0    
        
        valid_phys_steps = 0
        count = 0
        
        print(f"\n{'Step':<4} | {'Act=1 (GT/Pr)':<13} | {'Edges (GT/Pr)':<13} | {'PosErr':<8} | {'FrozErr':<8} | {'Ratio':<6} | {'CosSim':<6}")

        for k in range(seq_len - 1):
            target_state = sequence[k+1].to(device)
            
            next_state_pred, _ = model.step(current_state, current_state.dt, normalizer)
            if batch_vec is not None and not hasattr(next_state_pred, 'batch'):
                next_state_pred.batch = batch_vec
            
            pos_pred = normalizer.denormalize('pos', next_state_pred.x[:, 0:3])
            pos_true = normalizer.denormalize('pos', target_state.x[:, 0:3])
            pos_prev = normalizer.denormalize('pos', current_state.x[:, 0:3])
            
            vel_pred = normalizer.denormalize('vel', next_state_pred.x[:, 3:6])
            vel_true = normalizer.denormalize('vel', target_state.x[:, 3:6])

            gt_tags = target_state.x[:, 14]
            mask_gt_active_1 = gt_tags > 0.9  
            mask_gt_visible = gt_tags > -0.1  
            
            pred_tags = next_state_pred.x[:, 14]
            mask_pred_active_1 = pred_tags > 0.9
            
            cnt_act_gt = mask_gt_active_1.sum().item()
            cnt_act_pred = mask_pred_active_1.sum().item()
            
            step_pos_err = 0.0
            step_frozen_err = 0.0
            step_ratio = 1.0
            step_cos_sim = 0.0
            
            if cnt_act_gt > 0:
                diff_pred = pos_pred[mask_gt_active_1] - pos_true[mask_gt_active_1]
                step_pos_err = torch.norm(diff_pred, dim=1).mean().item()
                
                diff_frozen = pos_prev[mask_gt_active_1] - pos_true[mask_gt_active_1]
                step_frozen_err = torch.norm(diff_frozen, dim=1).mean().item()
                
                if step_frozen_err > 1e-6:
                    step_ratio = step_pos_err / step_frozen_err
                
                v_true = vel_true[mask_gt_active_1]
                v_pred = vel_pred[mask_gt_active_1]
                
                step_cos_sim = torch.nn.functional.cosine_similarity(v_true, v_pred, dim=1).mean().item()

                cum_pos_err += step_pos_err
                cum_frozen_err += step_frozen_err
                cum_ratio += step_ratio
                cum_cos_sim += step_cos_sim
                valid_phys_steps += 1
            
            num_edges_pred = next_state_pred.edge_index.shape[1] if next_state_pred.edge_index is not None else 0
            num_edges_gt = target_state.edge_index.shape[1] if target_state.edge_index is not None else 0
            
            if cnt_act_gt > 0 or (k % 10 == 0):
                ratio_str = f"{step_ratio:.2f}"
                if step_ratio > 1.05: ratio_str += "!" 
                elif step_ratio < 0.95: ratio_str += "*"
                
                print(f"{k+1:<4} | {cnt_act_gt:<5}/{cnt_act_pred:<5} | {num_edges_gt:<5}/{num_edges_pred:<5} | "
                      f"{step_pos_err:.4f}   | {step_frozen_err:.4f}   | {ratio_str:<6} | {step_cos_sim:.3f}")

            if mask_gt_visible.any():
                l_pos = torch.mean((pos_pred[mask_gt_visible] - pos_true[mask_gt_visible])**2)
            else:
                l_pos = torch.tensor(0.0, device=device)
            cum_loss += l_pos

            current_state = next_state_pred
            count += 1

    if count == 0 or mode == "rollout":
        return torch.tensor(0.0, device=device), 0.0, 0.0, 0.0, 0.0

    avg_loss = total_loss / count
    avg_lin = lin_accum / count
    avg_ang = ang_accum / count
    avg_e_dist = e_dist_accum / count
    #avg_e_rot = 0.0
    avg_e_rot = e_quat_accum / count

    return avg_loss, avg_lin, avg_ang, avg_e_dist, avg_e_rot

def run_validation(model, val_ld, desc_text, normalizer=None, mode='single'):
    model.eval()
    total_val_loss, total_val_lin_acc_loss, total_val_ang_acc_loss, val_batches = 0.0, 0.0, 0.0, 0
    total_val_e_dist_loss, total_val_e_rot_loss = 0.0, 0.0
    with torch.no_grad():
        #for batch in tqdm(val_ld, desc=f'Валидация', leave=False):
        for batch in SmartProgress(val_ld, desc=desc_text, log_interval=30):
            with autocast(device_type='cuda', enabled=(device == 'cuda')):
                total_l, avg_lin, avg_ang, avg_e_dist, avg_e_rot = compute_physics_loss(model, batch, normalizer, mode=mode)
                total_val_loss += total_l.item() 
                total_val_lin_acc_loss += avg_lin
                total_val_ang_acc_loss += avg_ang
                total_val_e_dist_loss += avg_e_dist
                total_val_e_rot_loss += avg_e_rot
                val_batches += 1
    avg_val_loss = total_val_loss / max(1, val_batches)
    avg_val_lin_acc_loss = total_val_lin_acc_loss / max(1, val_batches)
    avg_val_ang_acc_loss = total_val_ang_acc_loss / max(1, val_batches)
    avg_val_e_dist_loss = total_val_e_dist_loss / max(1, val_batches)
    avg_val_e_rot_loss = total_val_e_rot_loss / max(1, val_batches)
                    
    if val_batches == 0: return 0,0,0,0,0

    return (avg_val_loss, avg_val_lin_acc_loss, avg_val_ang_acc_loss, avg_val_e_dist_loss, avg_val_e_rot_loss)
