import os
import json
import numpy as np
import torch
import h5py
from tqdm import tqdm

from config import device, data_dirs, transform_types, use_normalize, logger, dataset_dir
from utils import get_step_data, load_static_data

def compute_fixed_stats(data_dirs, num_samples, transform_types=None):
    transform_types = transform_types or {}

    calc_device = torch.device('cpu')
    
    def apply_transform(tensor, name):
        ttype = transform_types.get(name, 'none')
        if ttype == 'none':
            return tensor
        if ttype == 'log1p':
            #return torch.log1p(torch.clamp(tensor, min=0.0))
            return torch.sign(tensor) * torch.log1p(torch.abs(tensor))
        raise ValueError(f"Unknown transform type '{ttype}' for {name}")

    sum_pos = torch.zeros(3, device=calc_device); sumsq_pos = torch.zeros(3, device=calc_device)
    min_pos = torch.full((3,), float('inf'), device=calc_device); max_pos = torch.full((3,), float('-inf'), device=calc_device)
    total_pos = 0

    sum_vel = torch.zeros(3, device=calc_device); sumsq_vel = torch.zeros(3, device=calc_device)
    min_vel = torch.full((3,), float('inf'), device=calc_device); max_vel = torch.full((3,), float('-inf'), device=calc_device)
    total_vel = 0

    sum_rot = torch.zeros(4, device=calc_device); sumsq_rot = torch.zeros(4, device=calc_device)
    min_rot = torch.full((4,), float('inf'), device=calc_device); max_rot = torch.full((4,), float('-inf'), device=calc_device)
    total_rot = 0

    sum_ang = torch.zeros(3, device=calc_device); sumsq_ang = torch.zeros(3, device=calc_device)
    min_ang = torch.full((3,), float('inf'), device=calc_device); max_ang = torch.full((3,), float('-inf'), device=calc_device)
    total_ang = 0

    sum_mass = torch.zeros(1, device=calc_device); sumsq_mass = torch.zeros(1, device=calc_device)
    min_mass = torch.full((1,), float('inf'), device=calc_device); max_mass = torch.full((1,), float('-inf'), device=calc_device)
    total_mass = 0

    edge_dyn_sum = None; edge_dyn_sumsq = None
    edge_dyn_min = None; edge_dyn_max = None
    total_edges = 0
    
    sum_edge_relquat = torch.zeros(4, device=calc_device); sumsq_edge_relquat = torch.zeros(4, device=calc_device)
    min_edge_relquat = torch.full((4,), float('inf'), device=calc_device); max_edge_relquat = torch.full((4,), float('-inf'), device=calc_device)
    total_edge_relquat = 0

    # acc
    sum_acc = torch.zeros(3, device=calc_device); sumsq_acc = torch.zeros(3, device=calc_device)
    min_acc = torch.full((3,), float('inf'), device=calc_device); max_acc = torch.full((3,), float('-inf'), device=calc_device)
    total_acc = 0
    
    # ang_acc
    sum_ang_acc = torch.zeros(3, device=calc_device); sumsq_ang_acc = torch.zeros(3, device=calc_device)
    min_ang_acc = torch.full((3,), float('inf'), device=calc_device); max_ang_acc = torch.full((3,), float('-inf'), device=calc_device)
    total_ang_acc = 0
    
    step_count = 0
    acc_count = 0

    #thr_all = torch.tensor([], device=calc_device)
    thr_list = [] 
    build_dt = {}

    for data_dir in data_dirs:
        build_dir = os.path.dirname(data_dir)
        build_id = os.path.basename(build_dir)
        meta_dir = os.path.join(build_dir, 'metadata')
        if os.path.exists(meta_dir):
            meta_files = [f for f in os.listdir(meta_dir) if f.startswith('metadata_seed_')]
            for mf in meta_files:
                try:
                    s_id_str = mf.split('metadata_seed_')[1].split('.json')[0]
                    s_id = int(s_id_str)
                    meta_path = os.path.join(meta_dir, mf)
                    with open(meta_path, 'r') as f:
                        meta = json.load(f)
                    fps = meta.get('fps', 60)
                    dt_build = 1.0 / float(fps)
                    build_dt[(build_id, s_id)] = dt_build
                except Exception:
                    continue

    # первая проходка
    for data_dir in data_dirs:
        build_dir = os.path.dirname(data_dir)
        build_id = os.path.basename(build_dir)
        seed_files = sorted([f for f in os.listdir(data_dir) if f.startswith('seed_') and f.endswith('.h5')])
        
        for seed_file in tqdm(seed_files, desc="First pass (State & Edges)"):
            try:
                seed_id = int(seed_file.split('_')[1].split('.')[0])
            except:
                continue
            
            try:
                static_data = load_static_data(build_id, seed_id, base_dir=dataset_dir)
            except Exception as e:
                print(f"Failed to load static data for {build_id}/{seed_id}: {e}")
                continue
            
            file_path = os.path.join(data_dir, seed_file)
            with h5py.File(file_path, 'r') as f:
                steps = sorted([k for k in f.keys() if k.startswith('step_')])
            
            for step_key in steps:
                try:
                    step_data = get_step_data(build_id, seed_id, step_key, base_dir=dataset_dir, static_data=static_data)
                except Exception as e:
                    print(f"Skipping {build_id}/{seed_id}/{step_key}: {e}")
                    continue
                
                if 'x' not in step_data or step_data['x'].size == 0:
                    continue
                
                x_t = torch.tensor(step_data['x'], dtype=torch.float32, device=calc_device)
                
                pos_t = x_t[:, :3]
                vel_t = x_t[:, 3:6]
                rot_t = x_t[:, 6:10]
                ang_t = x_t[:, 10:13]
                mass_t = x_t[:, 13:14]
                
                # pos
                pos_for_stats = apply_transform(pos_t, 'pos')
                sum_pos += pos_for_stats.sum(dim=0)
                sumsq_pos += (pos_for_stats ** 2).sum(dim=0)
                min_pos = torch.min(min_pos, pos_for_stats.min(dim=0).values)
                max_pos = torch.max(max_pos, pos_for_stats.max(dim=0).values)
                total_pos += pos_t.shape[0]
                
                # vel
                vel_for_stats = apply_transform(vel_t, 'vel')
                sum_vel += vel_for_stats.sum(dim=0)
                sumsq_vel += (vel_for_stats ** 2).sum(dim=0)
                min_vel = torch.min(min_vel, vel_for_stats.min(dim=0).values)
                max_vel = torch.max(max_vel, vel_for_stats.max(dim=0).values)
                total_vel += vel_t.shape[0]
                
                # rot
                rot_for_stats = apply_transform(rot_t, 'rot')
                sum_rot += rot_for_stats.sum(dim=0)
                sumsq_rot += (rot_for_stats ** 2).sum(dim=0)
                min_rot = torch.min(min_rot, rot_for_stats.min(dim=0).values)
                max_rot = torch.max(max_rot, rot_for_stats.max(dim=0).values)
                total_rot += rot_t.shape[0]
                
                # ang_vel
                ang_for_stats = apply_transform(ang_t, 'ang_vel')
                sum_ang += ang_for_stats.sum(dim=0)
                sumsq_ang += (ang_for_stats ** 2).sum(dim=0)
                min_ang = torch.min(min_ang, ang_for_stats.min(dim=0).values)
                max_ang = torch.max(max_ang, ang_for_stats.max(dim=0).values)
                total_ang += ang_t.shape[0]
                
                # mass
                mass_for_stats = apply_transform(mass_t, 'mass')
                sum_mass += mass_for_stats.sum()
                sumsq_mass += (mass_for_stats ** 2).sum()
                min_mass = torch.min(min_mass, mass_for_stats.min())
                max_mass = torch.max(max_mass, mass_for_stats.max())
                total_mass += mass_t.shape[0]
                
                # edge_dynamic 
                if 'edge_dists' in step_data and step_data['edge_dists'].size > 0:
                    e_np = step_data['edge_dists']
                    if e_np.ndim == 1:
                        e_np = e_np[:, np.newaxis]
                    e_t = torch.tensor(e_np, dtype=torch.float32, device=calc_device)
                    E, D = e_t.shape
                    
                    if edge_dyn_sum is None:
                        edge_dyn_sum = torch.zeros(D, device=calc_device)
                        edge_dyn_sumsq = torch.zeros(D, device=calc_device)
                        edge_dyn_min = torch.full((D,), float('inf'), device=calc_device)
                        edge_dyn_max = torch.full((D,), float('-inf'), device=calc_device)
                    
                    e_for_stats = apply_transform(e_t, 'edge_dynamic')
                    edge_dyn_sum += e_for_stats.sum(dim=0)
                    edge_dyn_sumsq += (e_for_stats ** 2).sum(dim=0)
                    edge_dyn_min = torch.min(edge_dyn_min, e_for_stats.min(dim=0).values)
                    edge_dyn_max = torch.max(edge_dyn_max, e_for_stats.max(dim=0).values)
                    total_edges += E
                
                # edge_rel_quat
                if 'edge_rel_quat' in step_data and step_data['edge_rel_quat'] is not None and step_data['edge_rel_quat'].size > 0:
                    relquat_np = step_data['edge_rel_quat']
                    relquat_t = torch.tensor(relquat_np, dtype=torch.float32, device=calc_device)
                    relquat_for_stats = apply_transform(relquat_t, 'edge_rel_quat')
                    sum_edge_relquat += relquat_for_stats.sum(dim=0)
                    sumsq_edge_relquat += (relquat_for_stats ** 2).sum(dim=0)
                    min_edge_relquat = torch.min(min_edge_relquat, relquat_for_stats.min(dim=0).values)
                    max_edge_relquat = torch.max(max_edge_relquat, relquat_for_stats.max(dim=0).values)
                    total_edge_relquat += relquat_t.shape[0]
                
                # thr
                if 'edge_threshold' in step_data and step_data['edge_threshold'].size > 0:
                    thr_np = step_data['edge_threshold']
                    thr_t = torch.tensor(thr_np, dtype=torch.float32, device=calc_device)
                    use_breaking_np = step_data['edge_use_breaking']
                    use_breaking_t = torch.tensor(use_breaking_np, dtype=torch.bool, device=calc_device)
                    
                    mask = use_breaking_t & (thr_t > 0)
                    thr_sel = thr_t[mask]
                    if thr_sel.numel() > 0:
                        thr_list.append(thr_sel)
                
                step_count += 1
                if step_count >= num_samples:
                    break
            if step_count >= num_samples:
                break

    if len(thr_list) > 0:
        thr_all = torch.cat(thr_list)
        t_type = transform_types.get('edge_threshold', 'none')
        if t_type == 'log1p':
            thr_all = torch.log1p(torch.clamp(thr_all, min=0.0))
        mean = thr_all.mean()
        std = thr_all.std().clamp_min(1e-6)
        minv = thr_all.min()
        maxv = thr_all.max()
    else:
        mean = torch.tensor(0.0, device=calc_device)
        std = torch.tensor(1.0, device=calc_device)
        minv = torch.tensor(0.0, device=calc_device)
        maxv = torch.tensor(0.0, device=calc_device)
    
    edge_thr_stats = {
        'mean': mean.unsqueeze(0), 
        'std': std.unsqueeze(0), 
        'min': minv.unsqueeze(0), 
        'max': maxv.unsqueeze(0)
    }

    # второй проход. ускорения
    for data_dir in data_dirs:
        build_dir = os.path.dirname(data_dir)
        build_id = os.path.basename(build_dir)
        seed_files = sorted([f for f in os.listdir(data_dir) if f.startswith('seed_') and f.endswith('.h5')])
        
        for seed_file in tqdm(seed_files, desc="Second pass (Acceleration)"):
            try:
                seed_id = int(seed_file.split('_')[1].split('.')[0])
            except:
                continue
            
            try:
                static_data = load_static_data(build_id, seed_id, base_dir=dataset_dir)
            except Exception:
                continue
            
            dt = build_dt.get((build_id, seed_id), 1.0 / 60.0)
            dt_t = torch.tensor(dt, device=calc_device)
            file_path = os.path.join(data_dir, seed_file)
            
            with h5py.File(file_path, 'r') as f:
                steps = sorted([k for k in f.keys() if k.startswith('step_')])
            
            for t in range(len(steps) - 1):
                try:
                    step_data = get_step_data(build_id, seed_id, steps[t], base_dir=dataset_dir, static_data=static_data)
                    next_step_data = get_step_data(build_id, seed_id, steps[t+1], base_dir=dataset_dir, static_data=static_data)
                except Exception as e:
                    print(f"Skipping accel calc for {build_id}/{seed_id}/{steps[t]}: {e}")
                    continue
                
                if 'x' not in step_data or step_data['x'].size == 0 or 'x' not in next_step_data or next_step_data['x'].size == 0:
                    continue
                
                vel_c = torch.tensor(step_data['x'][:, 3:6], device=calc_device)
                vel_n = torch.tensor(next_step_data['x'][:, 3:6], device=calc_device)
                
                ang_c = torch.tensor(step_data['x'][:, 10:13], device=calc_device)
                ang_n = torch.tensor(next_step_data['x'][:, 10:13], device=calc_device)
                
                acc_t = (vel_n - vel_c) / dt_t
                ang_acc_t = (ang_n - ang_c) / dt_t
                
                acc_for_stats = apply_transform(acc_t, 'acc')
                sum_acc += acc_for_stats.sum(dim=0)
                sumsq_acc += (acc_for_stats ** 2).sum(dim=0)
                min_acc = torch.min(min_acc, acc_for_stats.min(dim=0).values)
                max_acc = torch.max(max_acc, acc_for_stats.max(dim=0).values)
                total_acc += acc_t.shape[0]
                
                ang_acc_for_stats = apply_transform(ang_acc_t, 'ang_acc')
                sum_ang_acc += ang_acc_for_stats.sum(dim=0)
                sumsq_ang_acc += (ang_acc_for_stats ** 2).sum(dim=0)
                min_ang_acc = torch.min(min_ang_acc, ang_acc_for_stats.min(dim=0).values)
                max_ang_acc = torch.max(max_ang_acc, ang_acc_for_stats.max(dim=0).values)
                total_ang_acc += ang_acc_t.shape[0]
                
                acc_count += 1
                if acc_count >= num_samples:
                    break
            if acc_count >= num_samples:
                break

    def finalize(sum_, sumsq_, total, min_, max_):
        if total == 0:
            dim = len(sum_)
            return {'mean': torch.zeros(dim, device=device), 
                    'std': torch.ones(dim, device=device), 
                    'min': torch.zeros(dim, device=device), 
                    'max': torch.zeros(dim, device=device)}
        
        # Считаем на CPU
        mean = sum_ / total
        var = (sumsq_ / total) - mean**2
        std = torch.sqrt(torch.clamp(var, min=1e-12))
        
        # Переносим на целевой девайс (например, cuda)
        return {
            'mean': mean.to(device), 
            'std': std.to(device), 
            'min': min_.to(device), 
            'max': max_.to(device)
        }

    for k in edge_thr_stats:
        edge_thr_stats[k] = edge_thr_stats[k].to(device)

    pos_stats = finalize(sum_pos, sumsq_pos, total_pos, min_pos, max_pos)
    vel_stats = finalize(sum_vel, sumsq_vel, total_vel, min_vel, max_vel)
    rot_stats = finalize(sum_rot, sumsq_rot, total_rot, min_rot, max_rot)
    ang_stats = finalize(sum_ang, sumsq_ang, total_ang, min_ang, max_ang)
    mass_stats = finalize(sum_mass, sumsq_mass, total_mass, min_mass, max_mass)
    acc_stats = finalize(sum_acc, sumsq_acc, total_acc, min_acc, max_acc)
    ang_acc_stats = finalize(sum_ang_acc, sumsq_ang_acc, total_ang_acc, min_ang_acc, max_ang_acc)
    
    if total_edges > 0 and edge_dyn_sum is not None:
        edge_dyn_stats = finalize(edge_dyn_sum, edge_dyn_sumsq, total_edges, edge_dyn_min, edge_dyn_max)
    else:
        edge_dyn_stats = {'mean': torch.zeros(1, device=device), 'std': torch.ones(1, device=device), 'min': torch.zeros(1, device=device), 'max': torch.zeros(1, device=device)}
    
    stats = {
        'pos': pos_stats,
        'vel': vel_stats,
        'rot': rot_stats,
        'ang_vel': ang_stats,
        'acc': acc_stats,
        'ang_acc': ang_acc_stats,
        'edge_dynamic': edge_dyn_stats,
        'edge_threshold': edge_thr_stats,
        'mass': mass_stats,
    }
    
    if total_edge_relquat > 0:
        stats['edge_rel_quat'] = finalize(sum_edge_relquat, sumsq_edge_relquat, total_edge_relquat, min_edge_relquat, max_edge_relquat)
    
    return stats

def initialize_fixed_normalizer(data_dirs, device, transform_types=None, use_normalize=None, num_samples=2000000000):
    stats = compute_fixed_stats(data_dirs, num_samples, transform_types)
    return FixedNormalizer(stats, device=device, transform_types=transform_types, use_normalize=use_normalize)

class FixedNormalizer:
    def __init__(self, stats, device='cuda', transform_types=None, use_normalize=None):
        self.stats = stats
        self.device = device
        self.transform_types = transform_types or {}
        self.use_normalize = use_normalize or {}

        for k, v in list(self.use_normalize.items()):
            if isinstance(v, int):
                self.use_normalize[k] = bool(v)

        self.transform_funcs = {}
        self.inverse_transform_funcs = {}
        for name in self.stats:
            t_type = self.transform_types.get(name, 'none')
            if t_type == 'none':
                self.transform_funcs[name] = None
                self.inverse_transform_funcs[name] = None
            elif t_type == 'log1p':
                self.transform_funcs[name] = lambda x: torch.sign(x) * torch.log1p(torch.abs(x))
                self.inverse_transform_funcs[name] = lambda x: torch.sign(x) * torch.expm1(torch.abs(x))
            else:
                raise ValueError(f"Unknown transform type '{t_type}' for {name}")

        for name in self.stats:
            if name not in self.use_normalize:
                self.use_normalize[name] = True
    
    @classmethod
    def from_dataset(cls, data_dirs, device, num_samples=2000000000, transform_types=None, use_normalize=None):
        stats = compute_fixed_stats(data_dirs, num_samples, transform_types)
        return cls(stats, device=device, transform_types=transform_types, use_normalize=use_normalize)

    def normalize(self, name, data, mask=None):
        if data is None or (hasattr(data, "numel") and data.numel() == 0):
            return data
        
        if name not in self.stats:
            return data

        transform_func = self.transform_funcs.get(name)
        if transform_func is not None:
            data = transform_func(data)

        if self.use_normalize.get(name, True):
            mean = self.stats[name]['mean'].to(self.device)
            std  = self.stats[name]['std'].to(self.device)
            out = (data - mean) / std
        else:
            out = data

        if mask is not None:
            if not isinstance(mask, torch.Tensor):
                mask = torch.tensor(mask, device=self.device)
            mask = mask.to(self.device)
            if mask.dtype != torch.bool:
                mask = mask > 0
            while mask.dim() < out.dim():
                mask = mask.unsqueeze(-1)
            return torch.where(mask, out, torch.zeros_like(out))
        return out

    def denormalize(self, name, data):
        if data is None or (hasattr(data, "numel") and data.numel() == 0):
            return data
        
        if name not in self.stats:
            return data

        if self.use_normalize.get(name, True):
            mean = self.stats[name]['mean'].to(self.device)
            std  = self.stats[name]['std'].to(self.device)
            data = data * std + mean

        inv = self.inverse_transform_funcs.get(name)
        if inv is not None:
            data = inv(data)
        return data

    def to(self, device):
        self.device = device
        for name, s in self.stats.items():
            for k, v in s.items():
                if isinstance(v, torch.Tensor):
                    s[k] = v.to(device)
        return self
    
    def state_dict(self):
        return {
            'stats': {name: {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in s.items()} for name, s in self.stats.items()},
            'transform_types': self.transform_types,
            'use_normalize': self.use_normalize
        }

    def load_state_dict(self, state_dict):
        self.stats = {name: {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in s.items()} for name, s in state_dict['stats'].items()}
        self.transform_types = state_dict.get('transform_types', {})
        self.use_normalize = state_dict.get('use_normalize', {})
        self.transform_funcs = {}
        self.inverse_transform_funcs = {}
        for name in self.stats:
            t_type = self.transform_types.get(name, 'none')
            if t_type == 'none':
                self.transform_funcs[name] = None
                self.inverse_transform_funcs[name] = None
            elif t_type == 'log1p':
                self.transform_funcs[name] = lambda x: torch.sign(x) * torch.log1p(torch.abs(x))
                self.inverse_transform_funcs[name] = lambda x: torch.sign(x) * torch.expm1(torch.abs(x))
            else:
                raise ValueError(f"Unknown transform type '{t_type}' for {name}")
        for k, v in list(self.use_normalize.items()):
            if isinstance(v, int):
                self.use_normalize[k] = bool(v)