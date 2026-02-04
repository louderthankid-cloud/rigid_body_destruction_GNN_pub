import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data, Batch
import numpy as np
import json
import os
import h5py
import copy

import config
from config import data_dirs, device, transform_types, use_normalize, has_rel_quat
from utils import get_step_data, is_valid_data, augment_data, load_static_data
from normalizer import FixedNormalizer, initialize_fixed_normalizer 

class SimulationDataset(Dataset):
    def __init__(self, seed_ids, steps_per_seed, sequence_length, normalizer=None, base_dir=None):
        self.seed_ids = seed_ids
        self.steps_per_seed = steps_per_seed
        self.base_dir = base_dir
        self.sequence_length = sequence_length
        if normalizer is not None:
            #self.normalizer = normalizer
            self.normalizer = copy.deepcopy(normalizer) 
            self.normalizer.to('cpu') 
        else:
            self.normalizer = initialize_fixed_normalizer(
                data_dirs=data_dirs, device='cpu',
                transform_types=transform_types, use_normalize=use_normalize
            )
        self.valid_indices = []
        for key in self.seed_ids:
            b_id, s_id = key
            num_steps = len(self.steps_per_seed[key])
            for idx in range(num_steps - sequence_length):
                self.valid_indices.append((b_id, s_id, idx))
        
        #self.static_cache = {} # утечка 
    
    #def _get_cached_static(self, build_id, seed_id):
    #    key = (build_id, seed_id)
    #    if key not in self.static_cache:
    #        self.static_cache[key] = load_static_data(build_id, seed_id, base_dir=self.base_dir)
    #    return self.static_cache[key]
    
    def __len__(self):
        return len(self.valid_indices)
    
    def _prepare_static_tensors(self, raw_static):
        N = raw_static['N_total']
        
        # Создаем базовые тензоры (cpu)
        base_pos = torch.tensor(raw_static['d_positions'], dtype=torch.float32)
        base_rot = torch.tensor(raw_static['d_quaternions'], dtype=torch.float32)
        
        # Пустые заготовки для динамики
        base_vel = torch.zeros((N, 3), dtype=torch.float32)
        base_ang = torch.zeros((N, 3), dtype=torch.float32)
        
        base_active = torch.full((N, 1), -1.0, dtype=torch.float32)
        
        mass = torch.tensor(raw_static['d_masses'], dtype=torch.float32).unsqueeze(-1)
        radii = torch.tensor(raw_static['d_radii'], dtype=torch.float32)
        roles = torch.tensor(raw_static['d_roles'], dtype=torch.long)
        
        c_edges = torch.tensor(raw_static['edges_c'].T, dtype=torch.long)
        c_thr = torch.tensor(raw_static['thr_c'], dtype=torch.float32).unsqueeze(-1)
        c_use = torch.tensor(raw_static['use_break_c'], dtype=torch.float32).unsqueeze(-1)
        c_dists = torch.tensor(raw_static['initial_dists_c'], dtype=torch.float32).unsqueeze(-1)
        
        return {
            'pos': base_pos, 'rot': base_rot,
            'vel': base_vel, 'ang': base_ang,
            'active': base_active,
            'mass': mass, 'radii': radii, 'roles': roles,
            'c_edges': c_edges, 'c_thr': c_thr, 'c_use': c_use, 'c_dists': c_dists
        }
    
    def __getitem__(self, idx):
        build_id, seed_id, start_idx = self.valid_indices[idx]
        
        raw_static = load_static_data(build_id, seed_id, base_dir=self.base_dir)
        
        st = self._prepare_static_tensors(raw_static)
        
        steps_list = self.steps_per_seed[(build_id, seed_id)]
        
        needed_steps = []

        max_lookahead = self.sequence_length + 1
        for t in range(max_lookahead):
            curr_idx = start_idx + t
            if curr_idx < len(steps_list):
                needed_steps.append(steps_list[curr_idx])
        
        from utils import get_sequence_dynamic_data
        dynamic_seq = get_sequence_dynamic_data(build_id, seed_id, needed_steps, 
                                              base_dir=self.base_dir, static_data=raw_static)
        
        graphs = []
        dt_scalar = raw_static['dt']
        
        mass_n = self.normalizer.normalize('mass', st['mass'])
        
        for t in range(self.sequence_length):
            if t >= len(dynamic_seq):
                break
                
            curr_dyn = dynamic_seq[t]
            
            pos_t = st['pos'].clone()
            vel_t = st['vel'].clone()
            rot_t = st['rot'].clone()
            ang_t = st['ang'].clone()
            active_t = st['active'].clone()
            
            idx_mask = curr_dyn['indices'] 
            mask_torch = torch.tensor(idx_mask, dtype=torch.long)
            
            pos_t[mask_torch] = torch.from_numpy(curr_dyn['pos'])
            vel_t[mask_torch] = torch.from_numpy(curr_dyn['vel'])
            rot_t[mask_torch] = torch.from_numpy(curr_dyn['rot'])
            ang_t[mask_torch] = torch.from_numpy(curr_dyn['ang'])
            active_t[mask_torch] = torch.from_numpy(curr_dyn['active'])
            
            pos_n = self.normalizer.normalize('pos', pos_t)
            vel_n = self.normalizer.normalize('vel', vel_t)
            rot_n = self.normalizer.normalize('rot', rot_t)
            ang_n = self.normalizer.normalize('ang_vel', ang_t)
            
            x_out = torch.cat([pos_n, vel_n, rot_n, ang_n, mass_n, active_t], dim=-1)
            
            # граф
            edges_np = curr_dyn['edges']
            if edges_np.size == 0:
                edge_index = torch.empty((2, 0), dtype=torch.long)
            else:
                edge_index = torch.from_numpy(edges_np.T).long()
                
            dyn_edge_dist = torch.from_numpy(curr_dyn['edge_dists']).float().unsqueeze(-1)
            edge_attr_raw = curr_dyn['edge_attr']
            use_br = torch.from_numpy(edge_attr_raw[:, 0] > 0).float().unsqueeze(-1)
            thr = torch.from_numpy(edge_attr_raw[:, 1]).float().unsqueeze(-1)
            
            edge_dyn_n = self.normalizer.normalize('edge_dynamic', dyn_edge_dist)
            thr_n = self.normalizer.normalize('edge_threshold', thr, mask=use_br)
            
            # Rel Vel
            row, col = edge_index
            if row.numel() > 0:
                rel_vel = vel_n[row] - vel_n[col]
            else:
                rel_vel = torch.empty((0, 3))
            
            attr_list = [edge_dyn_n, thr_n, use_br, rel_vel]
            
            if curr_dyn['edge_rel_quat'] is not None:
                erq = torch.from_numpy(curr_dyn['edge_rel_quat']).float()
                erq_n = self.normalizer.normalize('edge_rel_quat', erq)
                attr_list.append(erq_n)
                
            edge_attr = torch.cat(attr_list, dim=1)
            
            graph = Data(x=x_out, edge_index=edge_index, edge_attr=edge_attr)
            
            # нужно для rollout'a 
            graph.gid = torch.arange(len(pos_t))
            graph.dt = torch.full((len(pos_t), 1), dt_scalar)
            graph.initial_pos = st['pos']
            graph.roles = st['roles']
            graph.radii = st['radii']
            graph.constraint_edge_index = st['c_edges']
            graph.constraint_thr = st['c_thr']
            graph.constraint_use_breaking = st['c_use']
            graph.initial_constraint_dists = st['c_dists']
            
            graph.meta = (build_id, seed_id, start_idx + t)
            
            # расчёт усуорений
            if t + 1 < len(dynamic_seq):
                next_dyn = dynamic_seq[t+1]
                
                vel_next_full = st['vel'].clone() 
                ang_next_full = st['ang'].clone()
                
                msk_next = torch.tensor(next_dyn['indices'], dtype=torch.long)
                vel_next_full[msk_next] = torch.from_numpy(next_dyn['vel'])
                ang_next_full[msk_next] = torch.from_numpy(next_dyn['ang'])
                
                acc_lin = (vel_next_full - vel_t) / dt_scalar
                acc_ang = (ang_next_full - ang_t) / dt_scalar
                
                acc_lin_n = self.normalizer.normalize('acc', acc_lin)
                acc_ang_n = self.normalizer.normalize('ang_acc', acc_ang)
                
                graph.y = torch.cat([acc_lin_n, acc_ang_n], dim=-1)
            
            graphs.append((graph, None))
            
        return graphs

    