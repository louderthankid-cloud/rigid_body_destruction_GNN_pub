import torch
from torch import nn
from torch_geometric.nn import MessagePassing
from torch_geometric.data import Data
from torch_geometric.utils import degree

from physics_utils import quat_mult, integrate_quat, compute_dynamic_norm, compute_dynamic_norm_batched, compute_rel_quats, build_spatial_hash, find_neighbors

from config import (activator_threshold, break_point, edge_feat_size, spatial_radius, spatial_table_size, spatial_max_neighbors)

class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_layers=2, act=nn.SiLU, dropout=0.1): #как будто не релу надо, а soft plus какой-нибудь. проба, до этого act=nn.ReLU было
        super().__init__()
        layers = []
        for i in range(num_layers):
            in_size = input_size if i == 0 else hidden_size
            layers.append(nn.Linear(in_size, hidden_size))
            layers.append(act())
            #layers.append(nn.Dropout(dropout)) # новая фича
        layers.append(nn.Linear(hidden_size, output_size))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

class InteractionNetwork(MessagePassing):
    def __init__(self, node_latent_size, edge_latent_size, hidden_size):
        super().__init__(aggr='add')
        self.edge_latent_size = edge_latent_size
        self.edge_mlp = MLP(
            input_size=node_latent_size * 2 + edge_latent_size,
            hidden_size=hidden_size,
            output_size=edge_latent_size
        )
        self.node_mlp = MLP(
            input_size=node_latent_size + edge_latent_size,
            hidden_size=hidden_size,
            output_size=node_latent_size
        )

    def forward(self, x, edge_index, edge_attr):
        if edge_index is None or edge_index.numel() == 0:
            return x, edge_attr

        row, col = edge_index
        
        x_i, x_j = x[row], x[col]
        edge_input = torch.cat([x_i, x_j, edge_attr], dim=-1)
        
        edge_update = self.edge_mlp(edge_input)
        new_edge_attr = edge_attr + edge_update 
        
        aggr_out = self.propagate(edge_index, x=x, edge_attr=new_edge_attr)
        
        node_input = torch.cat([x, aggr_out], dim=-1)
        node_update = self.node_mlp(node_input)
        
        new_x = x + node_update 
        
        return new_x, new_edge_attr

    def message(self, x_j, edge_attr):
        return edge_attr

class EncodeProcessDecode(nn.Module):
    def __init__(self, node_input_size, latent_size, hidden_size, num_mp_steps, output_size, edge_feat_size):
        super().__init__()
        self.edge_encoder = MLP(edge_feat_size, hidden_size, latent_size)
        self.node_encoder = MLP(node_input_size, hidden_size, latent_size)
        self.processor = nn.ModuleList([
            InteractionNetwork(latent_size, latent_size, hidden_size)
            for _ in range(num_mp_steps)
        ])
        #self.gru = nn.GRUCell(latent_size, latent_size) # новая фича
        #self.layernorm = nn.LayerNorm(latent_size) # новая фича
        self.node_norm = nn.LayerNorm(latent_size)
        self.edge_norm = nn.LayerNorm(latent_size) 
        self.decoder = MLP(latent_size, hidden_size, output_size)

    def forward(self, x, edge_index, edge_attr):
        node_latent = self.node_encoder(x)
        
        if edge_attr is not None and edge_attr.shape[1] > 0:
            edge_latent = self.edge_encoder(edge_attr)
        else:
            edge_latent = torch.zeros((0, node_latent.shape[1]), device=x.device)
        
        for processor in self.processor:
            node_latent, edge_latent = processor(node_latent, edge_index, edge_latent)
            node_latent = self.node_norm(node_latent)
            if edge_latent.shape[0] > 0:
                edge_latent = self.edge_norm(edge_latent)
        out = self.decoder(node_latent)
        return out

class PhysicsGNN(nn.Module):
    def __init__(self, node_input_size, latent_size, hidden_size, num_message_passing_steps, output_size, edge_feat_size):
        super().__init__()
        self.edp = EncodeProcessDecode(
            node_input_size=node_input_size,
            latent_size=latent_size,
            hidden_size=hidden_size,
            num_mp_steps=num_message_passing_steps,
            output_size=output_size,
            edge_feat_size=edge_feat_size
        )

    def forward(self, data):
        
        if hasattr(data, 'edge_index') and data.edge_index is not None:
            if not isinstance(data.edge_index, torch.Tensor):
                data.edge_index = torch.tensor(data.edge_index, dtype=torch.long, device=data.x.device)
            else:
                if data.edge_index.dtype != torch.long:
                    data.edge_index = data.edge_index.long().to(data.x.device)
                else:
                    data.edge_index = data.edge_index.to(data.x.device)
        
        return self.edp(data.x, data.edge_index, data.edge_attr)

    def step(self, data, dt, normalizer, edge_attr_override=None, initial_raw_dists=None):
        if not hasattr(data, 'edge_index') or data.edge_index is None:
            data.edge_index = torch.zeros((2,0), dtype=torch.long, device=data.x.device)
        if not hasattr(data, 'edge_attr') or data.edge_attr is None:
            data.edge_attr = torch.zeros((0, 3), dtype=torch.float32, device=data.x.device)
        
        num_nodes = data.x.shape[0]
        
        dt_per_node = dt
        
        acc_pred = self.forward(data)
        
        pos_n = data.x[:, 0:3]
        vel_n = data.x[:, 3:6]
        rot_n = data.x[:, 6:10]
        ang_n = data.x[:, 10:13]
        mass_n = data.x[:, 13:14]
        active_n = data.x[:, 14:15]

        pos = normalizer.denormalize('pos', pos_n)
        vel = normalizer.denormalize('vel', vel_n)
        rot = normalizer.denormalize('rot', rot_n)
        ang = normalizer.denormalize('ang_vel', ang_n)
        
        a_lin = normalizer.denormalize('acc', acc_pred[:, 0:3])
        a_ang = normalizer.denormalize('ang_acc', acc_pred[:, 3:6])

        # active_n имеет размер со значениями 1, 0, -1
        current_active = active_n.squeeze(-1) # (N,)
  
        exists_mask = (current_active > -0.1)     
        is_active_mask = (current_active > 0.5)  
        
        is_affected = torch.zeros_like(is_active_mask, dtype=torch.bool)
        if data.edge_index is not None and data.edge_index.numel() > 0:
            is_affected[data.edge_index.flatten()] = True
            
        move_mask = exists_mask & (is_active_mask | is_affected)

        vel_new = vel.clone()
        pos_new = pos.clone()
        ang_new = ang.clone()
        rot_new = rot.clone()

        dt_masked = dt_per_node[move_mask]
        
        vel_new[move_mask] = vel[move_mask] + a_lin[move_mask] * dt_masked
        pos_new[move_mask] = pos[move_mask] + vel_new[move_mask] * dt_masked
        ang_new[move_mask] = ang[move_mask] + a_ang[move_mask] * dt_masked
        rot_new[move_mask] = integrate_quat(rot[move_mask], ang_new[move_mask], dt_masked)

        src_mask = (current_active > 0.5)
        src_pos = pos_new[src_mask]
        src_ids = torch.nonzero(src_mask).squeeze(-1)
        src_radii = data.radii[src_mask]

        all_ids = torch.arange(pos_new.shape[0], device=pos_new.device)
        
        global_hash_data = build_spatial_hash(pos_new, all_ids, spatial_radius, spatial_table_size)
        
        all_radii = data.radii 

        neighbors_list = find_neighbors(
            active_pos=src_pos, 
            active_ids=src_ids, 
            all_pos=pos_new,      
            all_ids=all_ids, 
            cell_size=spatial_radius, 
            table_size=spatial_table_size, 
            max_neighbors=spatial_max_neighbors,      
            passive_hash_data=global_hash_data, 
            active_radii=src_radii, 
            passive_radii=all_radii,
            skip_active_search=False 
        )
        
        new_active = current_active.clone()
        
        directed_edges = []
        
        for i, global_i in enumerate(src_ids):
            for global_j in neighbors_list[i]:
                
                if new_active[global_j] < -0.1:
                    new_active[global_j] = 0.0
                
                directed_edges.append((global_i.item(), global_j))
                directed_edges.append((global_j, global_i.item()))

        disp = torch.norm(pos_new - data.initial_pos, dim=1)
        #ACTIVATOR_THRESHOLD = config.activator_threshold  #0.3 
        
        to_activate_mask = (data.roles == 0) & (new_active > -0.1) & (disp > activator_threshold)

        if hasattr(data, 'constraint_edge_index') and data.constraint_edge_index is not None:
             row_c, col_c = data.constraint_edge_index
             diffs_c = pos_new[row_c] - pos_new[col_c]
             current_dists_c = torch.norm(diffs_c, dim=1, keepdim=True)
             
             curr_d_flat = current_dists_c.view(-1)
             init_d_flat = data.initial_constraint_dists.view(-1)
             
             exceed = (curr_d_flat - init_d_flat) > break_point #0.1 # break_point
             
             ub_flat = data.constraint_use_breaking.view(-1)
             will_break = (ub_flat > 0.5) & exceed
             
             data.constraint_use_breaking[will_break] = 0.0 

        N_nodes = pos_new.shape[0]
        final_nodes_mask = torch.zeros(N_nodes, dtype=torch.bool, device=pos_new.device)
        
        active_mask = (new_active > 0.5)
        final_nodes_mask[active_mask] = True
        
        spatial_neighbors_indices = []
        for n_list in neighbors_list:
            spatial_neighbors_indices.extend(n_list)
        
        if spatial_neighbors_indices:
            spatial_tensor = torch.tensor(spatial_neighbors_indices, dtype=torch.long, device=pos_new.device)
            final_nodes_mask[spatial_tensor] = True

        expansion_hops = 1
        
        if expansion_hops > 0 and hasattr(data, 'constraint_edge_index') and data.constraint_edge_index is not None:
            ub_flat = data.constraint_use_breaking.view(-1)
            alive_mask = (ub_flat > 0.5)
            
            if alive_mask.any():
                row_c = data.constraint_edge_index[0][alive_mask]
                col_c = data.constraint_edge_index[1][alive_mask]
                
                current_frontier_mask = final_nodes_mask.clone()
                
                for _ in range(expansion_hops):
                    mask_from_row = current_frontier_mask[row_c]
                    candidates_from_row = col_c[mask_from_row]
                    
                    mask_from_col = current_frontier_mask[col_c]
                    candidates_from_col = row_c[mask_from_col]
                    
                    next_frontier_mask = torch.zeros_like(final_nodes_mask)
                    next_frontier_mask[candidates_from_row] = True
                    next_frontier_mask[candidates_from_col] = True
                    
                    next_frontier_mask = next_frontier_mask & (~final_nodes_mask)
                    
                    if not next_frontier_mask.any():
                        break
                        
                    final_nodes_mask = final_nodes_mask | next_frontier_mask
                    
                    current_frontier_mask = next_frontier_mask
        
        restore_mask = (new_active < -0.1) & final_nodes_mask
        new_active[restore_mask] = 0.0

        disp = torch.norm(pos_new - data.initial_pos, dim=1)
        
        to_activate_mask = (data.roles == 0) & (new_active > -0.1) & (disp > activator_threshold)
        new_active[to_activate_mask] = 1.0

        directed_edges = []

        for i, global_i in enumerate(src_ids):
            g_i = global_i.item()
            for g_j in neighbors_list[i]:
                if final_nodes_mask[g_i] and final_nodes_mask[g_j]:
                    directed_edges.append((g_i, g_j))
                    directed_edges.append((g_j, g_i))

        if hasattr(data, 'constraint_edge_index') and data.constraint_edge_index is not None:
             alive_constraints_mask = (data.constraint_use_breaking.view(-1) > 0.5)
             if alive_constraints_mask.any():
                 row_c = data.constraint_edge_index[0, alive_constraints_mask]
                 col_c = data.constraint_edge_index[1, alive_constraints_mask]
                 
                 both_valid = final_nodes_mask[row_c] & final_nodes_mask[col_c]
                 
                 final_u = row_c[both_valid].tolist()
                 final_v = col_c[both_valid].tolist()
                 
                 for k in range(len(final_u)):
                     u, v = final_u[k], final_v[k]
                     directed_edges.append((u, v))
                     directed_edges.append((v, u))
        
        if directed_edges:
            edges_tensor = torch.tensor(list(set(directed_edges)), dtype=torch.long, device=pos.device).T
        else:
            edges_tensor = torch.zeros((2, 0), dtype=torch.long, device=pos.device)


        pos_new_n = normalizer.normalize('pos', pos_new)
        vel_new_n = normalizer.normalize('vel', vel_new)
        ang_new_n = normalizer.normalize('ang_vel', ang_new)
        rot_new_n = normalizer.normalize('rot', rot_new)
        
        active_new_n = new_active.unsqueeze(-1) 
        
        new_x = torch.cat([pos_new_n, vel_new_n, rot_new_n, ang_new_n, mass_n, active_new_n], dim=-1)

        if edges_tensor.shape[1] > 0:
            row, col = edges_tensor
            diffs = pos_new[row] - pos_new[col]
            dists = torch.norm(diffs, dim=1, keepdim=True)
            dists_n = normalizer.normalize('edge_dynamic', dists)
            
            attr_dist = dists_n
            
            E = edges_tensor.shape[1]
            attr_thr = torch.zeros((E, 1), device=pos.device)
            attr_brk = torch.zeros((E, 1), device=pos.device)

            if hasattr(data, 'constraint_edge_index') and data.constraint_edge_index is not None:
                c_edges = data.constraint_edge_index.T  
                c_map = {}
                for k in range(c_edges.shape[0]):
                    u, v = c_edges[k].tolist()
                    key = tuple(sorted((u, v)))
                    c_map[key] = k
                
                current_edges = edges_tensor.T 
                for k in range(E):
                    u, v = current_edges[k].tolist()
                    key = tuple(sorted((u, v)))
                    if key in c_map:
                        idx = c_map[key]
                        raw_thr = data.constraint_thr[idx]
                        is_brk = data.constraint_use_breaking[idx]
                        
                        n_thr = normalizer.normalize('edge_threshold', raw_thr)
                        
                        attr_thr[k] = n_thr if is_brk > 0.5 else 0.0
                        attr_brk[k] = is_brk
            
            rel_vel = vel_new_n[row] - vel_new_n[col]
            
            attr_list = [attr_dist, attr_thr, attr_brk, rel_vel]
            #attr_list = [attr_dist, attr_thr, attr_brk]

            rq = compute_rel_quats(rot_new, edges_tensor)
            rq_n = normalizer.normalize('edge_rel_quat', rq)
            attr_list.append(rq_n)

            new_attrs = torch.cat(attr_list, dim=-1)

        else:
            num_ch = edge_feat_size #10#7
            new_attrs = torch.zeros((0, num_ch), device=pos.device)

        new_data = Data(x=new_x, edge_index=edges_tensor, edge_attr=new_attrs)
        
        new_data.dt = data.dt
        new_data.radii = data.radii
        new_data.initial_pos = data.initial_pos
        new_data.roles = data.roles
        new_data.constraint_edge_index = data.constraint_edge_index
        new_data.constraint_thr = data.constraint_thr
        new_data.initial_constraint_dists = data.initial_constraint_dists
        new_data.constraint_use_breaking = data.constraint_use_breaking

        return new_data, acc_pred

    