import torch

from config import collision_epsilon

#collision_epsilon = 0.5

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

def compute_rel_quats(rot, edge_index):
    row, col = edge_index
    rot_i = rot[row]  # (E,4)
    rot_j = rot[col]  # (E,4)
    rot_i_inv = rot_i.clone()
    rot_i_inv[:, 1:] *= -1.0
    rel_quat = quat_mult(rot_i_inv, rot_j)
    rel_quat = rel_quat / torch.norm(rel_quat, dim=-1, keepdim=True).clamp(min=1e-6)
    return rel_quat

#def compute_dynamic_norm_FUCKIN_PIECE_OF_DOGSHIT_CAUSE_THESE_FUCKING_BATCHES_DONT_WORK_PROPERLY(pos, normalizer, edge_index, batch):
def compute_dynamic_norm(pos, normalizer, edge_index):
    row, col = edge_index
    diff = pos[row] - pos[col]
    euclid_dist = torch.norm(diff, dim=-1, keepdim=True)
    normalized = normalizer.normalize('edge_dynamic', euclid_dist)
    return normalized, euclid_dist  # return (normalized, raw)

def compute_dynamic_norm_batched(pos, normalizer, edge_index, batch):
    row, col = edge_index
    diff = pos[row] - pos[col]
    euclid_dist = torch.norm(diff, dim=-1, keepdim=True)
    normalized = normalizer.normalize('edge_dynamic', euclid_dist)
    return normalized, euclid_dist  # return (normalized, raw)

# Spatial_hashing и neighbor_search функции 

def get_cell_3d(position, radius):
    return torch.floor(position / radius).to(torch.int32)

def hash_cell_3d(cell, hash_k1=15823, hash_k2=9737333, hash_k3=440817757, block_size=50):
    ucell = (cell + block_size // 2).to(torch.int64)  
    local_cell = ucell % block_size
    block_id = ucell // block_size
    block_hash = block_id[:, 0] * hash_k1 + block_id[:, 1] * hash_k2 + block_id[:, 2] * hash_k3
    local_hash = local_cell[:, 0] + block_size * (local_cell[:, 1] + block_size * local_cell[:, 2])
    return (local_hash + block_hash).to(torch.int64)

def key_from_hash(hashes, table_size):
    return hashes % table_size

def build_spatial_hash(positions, ids, radius, table_size):
    N = positions.shape[0]
    device = positions.device
    
    if N == 0:
        sorted_ids = torch.zeros((0,), dtype=ids.dtype, device=device)
        sorted_hashes = torch.zeros((0,), dtype=torch.int64, device=device)
        sorted_keys = torch.zeros((0,), dtype=torch.int64, device=device)
        spatial_offsets = torch.zeros((table_size,), dtype=torch.long, device=device)
        return sorted_ids, sorted_hashes, sorted_keys, spatial_offsets
    
    cells = get_cell_3d(positions, radius)
    hashes = hash_cell_3d(cells)
    keys = key_from_hash(hashes, table_size)
    
    sort_indices = torch.argsort(keys)
    sorted_keys = keys[sort_indices]
    sorted_ids = ids[sort_indices]
    sorted_hashes = hashes[sort_indices]

    spatial_offsets = torch.full((table_size,), N, dtype=torch.long, device=positions.device)
    change_pos = torch.nonzero(torch.cat([torch.ones(1, device=positions.device, dtype=torch.bool),
                                         sorted_keys[1:] != sorted_keys[:-1]]), as_tuple=False).squeeze()
    spatial_offsets[sorted_keys[change_pos]] = change_pos
    return sorted_ids, sorted_hashes, sorted_keys, spatial_offsets

def find_neighbors(active_pos, active_ids, all_pos, all_ids, cell_size, table_size, max_neighbors,
                   passive_hash_data, active_radii, passive_radii, skip_active_search=False):
    device = active_pos.device
    active_sorted_ids, active_sorted_hashes, active_sorted_keys, active_spatial_offsets = build_spatial_hash(active_pos, active_ids, cell_size, table_size)
    passive_sorted_ids, passive_sorted_hashes, passive_sorted_keys, passive_spatial_offsets = passive_hash_data
    
    neighbors_per_active = [[] for _ in range(len(active_ids))]
    id_to_active_idx = {active_ids[k].item(): k for k in range(len(active_ids))}
    
    max_r = max(active_radii.max().item(), passive_radii.max().item()) if len(passive_radii) > 0 else active_radii.max().item()
    
    for ai in range(len(active_ids)):
        my_id = active_ids[ai].item()
        my_pos = active_pos[ai]
        my_r = active_radii[ai].item()
        mo = int(torch.ceil(torch.tensor(my_r + max_r) / cell_size).item())
        ox = torch.arange(-mo, mo+1, device=device)
        oy = torch.arange(-mo, mo+1, device=device)
        oz = torch.arange(-mo, mo+1, device=device)
        ox, oy, oz = torch.meshgrid(ox, oy, oz, indexing='ij')
        offsets_grid = torch.stack([ox.flatten(), oy.flatten(), oz.flatten()], dim=-1)
        dists = torch.norm(offsets_grid * cell_size, dim=-1)
        mask = dists <= (my_r + max_r)
        offsets_dynamic = offsets_grid[mask]

        my_cell = get_cell_3d(my_pos.unsqueeze(0), cell_size)[0]

        for offset in offsets_dynamic:
            n_cell = my_cell + offset
            n_hash = hash_cell_3d(n_cell.unsqueeze(0))[0]
            n_key = key_from_hash(n_hash.unsqueeze(0), table_size)[0].item()

            if not skip_active_search:
                start = passive_spatial_offsets[n_key].item()
            curr = start
            while curr < len(passive_sorted_ids) and passive_sorted_keys[curr].item() == n_key:
                if passive_sorted_hashes[curr].item() == n_hash.item():
                    n_id = passive_sorted_ids[curr].item()
                    
                    if n_id != my_id: 
                        n_pos = all_pos[n_id] 
                        
                        r_j = passive_radii[n_id].item() 
                        
                        dist = torch.norm(my_pos - n_pos).item()
                        if dist < (my_r + r_j + collision_epsilon):
                            neighbors_per_active[ai].append(n_id)
                curr += 1

        # сортировка и усечение по max_neighbors
        neighbors_per_active[ai] = sorted(neighbors_per_active[ai], key=lambda idx: torch.norm(my_pos - all_pos[idx]).item())
        neighbors_per_active[ai] = neighbors_per_active[ai][:max_neighbors]

    return neighbors_per_active
