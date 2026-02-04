import bpy
import os
import sys
import argparse
import json
import random
import math
import numpy as np
import uuid
import shutil
from mathutils import Vector, Quaternion
import h5py
import time
from numba import njit, prange
from numba.typed import List

current_dir = os.path.dirname(os.path.abspath(__file__))

if current_dir not in sys.path:
    sys.path.append(current_dir)

import config

def get_args():
    parser = argparse.ArgumentParser()
    
    parser.add_argument("--start_seed", type=int, default=0, help="Start seed for this batch")
    parser.add_argument("--count", type=int, default=10, help="Number of seeds to process")
    
    #parser.add_argument("--expansion_hops", type=int, default=1, help="0 = radius only (classic), 1 = radius + constraints expansion")
    
    parser.add_argument("--step", type=int, default=1, help="Stride for seed iteration (e.g. set to total number of workers)")
    
    if "--" in sys.argv:
        argv = sys.argv[sys.argv.index("--") + 1:]
    else:
        argv = []
        
    return parser.parse_known_args(argv)[0]

FRACTURED_COLLECTION = "Fractured"
PROJECTILE_COLLECTION = "Projectile"
FLOOR_COLLECTION = "Floor"
SAVE_DIR = config.dataset_dir #r"C:\Users\admin\Desktop\proj2\dataset"
BUILD_NAME = config.current_build_name #"build_252_speed_test_opt" 

BASE_FPS = config.base_fps #24
START_FRAME = config.start_frame #1
Num_Sim_Frames = config.sim_frames #100#250

#SEEDS = list(range(0, 2))

SAFETY_FACTOR = config.safety_factor #0.05
break_point = config.break_point #0.1

ACTIVATOR_THRESHOLD = config.activator_threshold #0.3
SPATIAL_MAX_NEIGHBORS = config.spatial_max_neighbors #16 
COLLISION_EPSILON = config.collision_epsilon #0.5

SPATIAL_RADIUS = config.spatial_radius #2.0  
SPATIAL_TABLE_SIZE = config.spatial_table_size #10000  

BALL_START_RADIUS = config.ball_radius #10.0
BALL_START_RADIUS_JITTER = config.ball_radius_jitter #0.15
BALL_HEIGHT_OFFSET = config.ball_height_offset #1.0
MIN_RELEASE_DISTANCE = config.min_release_distance #0.15
BALL_SPEED_RANGE = config.ball_speed_range #(40.0, 50.0)

K_NEIGHBORS = 12
MAKE_EDGES_UNDIRECTED = True
ADDITIONAL_NEIGHBORS = 0
CLEAR_OLD_KEYFRAMES = True

# Spatial Hashing 
SPATIAL_HASH_K1 = 15823
SPATIAL_HASH_K2 = 9737333
SPATIAL_HASH_K3 = 440817757
SPATIAL_BLOCK_SIZE = 50  

STOP_VEL_THRESHOLD = config.stop_vel_threshold #0.05 
STOP_ANG_THRESHOLD = config.stop_ang_threshold #0.1
# Сколько статичных кадров записать перед выходом 
STOP_PATIENCE = config.stop_patience #2
MIN_SIM_FRAMES = config.min_sim_frames #1

@njit(fastmath=True)
def get_cell_3d_jit(pos_x, pos_y, pos_z, cell_size):
    cx = int(np.floor(pos_x / cell_size))
    cy = int(np.floor(pos_y / cell_size))
    cz = int(np.floor(pos_z / cell_size))
    return cx, cy, cz

@njit(fastmath=True)
def hash_cell_3d_jit(cx, cy, cz):
    ucx = (cx + SPATIAL_BLOCK_SIZE // 2)
    ucy = (cy + SPATIAL_BLOCK_SIZE // 2)
    ucz = (cz + SPATIAL_BLOCK_SIZE // 2)
    
    block_id_x = int(ucx) // SPATIAL_BLOCK_SIZE
    block_id_y = int(ucy) // SPATIAL_BLOCK_SIZE
    block_id_z = int(ucz) // SPATIAL_BLOCK_SIZE
    
    local_cell_x = int(ucx) % SPATIAL_BLOCK_SIZE
    local_cell_y = int(ucy) % SPATIAL_BLOCK_SIZE
    local_cell_z = int(ucz) % SPATIAL_BLOCK_SIZE
    
    block_hash = (block_id_x * SPATIAL_HASH_K1 + 
                  block_id_y * SPATIAL_HASH_K2 + 
                  block_id_z * SPATIAL_HASH_K3)
                  
    local_hash = (local_cell_x + 
                  SPATIAL_BLOCK_SIZE * (local_cell_y + SPATIAL_BLOCK_SIZE * local_cell_z))
                  
    return np.uint32(local_hash + block_hash)

@njit(fastmath=True)
def build_spatial_hash_jit(positions, radius, table_size):
    N = positions.shape[0]
    keys = np.zeros(N, dtype=np.int32)
    hashes = np.zeros(N, dtype=np.uint32)
    ids = np.arange(N, dtype=np.int32)
    
    for i in range(N):
        cx, cy, cz = get_cell_3d_jit(positions[i, 0], positions[i, 1], positions[i, 2], radius)
        h = hash_cell_3d_jit(cx, cy, cz)
        hashes[i] = h
        keys[i] = h % table_size
        
    sort_indices = np.argsort(keys)
    
    sorted_ids = ids[sort_indices]
    sorted_hashes = hashes[sort_indices]
    sorted_keys = keys[sort_indices]
    
    # Build offsets
    spatial_offsets = np.full(table_size + 1, N, dtype=np.uint32)
    
    for i in range(N):
        key = sorted_keys[i]
        if spatial_offsets[key] == N:
            spatial_offsets[key] = i
    spatial_offsets[table_size] = N
    
    return sorted_ids, sorted_hashes, sorted_keys, spatial_offsets

@njit(fastmath=True)
def find_neighbors_jit(
    active_indices,     
    active_radii,      
    all_pos,            
    all_radii,          
    
    target_ids, target_hashes, target_keys, target_offsets,
    target_real_indices, 
    
    cell_size, table_size, max_neighbors, max_r_global,
    skip_self_check=False
):
    num_active = len(active_indices)
    
    buffer_size = 128 
    
    max_edges = num_active * max_neighbors
    out_edges = np.zeros((max_edges, 2), dtype=np.int32)
    out_dists = np.zeros((max_edges,), dtype=np.float32)
    edge_count = 0
    
    for i in range(num_active):
        global_id_i = active_indices[i]
        pos_i = all_pos[global_id_i]
        r_i = active_radii[i]
        
        search_r = r_i + max_r_global
        mo = int(np.ceil(search_r / cell_size))
        
        cx, cy, cz = get_cell_3d_jit(pos_i[0], pos_i[1], pos_i[2], cell_size)
        
        candidates_idx = np.empty(buffer_size, dtype=np.int32)
        candidates_dist = np.empty(buffer_size, dtype=np.float32)
        cand_count = 0
        
        for dx in range(-mo, mo + 1):
            for dy in range(-mo, mo + 1):
                for dz in range(-mo, mo + 1):
                    dist_sq_offset = (dx*cell_size)**2 + (dy*cell_size)**2 + (dz*cell_size)**2
                    
                    ncx, ncy, ncz = cx + dx, cy + dy, cz + dz
                    nh = hash_cell_3d_jit(ncx, ncy, ncz)
                    nk = nh % table_size
                    
                    start = target_offsets[nk]
                    end = target_offsets[nk+1] 
                    
                    curr = start
                    while curr < len(target_ids) and target_keys[curr] == nk:
                        if target_hashes[curr] == nh:
                            local_target_id = target_ids[curr]
                            global_target_id = target_real_indices[local_target_id]
                            
                            if skip_self_check and global_target_id == global_id_i:
                                curr += 1
                                continue
                                
                            # Check distance
                            pos_j = all_pos[global_target_id]
                            
                            d2 = (pos_i[0]-pos_j[0])**2 + (pos_i[1]-pos_j[1])**2 + (pos_i[2]-pos_j[2])**2
                            dist = np.sqrt(d2)
                            
                            r_j = all_radii[global_target_id]
                            
                            if dist < (r_i + r_j + COLLISION_EPSILON):
                                # Add to candidates
                                if cand_count < buffer_size:
                                    candidates_idx[cand_count] = global_target_id
                                    candidates_dist[cand_count] = dist
                                    cand_count += 1
                        curr += 1
        
        for k in range(cand_count):
            for l in range(k + 1, cand_count):
                if candidates_dist[l] < candidates_dist[k]:
                    td = candidates_dist[k]
                    candidates_dist[k] = candidates_dist[l]
                    candidates_dist[l] = td
                    ti = candidates_idx[k]
                    candidates_idx[k] = candidates_idx[l]
                    candidates_idx[l] = ti
                    
        take = min(cand_count, max_neighbors)
        for k in range(take):
            out_edges[edge_count, 0] = global_id_i
            out_edges[edge_count, 1] = candidates_idx[k]
            out_dists[edge_count] = candidates_dist[k]
            edge_count += 1
            
    return out_edges[:edge_count], out_dists[:edge_count]

@njit(fastmath=True)
def bfs_check_activation(
    layer_indices, 
    all_pos, 
    initial_pos,
    radii,
    rem_ids_global, 
    rem_pos, 
    rem_radii,
    threshold
):

    h_ids, h_hashes, h_keys, h_offsets = build_spatial_hash_jit(
        rem_pos, SPATIAL_RADIUS, SPATIAL_TABLE_SIZE
    )
    
    newly_activated = []
    
    max_r = 0.0
    if len(rem_radii) > 0:
        max_r = np.max(rem_radii)
    
    for i in range(len(layer_indices)):
        active_gid = layer_indices[i]
        pos_a = all_pos[active_gid]
        r_a = radii[active_gid]
        
        search_r = r_a + max_r
        mo = int(np.ceil(search_r / SPATIAL_RADIUS))
        
        cx, cy, cz = get_cell_3d_jit(pos_a[0], pos_a[1], pos_a[2], SPATIAL_RADIUS)
        
        for dx in range(-mo, mo + 1):
            for dy in range(-mo, mo + 1):
                for dz in range(-mo, mo + 1):
                    ncx, ncy, ncz = cx + dx, cy + dy, cz + dz
                    nh = hash_cell_3d_jit(ncx, ncy, ncz)
                    nk = nh % SPATIAL_TABLE_SIZE
                    
                    curr = h_offsets[nk]
                    while curr < len(h_ids) and h_keys[curr] == nk:
                        if h_hashes[curr] == nh:
                            local_rem_id = h_ids[curr]
                            global_rem_id = rem_ids_global[local_rem_id]
                            
                            pos_rem = all_pos[global_rem_id]
                            r_rem = radii[global_rem_id]
                            d2 = (pos_a[0]-pos_rem[0])**2 + (pos_a[1]-pos_rem[1])**2 + (pos_a[2]-pos_rem[2])**2
                            dist = np.sqrt(d2)
                            
                            if dist < (r_a + r_rem + COLLISION_EPSILON):
                                init_p = initial_pos[global_rem_id]
                                disp2 = (pos_rem[0]-init_p[0])**2 + (pos_rem[1]-init_p[1])**2 + (pos_rem[2]-init_p[2])**2
                                if disp2 > threshold * threshold:
                                    newly_activated.append(global_rem_id)
                        curr += 1
                        
    return newly_activated

# функции
def atomic_write_bytes(path, data_bytes):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data_bytes)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)

def atomic_write_h5(target_path, write_fn):
    tmp = f"{target_path}.{uuid.uuid4().hex}.tmp"
    try:
        write_fn(tmp)
        try:
            os.replace(tmp, target_path)
        except OSError:

            pass
    except Exception as e:
        raise e
    finally:
        if os.path.exists(tmp):  
            try: os.remove(tmp)
            except: pass

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def free_all_caches():
    try: bpy.ops.ptcache.free_bake_all()
    except Exception as e: print("[WARN] ptcache.free_bake_all() raised:", e)

def precompute_local_coms(objs, depsgraph):
    cache = {}
    print("[INFO] Precomputing local CoMs...")
    for obj in objs:
        obj_eval = obj.evaluated_get(depsgraph)
        mesh_eval = obj_eval.to_mesh()
        if mesh_eval is not None and len(mesh_eval.vertices) > 0:
            acc = Vector((0.0, 0.0, 0.0))
            for v in mesh_eval.vertices: acc += v.co
            local_com = acc / len(mesh_eval.vertices)
            cache[obj.name] = local_com
        else:
            cache[obj.name] = Vector((0.0, 0.0, 0.0))
        obj_eval.to_mesh_clear()
    return cache

def collect_centers_and_quats_for_frame(objs, depsgraph, com_cache):
    n = len(objs)
    pos = np.zeros((n, 3), dtype=np.float32)
    quat = np.zeros((n, 4), dtype=np.float32)
    
    for i, obj in enumerate(objs):
        obj_eval = obj.evaluated_get(depsgraph)
        local_com = com_cache.get(obj.name, Vector((0,0,0)))
        c = obj_eval.matrix_world @ local_com
        q = obj_eval.matrix_world.to_quaternion()
        
        pos[i, 0], pos[i, 1], pos[i, 2] = c.x, c.y, c.z
        quat[i, 0], quat[i, 1], quat[i, 2], quat[i, 3] = q.w, q.x, q.y, q.z
    return pos, quat

def quat_to_angvel(q_prev, q_curr, dt):
    if dt <= 0: return Vector((0,0,0))
    if q_prev.dot(q_curr) < 0.0:
        q_curr = Quaternion((-q_curr.w, -q_curr.x, -q_curr.y, -q_curr.z))
    dq = q_prev.conjugated() @ q_curr
    try: axis, angle = dq.to_axis_angle()
    except: axis, angle = Vector((0,0,1)), 0.0
    return axis * (angle / dt)

def prepare_dirs():
    ensure_dir(SAVE_DIR)
    build_path = os.path.join(SAVE_DIR, BUILD_NAME)
    os.makedirs(build_path, exist_ok=True)
    ensure_dir(os.path.join(build_path, "graphs"))
    ensure_dir(os.path.join(build_path, "metadata"))
    ensure_dir(os.path.join(build_path, "data"))
    return build_path

def get_objs_from_collection(coll_name):
    if coll_name not in bpy.data.collections: return []
    return [o for o in bpy.data.collections[coll_name].objects if o.type == 'MESH']

def build_constraint_map():
    cmap = {}
    for obj in bpy.data.objects:
        rbc = getattr(obj, 'rigid_body_constraint', None)
        if not rbc or not (rbc.object1 and rbc.object2): continue
        key = frozenset({rbc.object1.name, rbc.object2.name})
        cmap[key] = {
            'use_breaking': bool(getattr(rbc, 'use_breaking', False)),
            'breaking_threshold': float(getattr(rbc, 'breaking_threshold', 0.0)),
            'type': str(getattr(rbc, 'type', 'GENERIC')),
        }
    return cmap

def create_mesh_graph_for_group(objs, role, destructible, depsgraph, build_path, tag_name):
    graphs_dir = os.path.join(build_path, "graphs")
    h5_path = os.path.join(graphs_dir, f"graph_{tag_name}_mesh.h5")
    if os.path.exists(h5_path):
        try:
            with h5py.File(h5_path, "r") as f: return int(f.attrs.get("vertex_count", 0))
        except: pass

    edges = []
    vertex_offsets = {}
    vertex_map = []
    local_positions = []
    offset = 0
    obj_vertex_counts = {}
    
    for obj in objs:
        obj_eval = obj.evaluated_get(depsgraph)
        mesh = obj_eval.to_mesh()
        vcount = len(mesh.vertices) if mesh else 0
        obj_vertex_counts[obj.name] = vcount
        vertex_offsets[obj.name] = offset
        for i in range(vcount): vertex_map.append((obj.name, i))
        
        if mesh and vcount > 0:
            acc = Vector((0,0,0))
            for v in mesh.vertices: acc += v.co
            com = acc / vcount
            for v in mesh.vertices:
                c = v.co - com
                local_positions.append([c.x, c.y, c.z])
            for e in mesh.edges:
                edges.append([e.vertices[0]+offset, e.vertices[1]+offset])
        try: obj_eval.to_mesh_clear()
        except: pass
        offset += vcount

    # Write H5
    obj_dtype = np.dtype([("name", "S100"), ("vertex_offset", np.int32), ("vertex_count", np.int32), ("mass", np.float32), ("destructible", np.bool_), ("role", "S20")])
    obj_table = np.zeros((len(objs),), dtype=obj_dtype)
    for i, o in enumerate(objs):
        m = float(o.rigid_body.mass) if o.rigid_body else 0.0
        obj_table[i] = (o.name.encode(), vertex_offsets.get(o.name, 0), obj_vertex_counts.get(o.name, 0), m, destructible, role.encode())
    
    vm_dtype = np.dtype([("obj", "S100"), ("local_index", np.int32)])
    vm_data = np.array([(n.encode(), i) for n, i in vertex_map], dtype=vm_dtype)
    
    def w(p):
        with h5py.File(p, "w") as f:
            f.create_dataset("edges", data=np.array(edges, dtype=np.int64), compression="gzip")
            f.create_dataset("objects", data=obj_table)
            f.create_dataset("vertex_map", data=vm_data, compression="gzip")
            f.create_dataset("local_positions", data=np.array(local_positions, dtype=np.float32), compression="gzip")
            f.attrs["vertex_count"] = int(offset)
    atomic_write_h5(h5_path, w)
    return offset

def create_default_centers(build_path, objs, deps, cache):
    h5 = os.path.join(build_path, "graphs/default_centers.h5")
    if os.path.exists(h5): return
    
    pos, quat = collect_centers_and_quats_for_frame(objs, deps, cache)
    names = np.array([o.name.encode() for o in objs], dtype='S100')
    masses = np.array([o.rigid_body.mass if o.rigid_body else 0 for o in objs], dtype=np.float32)

    #radii = np.zeros(len(objs), dtype=np.float32) 
    
    def w(p):
        with h5py.File(p, 'w') as f:
            f.create_dataset('names', data=names, compression='gzip')
            f.create_dataset('positions', data=pos, compression='gzip')
            f.create_dataset('quaternions', data=quat, compression='gzip')
            f.create_dataset('masses', data=masses, compression='gzip')
            #f.create_dataset('radii', data=radii, compression='gzip') 
            #f.create_dataset('roles', data=np.array([b'unknown']*len(objs)), compression='gzip') 
            #f.create_dataset('destructible', data=np.zeros(len(objs), dtype=bool), compression='gzip')
    atomic_write_h5(h5, w)

def main():
    
    args = get_args()

    seeds_to_run = range(args.start_seed, args.start_seed + args.count)
    
    print(f"[{os.getpid()}] Worker started. Range: {args.start_seed} -> {args.start_seed + args.count - 1}")

    
    build_path = prepare_dirs()
    scene = bpy.context.scene
    
    fractured = get_objs_from_collection(FRACTURED_COLLECTION)
    projectile = get_objs_from_collection(PROJECTILE_COLLECTION)
    floor = get_objs_from_collection(FLOOR_COLLECTION)
    
    if not fractured or not projectile: raise RuntimeError("Missing objects")
    
    deps = bpy.context.evaluated_depsgraph_get()
    
    # Create graphs
    create_mesh_graph_for_group(fractured, "fractured", True, deps, build_path, "fractured")
    create_mesh_graph_for_group(projectile, "projectile", False, deps, build_path, "projectile")
    create_mesh_graph_for_group(floor, "floor", False, deps, build_path, "floor")
    
    all_objs = fractured + projectile
    local_com_cache = precompute_local_coms(all_objs, deps)
    
    # Default centers
    scene.frame_set(START_FRAME)
    create_default_centers(build_path, fractured + projectile, deps, local_com_cache)
    
    name_to_radius = {}
    graphs_dir = os.path.join(build_path, "graphs")
    for tag in ["fractured", "projectile"]:
        gh5 = os.path.join(graphs_dir, f"graph_{tag}_mesh.h5")
        if os.path.exists(gh5):
            with h5py.File(gh5, 'r') as f:
                ot = f['objects'][:]
                lp = f['local_positions'][:]
                for row in ot:
                    nm = row['name'].decode()
                    vo, vc = row['vertex_offset'], row['vertex_count']
                    rad = np.max(np.linalg.norm(lp[vo:vo+vc], axis=1)) if vc > 0 else 0.0
                    name_to_radius[nm] = rad
    
    dc_h5 = os.path.join(graphs_dir, "default_centers.h5")
    
    all_objs_names = [o.name for o in all_objs]
    name_to_idx = {n: i for i, n in enumerate(all_objs_names)}
    
    radii_np = np.array([name_to_radius.get(n, 0.0) for n in all_objs_names], dtype=np.float32)
    
    dc_h5 = os.path.join(graphs_dir, "default_centers.h5")
    max_retries = 50
    for attempt in range(max_retries):
        try:
            needs_update = False
            try:
                with h5py.File(dc_h5, 'r') as f:
                    if 'radii' not in f or 'roles' not in f:
                        needs_update = True
                    else:
                        existing_radii = f['radii'][:]
                        if np.max(existing_radii) == 0:
                            needs_update = True
            except OSError:
                needs_update = True 
            
            if not needs_update:
                break 

            with h5py.File(dc_h5, 'r+') as f:
                if 'radii' in f and 'roles' in f:
                    existing_radii = f['radii'][:]
                    if np.max(existing_radii) > 0:
                        break
                
                if 'radii' in f: del f['radii']
                f.create_dataset('radii', data=radii_np, compression='gzip')
                
                if 'roles' in f: del f['roles']
                
                roles_list = []
                for o in all_objs:
                    if o in fractured: roles_list.append(b"fractured")
                    elif o in projectile: roles_list.append(b"projectile")
                    else: roles_list.append(b"unknown")
                
                f.create_dataset('roles', data=np.array(roles_list, dtype='S20'), compression='gzip')
            
            # Успех
            break

        except OSError:
            time.sleep(random.uniform(0.1, 0.5)) 
            if attempt == max_retries - 1:
                print(f"[WARN] Could not update default_centers.h5 (locked) in seed {seed}")
    
    non_floor_radii = [radii_np[i] for i, o in enumerate(all_objs) if o not in floor]
    max_radius_global = np.max(non_floor_radii) if non_floor_radii else 1.0

    valid_samples_generated = 0
    current_seed_iterator = args.start_seed
    
    while valid_samples_generated < args.count:
        seed = current_seed_iterator
        
        current_seed_iterator += args.step

        #print(f"\n[RUN] seed = {seed}")
        #print(f"\n[TRY] Seed {seed} attempted (progress: {valid_samples_generated}/{args.count})") # норм вывод, но запутывает при большом кол-ве воркеров
        
        h5_out = os.path.join(build_path, "data", f"seed_{seed}.h5")
        if os.path.exists(h5_out):
            print(f"[SKIP] {h5_out} exists")
            valid_samples_generated += 1  
            continue
        
        random.seed(seed)
        free_all_caches()
        
        # засекаем время
        t_collect, t_bfs, t_graph, t_edges, t_append = 0.0, 0.0, 0.0, 0.0, 0.0
        
        # важнен порядок рандомайзера
        ang = random.random() * 2 * math.pi
        radius = BALL_START_RADIUS * (1.0 + random.uniform(-BALL_START_RADIUS_JITTER, BALL_START_RADIUS_JITTER))
        desired_speed = random.uniform(*BALL_SPEED_RANGE)
        
        base_disp = desired_speed / BASE_FPS
        substeps = max(1, int(math.ceil(base_disp / (radius * SAFETY_FACTOR))))
        FPS = BASE_FPS * substeps
        scene.render.fps = FPS
        dt = 1.0 / FPS
        
        F_START = START_FRAME
        HOLD = 1 * substeps
        MOVE = 3 * substeps
        SIM_FRAMES = Num_Sim_Frames + F_START
        REL_FRAME = F_START + HOLD + MOVE + 1
        First_Frame = START_FRAME * substeps + 1 * substeps #мб
        
        # rb active
        for o in fractured:
            if o.rigid_body: o.rigid_body.type = 'ACTIVE'
        
        scene.frame_set(START_FRAME)
        deps = bpy.context.evaluated_depsgraph_get()
        
        # проджектайл ставим
        frac_pos, _ = collect_centers_and_quats_for_frame(fractured, deps, local_com_cache)
        center = Vector(np.mean(frac_pos, axis=0))
        max_z = np.max(frac_pos[:, 2])
        start_z = max_z + BALL_HEIGHT_OFFSET
        
        start_pos = Vector((center.x + math.cos(ang)*radius, center.y + math.sin(ang)*radius, start_z))
        direction = (center - start_pos).normalized()
        
        actual_disp = min(desired_speed * (MOVE/FPS), max(0.0, (center-start_pos).length - MIN_RELEASE_DISTANCE))
        close_pos = start_pos + direction * actual_disp
        
        mp = projectile[0]
        mp.rigid_body.type = 'ACTIVE'
        mp.rigid_body.enabled = True
        
        # анимируем для начальной скорости
        if CLEAR_OLD_KEYFRAMES and mp.animation_data: mp.animation_data_clear()
        
        def kf(obj, attr, val, frame):
            setattr(obj, attr, val)
            obj.keyframe_insert(data_path=attr, frame=frame)
        def kf_loc(obj, vec, frame):
            if obj.parent: obj.location = obj.parent.matrix_world.inverted() @ vec
            else: obj.location = vec
            obj.keyframe_insert(data_path="location", frame=frame)
            
        kf_loc(mp, start_pos, F_START)
        kf_loc(mp, start_pos, F_START + HOLD)
        
        mp.rigid_body.kinematic = True
        mp.rigid_body.keyframe_insert("kinematic", frame=F_START)
        mp.rigid_body.keyframe_insert("kinematic", frame=F_START + MOVE + HOLD)
        
        kf_loc(mp, close_pos, F_START + MOVE + HOLD)
        kf_loc(mp, close_pos, REL_FRAME)
        
        mp.rigid_body.kinematic = False
        mp.rigid_body.keyframe_insert("kinematic", frame=REL_FRAME)
        
        if mp.animation_data and mp.animation_data.action:
            for fcurve in mp.animation_data.action.fcurves:
                for kf in fcurve.keyframe_points:
                    kf.interpolation = 'LINEAR'
        
        free_all_caches()
        scene.frame_set(F_START)
        
        deps = bpy.context.evaluated_depsgraph_get()
        
        active_candidates = projectile 
        passive_candidates = fractured 
        
        initial_objs_subset = fractured + projectile
        init_pos_subset, _ = collect_centers_and_quats_for_frame(initial_objs_subset, deps, local_com_cache)
        
        initial_pos_full = np.zeros((len(all_objs), 3), dtype=np.float32)
        for i, o in enumerate(initial_objs_subset):
            g_idx = name_to_idx[o.name]
            initial_pos_full[g_idx] = init_pos_subset[i]
            
        # Constraint'ы 
        c_map = build_constraint_map()
        constraint_edges = []
        constraint_attrs = [] 
        constraint_types = []
        initial_dists_dict = {}
        
        for key, props in c_map.items():
            n1, n2 = list(key)
            if n1 in name_to_idx and n2 in name_to_idx:
                i1, i2 = name_to_idx[n1], name_to_idx[n2]
                p1 = initial_pos_full[i1]
                p2 = initial_pos_full[i2]
                dist = np.linalg.norm(p1 - p2)
                initial_dists_dict[frozenset({i1, i2})] = dist
                
                constraint_edges.append([min(i1, i2), max(i1, i2)])
                constraint_attrs.append([1.0 if props['use_breaking'] else 0.0, props['breaking_threshold']])
                constraint_types.append(props['type'])

        # сохраняем пока constraints 
        gh5_c = os.path.join(build_path, "graphs/constraints.h5")
        if not os.path.exists(gh5_c):
            def write_constraints_fn(path):
                with h5py.File(path, 'w') as f:
                    f.create_dataset('edges', data=np.array(constraint_edges, dtype=np.int32))
                    f.create_dataset('thr', data=np.array([x[1] for x in constraint_attrs], dtype=np.float32))
                    f.create_dataset('use_breaking', data=np.array([bool(x[0]) for x in constraint_attrs], dtype=bool))
                    f.create_dataset('ctype', data=np.array([t.encode() for t in constraint_types], dtype='S20'))
            
            # Используем атомарную запись
            atomic_write_h5(gh5_c, write_constraints_fn)

        # Metadata
        meta = {
            "seed": seed,
            "gravity": list(scene.gravity),
            "fps": FPS,
            "sim_frames": SIM_FRAMES,
            "start_frame": START_FRAME,
            "hold_frames": HOLD,              
            "anim_move_frames": MOVE,         
            "release_frame": REL_FRAME,
            "desired_speed": desired_speed,
            "actual_disp": actual_disp,
            "center": [center.x, center.y, center.z],
            "start_pos": [start_pos.x, start_pos.y, start_pos.z],
            "close_pos": [close_pos.x, close_pos.y, close_pos.z], 
            "ball_start_radius": BALL_START_RADIUS,
            "ball_start_radius_jitter": BALL_START_RADIUS_JITTER,
            "ball_height_offset": BALL_HEIGHT_OFFSET,
            "min_release_distance": MIN_RELEASE_DISTANCE,
            "ball_speed_range": list(BALL_SPEED_RANGE),
            "knn_k": K_NEIGHBORS,
            "edges_undirected": MAKE_EDGES_UNDIRECTED,
            "expansion_hops": config.expansion_hops,
            "graphs": {
                "fractured_mesh": "graphs/graph_fractured_mesh.h5",
                "projectile_mesh": "graphs/graph_projectile_mesh.h5",
                "floor_mesh": "graphs/graph_floor_mesh.h5",
                "default_centers": "graphs/default_centers.h5",
            },
            "per_step_graphs": True
        }
        metadata_dir = os.path.join(build_path, "metadata")
        ensure_dir(metadata_dir) 
        with open(os.path.join(metadata_dir, f"metadata_seed_{seed}.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        #print(f"[INFO] Metadata saved for seed {seed}") # норм вывод, если нужно 

        broken_constraints = set() 
        
        activated_indices = set([name_to_idx[o.name] for o in active_candidates])
        remaining_indices = set([name_to_idx[o.name] for o in passive_candidates])
        
        prev_pos = None
        prev_quat = None
        
        data_pos, data_vel, data_quat, data_ang = [], [], [], []
        data_edges, data_edge_attr, data_edge_type = [], [], []
        data_edge_dists, data_edge_rel_quat = [], []
        data_obj_table = []
        
        constraint_adj = {}
        if config.expansion_hops > 0:
            for idx1, idx2 in constraint_edges:
                if idx1 not in constraint_adj: constraint_adj[idx1] = []
                if idx2 not in constraint_adj: constraint_adj[idx2] = []
                constraint_adj[idx1].append(idx2)
                constraint_adj[idx2].append(idx1)
        
        static_streak = 0
        
        for frame_idx in range(SIM_FRAMES):
            t_start = time.time()
            scene.frame_set(START_FRAME + frame_idx)
            deps = bpy.context.evaluated_depsgraph_get()
            
            t0 = time.time()
            curr_pos, curr_quat = collect_centers_and_quats_for_frame(all_objs, deps, local_com_cache)
            t_collect += time.time() - t0
            
            t0 = time.time()
            
            to_process = list(activated_indices)
            
            while True:
                if not to_process or not remaining_indices: break
                
                layer_np = np.array(to_process, dtype=np.int32)
                
                rem_list = list(remaining_indices)
                rem_indices_np = np.array(rem_list, dtype=np.int32)
                rem_pos_np = curr_pos[rem_indices_np]
                rem_radii_np = radii_np[rem_indices_np]
                
                new_ids = bfs_check_activation(
                    layer_np, curr_pos, initial_pos_full, radii_np,
                    rem_indices_np, rem_pos_np, rem_radii_np,
                    ACTIVATOR_THRESHOLD
                )
                
                if not new_ids: break
                
                activated_indices.update(new_ids)
                remaining_indices.difference_update(new_ids)
                to_process = new_ids 
            
            t_bfs += time.time() - t0
            
            t0 = time.time()
            
            active_list = list(activated_indices)
            active_indices_np = np.array(active_list, dtype=np.int32)
            
            # Target for search: Active + Passive (Remaining)
            target_list = active_list + list(remaining_indices)
            target_indices_np = np.array(target_list, dtype=np.int32)
            target_pos_np = curr_pos[target_indices_np]
            
            # Build target hash once
            th_ids, th_h, th_k, th_off = build_spatial_hash_jit(
                target_pos_np, SPATIAL_RADIUS, SPATIAL_TABLE_SIZE
            )
            
            active_radii = radii_np[active_indices_np]
            
            raw_edges, raw_dists = find_neighbors_jit(
                active_indices_np, active_radii,
                curr_pos, radii_np,
                th_ids, th_h, th_k, th_off, target_indices_np,
                SPATIAL_RADIUS, SPATIAL_TABLE_SIZE, SPATIAL_MAX_NEIGHBORS, max_radius_global
            )
            
            t_graph += time.time() - t0
            
            t0 = time.time()
            
            spatial_neighbors = set()
            for i in range(raw_edges.shape[0]):
                tgt = raw_edges[i, 1]
                if tgt not in activated_indices:
                    spatial_neighbors.add(tgt)
            
            deep_passives = set()
            if config.expansion_hops > 0:
                current_frontier = list(spatial_neighbors)
                
                visited_expansion = set(activated_indices) | spatial_neighbors
                
                # цикл по глубине, если нужно сделать граф глубже
                for _ in range(config.expansion_hops):
                    next_frontier = []
                    for node_idx in current_frontier:
                        # если у узла есть связи
                        if node_idx in constraint_adj:
                            for neighbor_idx in constraint_adj[node_idx]:
                                if neighbor_idx in visited_expansion:
                                    continue

                                pair_key = frozenset({node_idx, neighbor_idx})
                                if pair_key in broken_constraints:
                                    continue
                                
                                # добавляем
                                deep_passives.add(neighbor_idx)
                                visited_expansion.add(neighbor_idx)
                                next_frontier.append(neighbor_idx)
                    
                    # если на этом шаге никого нового не нашли, останавливаемся
                    if not next_frontier:
                        break
                    
                    # сдвигаем фронт
                    current_frontier = next_frontier
            
            final_nodes = activated_indices | spatial_neighbors | deep_passives

            final_edges_dict = {} 
            
            for i in range(raw_edges.shape[0]):
                u, v = raw_edges[i, 0], raw_edges[i, 1]
                if u == v: continue
                key = (min(u, v), max(u, v))
                final_edges_dict[key] = raw_dists[i]
            
            for k_idx, (idx1, idx2) in enumerate(constraint_edges):
                if idx1 in final_nodes and idx2 in final_nodes:
                    
                    if config.expansion_hops == 0:
                        is_active_interaction = (idx1 in activated_indices) or (idx2 in activated_indices)
                        if not is_active_interaction:
                            continue
                    
                    pair_key = frozenset({idx1, idx2})
                    is_broken = pair_key in broken_constraints
                    props = constraint_attrs[k_idx]
                    
                    if bool(props[0]) and is_broken: continue
                    
                    edge_key = (min(idx1, idx2), max(idx1, idx2))
                    
                    curr_dist = np.linalg.norm(curr_pos[idx1] - curr_pos[idx2])
                    initial_d = initial_dists_dict.get(pair_key, 0.0)
                    
                    if bool(props[0]) and (curr_dist - initial_d) > break_point:
                        broken_constraints.add(pair_key)
                    final_edges_dict[edge_key] = curr_dist
            
            if final_edges_dict:
                f_edges = np.array(list(final_edges_dict.keys()), dtype=np.int32)
                f_dists = np.array(list(final_edges_dict.values()), dtype=np.float32)
            else:
                f_edges = np.zeros((0,2), dtype=np.int32)
                f_dists = np.zeros((0,), dtype=np.float32)
                
            if MAKE_EDGES_UNDIRECTED and f_edges.shape[0] > 0:
                f_edges_inv = f_edges[:, ::-1]
                f_edges = np.stack((f_edges, f_edges_inv), axis=1).reshape(-1, 2)
                f_dists = np.stack((f_dists, f_dists), axis=1).reshape(-1)
            
            f_attr = np.zeros((f_edges.shape[0], 2), dtype=np.float32)
            f_type = np.zeros((f_edges.shape[0],), dtype='S20')
            
            c_lookup = {}
            for k_idx, (idx1, idx2) in enumerate(constraint_edges):
                c_lookup[(idx1, idx2)] = k_idx
                c_lookup[(idx2, idx1)] = k_idx
                
            for e_i in range(f_edges.shape[0]):
                u, v = f_edges[e_i, 0], f_edges[e_i, 1]
                c_idx = c_lookup.get((u, v))
                if c_idx is not None:
                    props = constraint_attrs[c_idx]
                    pk = frozenset({u, v})
                    if pk not in broken_constraints:
                        f_attr[e_i] = props
                        f_type[e_i] = constraint_types[c_idx].encode()
                    else:
                        f_attr[e_i] = [0.0, 0.0] 
                        f_type[e_i] = b''
            
            if f_edges.shape[0] > 0:
                qa = curr_quat[f_edges[:, 0]]
                qb = curr_quat[f_edges[:, 1]]
                qa_inv = qa.copy()
                qa_inv[:, 1:] *= -1
                
                # q_mult
                # w = w1w2 - x1x2 - y1y2 - z1z2
                w = qa_inv[:,0]*qb[:,0] - qa_inv[:,1]*qb[:,1] - qa_inv[:,2]*qb[:,2] - qa_inv[:,3]*qb[:,3]
                x = qa_inv[:,0]*qb[:,1] + qa_inv[:,1]*qb[:,0] + qa_inv[:,2]*qb[:,3] - qa_inv[:,3]*qb[:,2]
                y = qa_inv[:,0]*qb[:,2] - qa_inv[:,1]*qb[:,3] + qa_inv[:,2]*qb[:,0] + qa_inv[:,3]*qb[:,1]
                z = qa_inv[:,0]*qb[:,3] + qa_inv[:,1]*qb[:,2] - qa_inv[:,2]*qb[:,1] + qa_inv[:,3]*qb[:,0]
                
                rel_q = np.stack([w,x,y,z], axis=1)
                # Normalize
                n = np.linalg.norm(rel_q, axis=1, keepdims=True)
                rel_q /= (n + 1e-8)
            else:
                rel_q = np.zeros((0,4), dtype=np.float32)
                
            t_edges += time.time() - t0
            
            t0 = time.time()
            if frame_idx >= First_Frame: 
                
                if prev_pos is None:
                    vel = np.zeros_like(curr_pos)
                    avel = np.zeros((len(all_objs), 3), dtype=np.float32)
                else:
                    vel = (curr_pos - prev_pos) / dt
                    avel = np.zeros((len(all_objs), 3), dtype=np.float32)
                    for i in range(len(all_objs)):
                        qp = Quaternion(prev_quat[i])
                        qc = Quaternion(curr_quat[i])
                        av = quat_to_angvel(qp, qc, dt)
                        avel[i] = [av.x, av.y, av.z]
                
                curr_mean_vel = np.mean(np.linalg.norm(vel, axis=1))   # можно ещё использовать np.max в случае, когда 
                curr_mean_ang = np.mean(np.linalg.norm(avel, axis=1))  # размазываются скорости и слишком рано выходит симуляция
                
                is_static_frame = (curr_mean_vel < STOP_VEL_THRESHOLD) and (curr_mean_ang < STOP_ANG_THRESHOLD)
                
                if frame_idx > REL_FRAME and is_static_frame:
                    static_streak += 1
                else:
                    static_streak = 0 
                
                ot_active = np.full(len(all_objs), -1, dtype=np.int8)
                for idx in final_nodes:
                    if idx in activated_indices: ot_active[idx] = 1
                    else: ot_active[idx] = 0
                
                obj_table = np.zeros(len(all_objs), dtype=[("name", "S100"), ("active", np.int8)])
                for i, o in enumerate(all_objs):
                    obj_table[i] = (o.name.encode(), ot_active[i])
                    
                data_obj_table.append(obj_table)
                data_pos.append(curr_pos.copy())
                data_vel.append(vel)
                data_quat.append(curr_quat.copy())
                data_ang.append(avel)
                
                data_edges.append(f_edges)
                data_edge_attr.append(f_attr)
                data_edge_type.append(f_type)
                data_edge_dists.append(f_dists)
                data_edge_rel_quat.append(rel_q)

                if static_streak >= STOP_PATIENCE and frame_idx > MIN_SIM_FRAMES:
                    print(f"[INFO] Seed {seed} simulation settled at frame {frame_idx}. Early stopping.")
                    break
                
            t_append += time.time() - t0
            
            prev_pos = curr_pos.copy()
            prev_quat = curr_quat.copy()
            
            t_bfs, t_graph, t_edges = 0,0,0
        
        #print("-" * 40)
        #print(f"  время сида {seed}:")
        #print(f"  сбор данных сцены:         {t_collect:.4f}s")
        #print(f"  BFS активация:             {t_bfs:.4f}s")
        #print(f"  поиск по соседям:          {t_graph:.4f}s")
        #print(f"  граф:                      {t_edges:.4f}s")
        #print(f"  добавляем данные:          {t_append:.4f}s")
        #print("-" * 40)
        
        wall_indices = set()
        for o in fractured:
            if o.name in name_to_idx:
                wall_indices.add(name_to_idx[o.name])
        
        activated_wall_count = len(activated_indices.intersection(wall_indices))
        
        MIN_WALL_ACTIVATION = 1 
        
        if activated_wall_count < MIN_WALL_ACTIVATION:
            print(f"[REJECT] Seed {seed} skipped. Wall activation: {activated_wall_count}")
            del data_pos, data_vel, data_quat, data_edges 
            continue 
        
        # Write H5
        with h5py.File(h5_out, 'w') as f:
            frames = np.arange(F_START + START_FRAME, F_START + START_FRAME + len(data_pos))
            f.create_dataset('frames', data=frames)
            f.create_dataset('seed', data=np.array([seed]))
            
            for i in range(len(data_pos)):
                g = f.create_group(f"step_{i:04d}")
                go = g.create_group('objects')
                go.create_dataset('table', data=data_obj_table[i], compression='gzip')
                go.create_dataset('positions', data=data_pos[i], compression='gzip')
                go.create_dataset('velocities', data=data_vel[i], compression='gzip')
                go.create_dataset('rotations', data=data_quat[i], compression='gzip')
                go.create_dataset('ang_velocities', data=data_ang[i], compression='gzip')
                
                gg = g.create_group('graph')
                gg.create_dataset('edges', data=data_edges[i], compression='gzip')
                gg.create_dataset('edge_attr', data=data_edge_attr[i], compression='gzip')
                gg.create_dataset('constraint_type', data=data_edge_type[i], compression='gzip')
                gg.create_dataset('edge_dists', data=data_edge_dists[i], compression='gzip')
                gg.create_dataset('edge_rel_quat', data=data_edge_rel_quat[i], compression='gzip')
        
        print(f"[DONE] Seed {seed} saved.")
        
        valid_samples_generated += 1

if __name__ == '__main__':
    main()