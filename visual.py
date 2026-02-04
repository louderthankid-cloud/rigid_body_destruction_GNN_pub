import os
import numpy as np
import h5py
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets
import pyqtgraph.opengl as gl
import torch
from torch_geometric.data import Data
import json
import traceback

from config import (device, dataset_dir, has_rel_quat, node_input_size, latent_size, hidden_size, num_message_passing_steps, output_size, edge_feat_size)
from utils import get_step_data  
from normalizer import FixedNormalizer
from GNN import PhysicsGNN
from physics_utils import compute_rel_quats

DEFAULT_DATASET_DIR = dataset_dir
POINT_SIZE = 4.0
GRAPH_NODE_SIZE = 8.0 
LINE_WIDTH = 1.2
GRID_SIZE = 20.0
DRAW_VERTEX_POINTS = False   
CHECKPOINT_DIR = 'checkpoints'
DEVICE = device

EXPORT_ROOT_DIR = "exported_model_seeds"
EXPORT_BUILD_NAME = "build_unsorted"

HIDE_INACTIVE_MESH = False 

def quat_to_rotmat(q):
    """
    q: array-like (w,x,y,z)
    returns 3x3 rotation matrix
    """
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = w*w + x*x + y*y + z*z
    if n == 0.0:
        return np.eye(3, dtype=np.float32)
    s = 1.0 / n
    w *= s; x *= s; y *= s; z *= s
    xx = x * x
    yy = y * y
    zz = z * z
    xy = x * y
    xz = x * z
    yz = y * z
    wx = w * x
    wy = w * y
    wz = w * z
    R = np.array([
        [1.0 - 2.0*(yy + zz),     2.0*(xy - wz),         2.0*(xz + wy)],
        [2.0*(xy + wz),           1.0 - 2.0*(xx + zz),   2.0*(yz - wx)],
        [2.0*(xz - wy),           2.0*(yz + wx),         1.0 - 2.0*(xx + yy)]
    ], dtype=np.float32)
    return R

class DatasetLoader:
    def __init__(self, dataset_dir: str):
        self.dataset_dir = dataset_dir

    def list_builds(self):
        if not os.path.isdir(self.dataset_dir): return []
        return sorted([d for d in os.listdir(self.dataset_dir) if os.path.isdir(os.path.join(self.dataset_dir, d))])

    def list_seeds(self, build_name: str):
        path = os.path.join(self.dataset_dir, build_name, "data")
        if not os.path.isdir(path): return []
        return sorted([f[:-3] for f in os.listdir(path) if f.startswith("seed_") and f.endswith(".h5")])

    def load_mesh_graph(self, build_name: str, tag_name: str):
        path = os.path.join(self.dataset_dir, build_name, "graphs", f"graph_{tag_name}_mesh.h5")
        if not os.path.isfile(path): return None
        try:
            with h5py.File(path, "r") as f:
                g = {"vertex_count": int(f.attrs.get("vertex_count", 0))}
                g["edges"] = f["edges"][:].astype(np.int64) if "edges" in f else np.zeros((0,2), dtype=np.int64)
                g["local_positions"] = f["local_positions"][:].astype(np.float32) if "local_positions" in f else None
                if "objects" in f:
                    obj_ds = f["objects"]
                    objs = []
                    for r in obj_ds[:]:
                        objs.append({
                            "name": r["name"].decode(),
                            "vertex_offset": int(r["vertex_offset"]),
                            "vertex_count": int(r["vertex_count"]),
                        })
                    g["objects"] = objs
                else:
                    g["objects"] = []
                return g
        except Exception:
            return None

    def get_unified_step(self, build_name, seed_basename, step_key):
        return get_step_data(build_name, seed_basename, step_key, base_dir=self.dataset_dir)

    def get_step_keys(self, build_name, seed_basename):
        p = os.path.join(self.dataset_dir, build_name, "data", f"{seed_basename}.h5")
        if not os.path.isfile(p): return []
        with h5py.File(p, "r") as f:
            return sorted([k for k in f.keys() if k.startswith('step_')])

    def load_default_names(self, build_name):
        path = os.path.join(self.dataset_dir, build_name, "graphs", "default_centers.h5")
        if not os.path.isfile(path): return []
        with h5py.File(path, "r") as f:
            return [n.decode() for n in f["names"][:]]

    def get_fps(self, build_name, seed_basename):
        json_name = f"metadata_{seed_basename}.json"
        path = os.path.join(self.dataset_dir, build_name, "metadata", json_name)
        if not os.path.isfile(path): 
            return 24.0 # Если метаданных нет, вернем 24
        try:
            with open(path, "r") as f:
                data = json.load(f)
                return float(data.get("fps", 24.0))
        except:
            return 24.0
    
class ViewerWindow(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Fracture GNN Viewer")
        self.resize(1300, 820)

        self.dataset_dir = DEFAULT_DATASET_DIR
        self.loader = DatasetLoader(self.dataset_dir)

        self.current_build = None
        self.current_seed = None
        self.step_keys = []
        self.frame_idx = 0

        self.g_fractured_mesh = None
        self.g_projectile_mesh = None
        self.global_names = [] 

        self.edge_items = {} 
        self.point_items = {} 
        self.center_scatter = None 

        self.graph_nodes = None
        self.graph_edges = None
        self.is_graph_mode = False # Флаг режима

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._next_frame)
        
        self.current_fps = 24.0  
        self.play_interval_ms = int(1000 / 24) #100

        self.rollout_timer = QtCore.QTimer(self)
        self.rollout_timer.timeout.connect(self._next_rollout_frame)
        self.rollout_play_interval_ms = int(1000 / 24) #100
        self.is_rollout_mode = False
        self.rollout_states = []
        self.rollout_idx = 0
        self.model = None
        self.normalizer = None
        
        self.pj_norm_trajectory = [] 
        self.pj_indices = np.array([])
        self.initial_raw_dists = None

        self._load_model_and_normalizer()
        self._build_ui()
        self._refresh_builds()

    def _load_model_and_normalizer(self):
        try:
            
            model = PhysicsGNN(
                node_input_size=node_input_size,
                latent_size=latent_size,
                hidden_size=hidden_size,
                num_message_passing_steps=num_message_passing_steps,
                output_size=output_size,
                edge_feat_size=edge_feat_size
            ).to(device)
            
            model_path = os.path.join(CHECKPOINT_DIR, 'physics_model_best.pth')
            if os.path.exists(model_path):
                checkpoint = torch.load(model_path, map_location=DEVICE)
                self.model = model.to(DEVICE) 
                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.model.eval()
                print(f"Model loaded from {model_path}")
            else:
                print(f"Model not found: {model_path}")

            normalizer_path = os.path.join(CHECKPOINT_DIR, 'normalizer.pth')
            if os.path.exists(normalizer_path):
                checkpoint = torch.load(normalizer_path, map_location=DEVICE)
                self.normalizer = FixedNormalizer({}, device=DEVICE)
                self.normalizer.load_state_dict(checkpoint['normalizer_state_dict'])
                print(f"Normalizer loaded from {normalizer_path}")
            else:
                print("Normalizer not found")
        except Exception as e:
            print(f"Error loading model/norm: {e}")
            traceback.print_exc()
    
    def _on_export_clicked(self):
        target_step = 100 
        
        if self.current_seed:
            seed_base = self.current_seed.replace('.h5', '')
            filename = f"{seed_base}.h5"
        else:
            filename = "rollout_best_model.h5"

        export_path = os.path.join(os.getcwd(), EXPORT_ROOT_DIR, EXPORT_BUILD_NAME, "data")
        
        os.makedirs(export_path, exist_ok=True)
        
        full_path = os.path.join(export_path, filename)

        if self.current_build and self.current_seed:
            self.save_rollout(limit_step=target_step, output_filename=full_path)
            
            QtWidgets.QMessageBox.information(
                self, 
                "Export Successful", 
                f"File saved to:\n{full_path}\n\n"
                f"IMPORTANT: To view this, copy the 'graphs' folder from '{self.current_build}' "
                f"to '{os.path.join(EXPORT_ROOT_DIR, EXPORT_BUILD_NAME)}'!"
            )
        else:
            QtWidgets.QMessageBox.warning(self, "Export", "Please select Build and Seed first.")

    def save_rollout(self, limit_step, output_filename):
        if not self.step_keys or not self.model or not self.normalizer:
            print("Error: Model, Normalizer or Data not loaded.")
            return

        print(f"--- Starting Export to {output_filename} ---")
        
        self._init_rollout()
        
        names_encoded = [n.encode('utf-8') for n in self.global_names]
        num_objects = len(names_encoded)
        
        obj_dtype = np.dtype([
            ("name", "S100"),
            ("active", np.int8),
        ])

        try:
            seed_val = int(self.current_seed.split('_')[1].replace('.h5',''))
        except:
            seed_val = 0

        with h5py.File(output_filename, 'w') as f:
            f.create_dataset('seed', data=np.array([seed_val], dtype=int))
            frames = np.arange(limit_step, dtype=int) 
            f.create_dataset('frames', data=frames)

            for i in range(limit_step):
                curr_state = self.rollout_states[-1]
                
                if self.chk_force_gt.isChecked() and self.pj_indices.size > 0:
                    traj_idx = min(i, len(self.pj_norm_trajectory)-1)
                    pj_state_gt = self.pj_norm_trajectory[traj_idx]
                    if pj_state_gt is not None:
                         curr_state.x[self.pj_indices] = pj_state_gt

                x_norm = curr_state.x
                pos_raw_torch = self.normalizer.denormalize('pos', x_norm[:, 0:3])
                vel_raw_torch = self.normalizer.denormalize('vel', x_norm[:, 3:6])
                rot_raw_torch = self.normalizer.denormalize('rot', x_norm[:, 6:10])
                ang_raw_torch = self.normalizer.denormalize('ang_vel', x_norm[:, 10:13])
                active_raw_torch = x_norm[:, 14]

                pos_np = pos_raw_torch.detach().cpu().numpy()
                vel_np = vel_raw_torch.detach().cpu().numpy()
                rot_np = rot_raw_torch.detach().cpu().numpy()
                ang_np = ang_raw_torch.detach().cpu().numpy()
                
                step_grp = f.create_group(f"step_{i:04d}")
                
                obj_grp = step_grp.create_group('objects')
                
                obj_table = np.zeros((num_objects,), dtype=obj_dtype)
                obj_table["name"] = names_encoded
                
                act_vals = active_raw_torch.detach().cpu().numpy().flatten()
                
                final_active_int = np.full_like(act_vals, -1, dtype=np.int8)

                mask_passive = (act_vals > -0.1) & (act_vals <= 0.5)
                final_active_int[mask_passive] = 0
                
                mask_active = (act_vals > 0.5)
                final_active_int[mask_active] = 1
                
                obj_table["active"] = final_active_int
                
                obj_grp.create_dataset('table', data=obj_table, compression='gzip')
                obj_grp.create_dataset('positions', data=pos_np, compression='gzip')
                obj_grp.create_dataset('velocities', data=vel_np, compression='gzip')
                obj_grp.create_dataset('rotations', data=rot_np, compression='gzip')
                obj_grp.create_dataset('ang_velocities', data=ang_np, compression='gzip')

                graph_grp = step_grp.create_group('graph')
                
                edge_index = curr_state.edge_index 
                num_edges = edge_index.shape[1] if edge_index.numel() > 0 else 0

                if num_edges > 0:
                    row, col = edge_index
                    diff = pos_raw_torch[row] - pos_raw_torch[col]
                    dists_torch = torch.norm(diff, dim=-1) # [E]
                    
                    rel_quat_torch = compute_rel_quats(rot_raw_torch, edge_index) # [E, 4]

                    edges_np = edge_index.T.detach().cpu().numpy().astype(np.int64) # [E, 2]
                    dists_np = dists_torch.detach().cpu().numpy()
                    rel_quat_np = rel_quat_torch.detach().cpu().numpy()
                    edge_attr_np = curr_state.edge_attr.detach().cpu().numpy() 
                else:
                    edges_np = np.zeros((0, 2), dtype=np.int64)
                    dists_np = np.zeros((0,), dtype=np.float32)
                    rel_quat_np = np.zeros((0, 4), dtype=np.float32)
                    edge_attr_np = np.zeros((0, 3), dtype=np.float32) 

                constraint_type = np.array([b''] * num_edges, dtype='S20')

                graph_grp.create_dataset('edges', data=edges_np, compression='gzip')
                graph_grp.create_dataset('edge_attr', data=edge_attr_np, compression='gzip')
                graph_grp.create_dataset('constraint_type', data=constraint_type, compression='gzip')
                graph_grp.create_dataset('edge_dists', data=dists_np, compression='gzip')
                graph_grp.create_dataset('edge_rel_quat', data=rel_quat_np, compression='gzip')

                if i % 10 == 0:
                    print(f"Saved step {i}/{limit_step}")

                if i < limit_step - 1:
                    with torch.no_grad():
                        next_state, _ = self.model.step(curr_state, curr_state.dt, self.normalizer)
                    self.rollout_states.append(next_state)
        
        print(f"--- Export Finished. Saved to {output_filename} ---")
    
    def _build_ui(self):
        lay = QtWidgets.QVBoxLayout(self)
        top = QtWidgets.QHBoxLayout()
        lay.addLayout(top)

        self.dir_edit = QtWidgets.QLineEdit(self.dataset_dir)
        top.addWidget(self.dir_edit)
        btn_browse = QtWidgets.QPushButton("Browse")
        btn_browse.clicked.connect(self._browse_dir)
        top.addWidget(btn_browse)

        self.build_combo = QtWidgets.QComboBox()
        self.build_combo.currentTextChanged.connect(self._on_build_changed)
        top.addWidget(QtWidgets.QLabel("Build:"))
        top.addWidget(self.build_combo)

        self.seed_combo = QtWidgets.QComboBox()
        self.seed_combo.currentTextChanged.connect(self._on_seed_changed)
        top.addWidget(QtWidgets.QLabel("Seed:"))
        top.addWidget(self.seed_combo)

        self.glw = gl.GLViewWidget()
        self.glw.opts["distance"] = 25
        lay.addWidget(self.glw, 1)
        
        grid = gl.GLGridItem()
        grid.setSize(GRID_SIZE, GRID_SIZE)
        self.glw.addItem(grid)
        
        self.velocity_lines = gl.GLLinePlotItem(mode='lines', width=2.0)
        self.glw.addItem(self.velocity_lines)
        self.velocity_lines.setVisible(False)
        
        # Переключатель режима
        self.btn_view_mode = QtWidgets.QPushButton("Switch to Graph View")
        self.btn_view_mode.setCheckable(True)
        self.btn_view_mode.clicked.connect(self._toggle_view_mode)
        top.addWidget(self.btn_view_mode)

        self.chk_draw_points = QtWidgets.QCheckBox("Mesh Vertices")
        self.chk_draw_points.setChecked(DRAW_VERTEX_POINTS)
        top.addWidget(self.chk_draw_points)
        top.addStretch()

        self.chk_vel = QtWidgets.QCheckBox("Show Velocities")
        self.chk_vel.setChecked(False)
        self.chk_vel.toggled.connect(self._on_points_toggled) 
        top.addWidget(self.chk_vel)
        
        self.chk_fixed_fps = QtWidgets.QCheckBox("Fixed 24 FPS")
        self.chk_fixed_fps.setChecked(True) 
        self.chk_fixed_fps.toggled.connect(self._update_timer_interval)
        top.addWidget(self.chk_fixed_fps)
        
        # Элементы для Mesh режима
        self.center_scatter = gl.GLScatterPlotItem(size=POINT_SIZE)
        self.glw.addItem(self.center_scatter)

        self.graph_nodes = gl.GLScatterPlotItem(size=GRAPH_NODE_SIZE, pxMode=True)
        self.graph_nodes.setGLOptions('opaque')  
        self.graph_nodes.setVisible(False)
        self.glw.addItem(self.graph_nodes)
        
        self.graph_edges = gl.GLLinePlotItem(mode='lines', width=LINE_WIDTH, color=(1, 1, 1, 0.6))
        self.graph_edges.setVisible(False)
        self.glw.addItem(self.graph_edges)

        bot = QtWidgets.QHBoxLayout()
        lay.addLayout(bot)
        self.btn_play = QtWidgets.QPushButton("Play GT")
        self.btn_play.clicked.connect(self._toggle_play)
        bot.addWidget(self.btn_play)
        
        self.btn_rollout = QtWidgets.QPushButton("Rollout")
        self.btn_rollout.clicked.connect(self._toggle_rollout)
        bot.addWidget(self.btn_rollout)

        self.btn_export = QtWidgets.QPushButton("Export H5")
        self.btn_export.clicked.connect(self._on_export_clicked)
        bot.addWidget(self.btn_export)
        
        self.chk_force_gt = QtWidgets.QCheckBox("Force GT Projectile")
        self.chk_force_gt.setChecked(True) 
        bot.addWidget(self.chk_force_gt)
        
        self.frame_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.frame_slider.valueChanged.connect(self._on_slider_changed)
        lay.addWidget(self.frame_slider)
        self.status = QtWidgets.QLabel("Ready")
        lay.addWidget(self.status)

    def _browse_dir(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Dir", self.dataset_dir)
        if d:
            self.dataset_dir = d
            self.dir_edit.setText(d)
            self.loader = DatasetLoader(d)
            self._refresh_builds()

    def _refresh_builds(self):
        self.build_combo.clear()
        bs = self.loader.list_builds()
        self.build_combo.addItems(bs)

    def _on_build_changed(self, txt):
        self.current_build = txt
        self.g_fractured_mesh = self.loader.load_mesh_graph(txt, "fractured")
        self.g_projectile_mesh = self.loader.load_mesh_graph(txt, "projectile")
        self.global_names = self.loader.load_default_names(txt)
        
        seeds = self.loader.list_seeds(txt)
        self.seed_combo.clear()
        self.seed_combo.addItems(seeds)

    def _on_seed_changed(self, txt):
        self.current_seed = txt
        self.step_keys = self.loader.get_step_keys(self.current_build, txt)
        
        seed_base = txt.replace('.h5', '')
        self.current_fps = self.loader.get_fps(self.current_build, seed_base)
        self._update_timer_interval()
        
        self.frame_slider.setMaximum(max(0, len(self.step_keys)-1))
        self.frame_idx = 0
        self._update_scene()

    def _on_slider_changed(self, val):
        self.frame_idx = val
        if not self.is_rollout_mode:
            self._update_scene()

    def _toggle_view_mode(self):
        self.is_graph_mode = self.btn_view_mode.isChecked()
        self.btn_view_mode.setText("Switch to Mesh View" if self.is_graph_mode else "Switch to Graph View")
        self.chk_draw_points.setEnabled(not self.is_graph_mode)
        
        # Переключаем видимость
        self.graph_nodes.setVisible(self.is_graph_mode)
        self.graph_edges.setVisible(self.is_graph_mode)
        
        # Скрываем/показываем mesh элементы
        mesh_visible = not self.is_graph_mode
        self.center_scatter.setVisible(mesh_visible)
        for item in self.edge_items.values(): item.setVisible(mesh_visible)
        for item in self.point_items.values(): item.setVisible(mesh_visible)

        # Обновляем сцену, чтобы перерисовать текущий кадр в новом режиме
        if self.is_rollout_mode:
            self._draw_rollout_current()
        else:
            self._update_scene()

    def _update_timer_interval(self):
        if self.chk_fixed_fps.isChecked():
            fps = 24.0
        else:
            fps = self.current_fps if self.current_fps else 24.0
        
        self.play_interval_ms = int(1000.0 / fps)
        
        if self.timer.isActive():
            self.timer.setInterval(self.play_interval_ms)
    
    def _update_velocity_lines(self, pos, vel):
        if not self.chk_vel.isChecked() or pos is None or vel is None:
            self.velocity_lines.setVisible(False)
            return

        scale = 0.2
        max_speed_vis = 50.0 

        ends = pos + vel * scale

        N = pos.shape[0]
        pts = np.empty((N * 2, 3), dtype=np.float32)
        pts[0::2] = pos
        pts[1::2] = ends

        speeds = np.linalg.norm(vel, axis=1)
        ratio = np.clip(speeds / max_speed_vis, 0.0, 1.0)
        
        colors = np.zeros((N, 4), dtype=np.float32)
        colors[:, 0] = ratio           # Red
        colors[:, 1] = 0.2             # Green 
        colors[:, 2] = 1.0 - ratio     # Blue
        colors[:, 3] = 1.0             # Alpha

        final_colors = np.repeat(colors, 2, axis=0)

        self.velocity_lines.setData(pos=pts, color=final_colors)
        self.velocity_lines.setVisible(True)
    
    def _toggle_play(self):
        if self.timer.isActive(): self.timer.stop()
        else: self.timer.start(self.play_interval_ms)

    def _next_frame(self):
        self.frame_idx = (self.frame_idx + 1) % len(self.step_keys)
        self.frame_slider.setValue(self.frame_idx)
        self._update_scene()

    def _draw_state(self, pos_all, rot_all, active_all, edges=None, vel_all=None):
        """
        Универсальная функция отрисовки.
        Если is_graph_mode=True -> рисуем сферы и связи.
        Если is_graph_mode=False -> рисуем меши.
        """
        self._update_velocity_lines(pos_all, vel_all)
        
        if self.is_graph_mode:
            self._draw_graph_mode(pos_all, active_all, edges)
        else:
            self._draw_mesh_mode(pos_all, rot_all, active_all)

    def _draw_graph_mode(self, pos, active, edges):
        N = pos.shape[0]
        
        colors = np.zeros((N, 4), dtype=np.float32)
        
        colors[:] = (0.0, 0.2, 1.0, 1.0) 
        
        mask_passive = (active > -0.1) & (active < 0.5)
        colors[mask_passive] = (0.0, 1.0, 0.0, 1.0)
        
        mask_active = (active > 0.5)
        colors[mask_active] = (1.0, 0.0, 0.0, 1.0)
        
        self.graph_nodes.setData(pos=pos, color=colors, size=GRAPH_NODE_SIZE, pxMode=True)
        self.graph_nodes.setVisible(True)

        if edges is not None and edges.size > 0:
            if edges.shape[0] == 2 and edges.shape[1] > 2: 
                edges = edges.T
            
            p1 = pos[edges[:, 0]]
            p2 = pos[edges[:, 1]]
            
            lines = np.empty((p1.shape[0] * 2, 3), dtype=np.float32)
            lines[0::2] = p1
            lines[1::2] = p2
            
            self.graph_edges.setData(pos=lines, color=(1, 1, 1, 0.5), width=LINE_WIDTH)
            self.graph_edges.setVisible(True)
        else:
            self.graph_edges.setVisible(False)

    def _draw_mesh_mode(self, pos_all, rot_all, active_all):
        if not self.global_names: return
        name_to_idx = {name: i for i, name in enumerate(self.global_names)}

        self._draw_group("fractured", self.g_fractured_mesh, pos_all, rot_all, active_all, name_to_idx, color=(0.9, 0.9, 0.9, 1.0))
        self._draw_group("projectile", self.g_projectile_mesh, pos_all, rot_all, active_all, name_to_idx, color=(1.0, 0.3, 0.3, 1.0))

        if active_all is not None and HIDE_INACTIVE_MESH:
            mask = active_all > -0.1
            self.center_scatter.setData(pos=pos_all[mask], color=(0.5,1,0.5,0.5))
        else:
            self.center_scatter.setData(pos=pos_all, color=(0.5,1,0.5,0.5))

    def _draw_group(self, tag, g_mesh, pos_all, rot_all, active_all, name_to_idx, color):
        if g_mesh is None: return
        
        if self.is_graph_mode: return 

        local_verts = g_mesh["local_positions"]
        edges = g_mesh["edges"]
        objects = g_mesh["objects"]
        
        total_verts = g_mesh["vertex_count"]
        world_verts = np.zeros((total_verts, 3), dtype=np.float32)

        for obj in objects:
            name = obj["name"]
            if name not in name_to_idx: continue
            
            idx = name_to_idx[name]
            
            if HIDE_INACTIVE_MESH and active_all is not None:
                if active_all[idx] < -0.1:
                    off = obj["vertex_offset"]
                    cnt = obj["vertex_count"]
                    world_verts[off:off+cnt] = np.nan
                    continue

            p = pos_all[idx]
            r = rot_all[idx]
            
            off = obj["vertex_offset"]
            cnt = obj["vertex_count"]
            
            R = quat_to_rotmat(r)
            v_loc = local_verts[off:off+cnt]
            v_world = v_loc @ R.T + p
            world_verts[off:off+cnt] = v_world

        new_edge_item = None
        if edges.size > 0:
            v1 = world_verts[edges[:,0]]
            v2 = world_verts[edges[:,1]]
            valid_mask = np.isfinite(v1[:,0]) & np.isfinite(v2[:,0])
            
            if np.any(valid_mask):
                v1 = v1[valid_mask]
                v2 = v2[valid_mask]
                lines = np.empty((v1.shape[0]*2, 3), dtype=np.float32)
                lines[0::2] = v1
                lines[1::2] = v2
                new_edge_item = gl.GLLinePlotItem(pos=lines, mode='lines', color=color, width=LINE_WIDTH, antialias=True)

        if tag in self.edge_items: self.glw.removeItem(self.edge_items[tag])
        if new_edge_item:
            self.glw.addItem(new_edge_item)
            self.edge_items[tag] = new_edge_item
            new_edge_item.setVisible(not self.is_graph_mode) 

        if self.chk_draw_points.isChecked() and not self.is_graph_mode:
            valid_verts = world_verts[np.isfinite(world_verts[:,0])]
            if valid_verts.size > 0:
                new_point_item = gl.GLScatterPlotItem(pos=valid_verts, size=POINT_SIZE, color=color)
                if tag in self.point_items: self.glw.removeItem(self.point_items[tag])
                self.glw.addItem(new_point_item)
                self.point_items[tag] = new_point_item
                new_point_item.setVisible(not self.is_graph_mode)
        else:
            if tag in self.point_items:
                self.glw.removeItem(self.point_items[tag])
                del self.point_items[tag]

    def _on_points_toggled(self):
        if self.is_rollout_mode:
            self._draw_rollout_current()
        else:
            self._update_scene()
    
    def _update_scene(self):
        """Отрисовка текущего кадра из Ground Truth"""
        if not self.step_keys: return
        step_key = self.step_keys[self.frame_idx]
        data = self.loader.get_unified_step(self.current_build, self.current_seed, step_key)
        
        full_x = data['x']
        pos = full_x[:, 0:3]
        vel = full_x[:, 3:6]
        rot = full_x[:, 6:10]
        active = full_x[:, 14] 
        edges = data['edges'] 

        self._draw_state(pos, rot, active, edges, vel_all=vel)
        self.status.setText(f"GT Frame: {self.frame_idx}")

    def _toggle_rollout(self):
        if self.rollout_timer.isActive():
            self.rollout_timer.stop()
            self.is_rollout_mode = False
            self.btn_rollout.setText("Rollout")
            self._update_scene()
        else:
            if not self.step_keys or not self.model or not self.normalizer: return
            self._init_rollout()
            self.is_rollout_mode = True
            self.rollout_timer.start(self.rollout_play_interval_ms)
            self.btn_rollout.setText("Stop")

    def _init_rollout(self):
        self.rollout_states = []
        self.rollout_idx = 0
        first_key = self.step_keys[0]
        step_data = self.loader.get_unified_step(self.current_build, self.current_seed, first_key)
        initial_graph = self._create_input_graph(step_data)
        self.initial_raw_dists = None 
        self.rollout_states.append(initial_graph)
        
        self.pj_norm_trajectory = []
        roles = step_data['roles'] 
        self.pj_indices = np.where(roles == 1)[0]
        
        for k in self.step_keys:
            sd = self.loader.get_unified_step(self.current_build, self.current_seed, k)
            x_raw = torch.tensor(sd['x'], device=DEVICE, dtype=torch.float32)
            if len(self.pj_indices) > 0:
                pj_slice = x_raw[self.pj_indices]
                pos_n = self.normalizer.normalize('pos', pj_slice[:, 0:3])
                vel_n = self.normalizer.normalize('vel', pj_slice[:, 3:6])
                rot_n = self.normalizer.normalize('rot', pj_slice[:, 6:10])
                ang_n = self.normalizer.normalize('ang_vel', pj_slice[:, 10:13])
                mass_n = self.normalizer.normalize('mass', pj_slice[:, 13:14])
                act_n = pj_slice[:, 14:15]
                pj_state = torch.cat([pos_n, vel_n, rot_n, ang_n, mass_n, act_n], dim=-1)
                self.pj_norm_trajectory.append(pj_state)
            else:
                self.pj_norm_trajectory.append(None)

    def _create_input_graph(self, step_data):
        from config import has_rel_quat
        from physics_utils import compute_rel_quats

        x_raw_np = step_data['x'].copy()
        
        x_raw = torch.tensor(x_raw_np, device=DEVICE, dtype=torch.float32)
        
        pos = self.normalizer.normalize('pos', x_raw[:, 0:3])
        vel = self.normalizer.normalize('vel', x_raw[:, 3:6])
        rot = self.normalizer.normalize('rot', x_raw[:, 6:10])
        ang = self.normalizer.normalize('ang_vel', x_raw[:, 10:13])
        mass = self.normalizer.normalize('mass', x_raw[:, 13:14])
        active = x_raw[:, 14:15]
        
        x_in = torch.cat([pos, vel, rot, ang, mass, active], dim=-1)
        edges = torch.tensor(step_data['edges'].T, device=DEVICE, dtype=torch.long)
        
        dists = torch.tensor(step_data['edge_dists'], device=DEVICE, dtype=torch.float32).unsqueeze(-1)
        brk = torch.tensor(step_data['edge_use_breaking'], device=DEVICE, dtype=torch.float32).unsqueeze(-1)
        thr = torch.tensor(step_data['edge_threshold'], device=DEVICE, dtype=torch.float32).unsqueeze(-1)
        
        dists_n = self.normalizer.normalize('edge_dynamic', dists)
        thr_n = self.normalizer.normalize('edge_threshold', thr, mask=brk)
        
        row, col = edges
        rel_vel = vel[row] - vel[col]
        
        edge_attr_list = [dists_n, thr_n, brk, rel_vel]
        
        #edge_attr_list = [dists_n, thr_n, brk]
        
        num_nodes = x_in.shape[0]
        
        if has_rel_quat:
            if edges.numel() > 0:
                rot_raw = x_raw[:, 6:10]
                rq = compute_rel_quats(rot_raw, edges)
            else:
                rq = torch.zeros((0, 4), device=DEVICE, dtype=torch.float32)
            rq_n = self.normalizer.normalize('edge_rel_quat', rq)
            edge_attr_list.append(rq_n)
            
        edge_attr = torch.cat(edge_attr_list, dim=-1)
        
        g = Data(x=x_in, edge_index=edges, edge_attr=edge_attr)
        dt_val = float(step_data['dt'])
        g.dt = torch.full((num_nodes, 1), dt_val, dtype=torch.float32, device=DEVICE)
        g.radii = torch.tensor(step_data['radii'], device=DEVICE)
        g.initial_pos = torch.tensor(step_data['initial_pos'], device=DEVICE)
        g.roles = torch.tensor(step_data['roles'], device=DEVICE, dtype=torch.long)
        g.constraint_edge_index = torch.tensor(step_data['constraint_edges'].T, device=DEVICE, dtype=torch.long)
        g.constraint_thr = torch.tensor(step_data['constraint_thr'], device=DEVICE).unsqueeze(-1)
        g.constraint_use_breaking = torch.tensor(step_data['constraint_use_breaking'], device=DEVICE, dtype=torch.float32).unsqueeze(-1)
        g.initial_constraint_dists = torch.tensor(step_data['initial_constraint_dists'], device=DEVICE).unsqueeze(-1)
        
        return g

    def _next_rollout_frame(self):
        if not self.rollout_states: return
        curr_state = self.rollout_states[-1]
        
        if self.chk_force_gt.isChecked() and self.pj_indices.size > 0:
            idx = min(self.rollout_idx, len(self.pj_norm_trajectory)-1)
            pj_state_gt = self.pj_norm_trajectory[idx]
            if pj_state_gt is not None:
                curr_state.x[self.pj_indices] = pj_state_gt

        try:
            next_state, _ = self.model.step(curr_state, curr_state.dt, self.normalizer)
            
            num_edges = next_state.edge_index.shape[1]
            active_count = (next_state.x[:, 14] > 0.5).sum().item()
            #print(f"[Rollout Frame {self.rollout_idx + 1}] Edges count: {num_edges}, Active count: {active_count}")
            
            self.rollout_states.append(next_state)
            self.rollout_idx += 1
            
            self._draw_rollout_current()
            
            if self.rollout_idx >= len(self.step_keys) - 1:
                self._toggle_rollout()
        except Exception as e:
            print("Rollout Error:", e)
            traceback.print_exc()
            self._toggle_rollout()

    def _draw_rollout_current(self):
        if not self.rollout_states: return
        state = self.rollout_states[-1]
        
        x_norm = state.x
        pos_n = x_norm[:, 0:3]
        vel_n = x_norm[:, 3:6]
        rot_n = x_norm[:, 6:10]
        active_n = x_norm[:, 14]
        
        pos_raw = self.normalizer.denormalize('pos', pos_n).detach().cpu().numpy()
        vel_raw = self.normalizer.denormalize('vel', vel_n).detach().cpu().numpy()
        rot_raw = self.normalizer.denormalize('rot', rot_n).detach().cpu().numpy()
        active_raw = active_n.detach().cpu().numpy()
        
        # Достаем ребра для отрисовки
        edges_raw = state.edge_index.T.cpu().numpy()

        self._draw_state(pos_raw, rot_raw, active_raw, edges_raw, vel_raw)
        
        num_edges = edges_raw.shape[0]
        active_count = (active_raw > 0.5).sum()
        self.status.setText(f"Rollout Frame: {self.rollout_idx} | Edges: {num_edges} | Active: {active_count}")

def run_visual():
    app = QtWidgets.QApplication([])
    w = ViewerWindow()
    w.show()
    app.exec_()

if __name__ == "__main__":
    run_visual()