import subprocess
import sys
import os
import math
import argparse
from concurrent.futures import ThreadPoolExecutor

import config

BASE_DIR = config.base_dir #os.path.dirname(os.path.abspath(__file__))

DATASET_DIR = config.dataset_dir #os.path.join(BASE_DIR, "dataset")
CHECKPOINTS_DIR = config.checkpoints_dir #os.path.join(BASE_DIR, "checkpoints")

BLENDER_EXE = config.blender_exe #r"D:\GP\Blender\blender.exe"

BLEND_FILE = config.blend_file #os.path.join(BASE_DIR, "test_of_radius_and_fps_changes.blend")
PYTHON_SCRIPT = config.python_script #os.path.join(BASE_DIR, "blender_run.py")

DEFAULT_START_SEED = config.default_start_seed #0
DEFAULT_COUNT = config.default_count #100     
DEFAULT_WORKERS = config.default_workers #2     
#DEFAULT_EXPANSION_HOPS = 1 

# Принудительно без окон 
FORCE_HEADLESS = False

# ==========================================

def run_worker(params):
    start_seed, count, step, use_gui = params
    
    cmd = [BLENDER_EXE]
    
    if not use_gui:
        cmd.append("-b")
        
    cmd.append(BLEND_FILE)
    
    cmd.extend(["-P", PYTHON_SCRIPT])
    
    cmd.extend([
        "--", 
        "--start_seed", str(start_seed),
        "--count", str(count),
        "--step", str(step),             
    ])
    
    print(f"[Launcher] Running seeds {start_seed} -> {start_seed + count - 1}")
    
    env = os.environ.copy()

    env["PYTHONPATH"] = BASE_DIR + os.pathsep + env.get("PYTHONPATH", "")
    
    try:
        # Запуск
        process = subprocess.Popen(cmd, env=env)
        process.wait()
        
        if process.returncode != 0:
            print(f"[ERROR] Worker {start_seed} crashed!")
            return False
        return True
            
    except Exception as e:
        print(f"[FAIL] Launch error: {e}")
        return False

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=DEFAULT_START_SEED)
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--server", action="store_true", default=FORCE_HEADLESS)
    args = parser.parse_args()

    use_gui = False
    if args.workers == 1 and not args.server:
        use_gui = True
        print(">>> Mode: GUI (Single Instance) - окно откроется")
    else:
        print(f">>> Mode: BATCH ({args.workers} workers) - фоновый режим")

    chunk_size = math.ceil(args.count / args.workers)
    tasks = []
    
    base_count = args.count // args.workers
    remainder = args.count % args.workers
    
    step = args.workers
    
    for i in range(args.workers):
        worker_target_count = base_count + (1 if i < remainder else 0)
        
        if worker_target_count > 0:
            worker_start_seed = args.start + i
            
            tasks.append((worker_start_seed, worker_target_count, step, use_gui))

    print(f">>> Launching {len(tasks)} tasks with Step={step}...")

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = executor.map(run_worker, tasks)
        
        try:
            for result in results:
                pass 
        except Exception as e:
            print(f"\n[CRITICAL ERROR] One of the workers failed: {e}")

    print(">>> Done.")

if __name__ == "__main__":
    main()