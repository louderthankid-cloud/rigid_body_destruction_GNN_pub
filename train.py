import os
import time
import gc
from tqdm import tqdm
import torch
import random
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch_geometric.data import Data
import hashlib
import json
import sys
import traceback

from config import (
    device, batch_size, num_epochs, logger, sequence_length, learning_rate, generator_seed,
    data_dirs, transform_types, use_normalize, patience, scaler_patience, loss_mode,
    single_weight, rollout_weight, rollout_pos_weight, rollout_vel_weight, rollout_rot_weight, rollout_ang_weight,
    dataset_dir, build_dirs, save_interval_hours, val_interval_steps, curriculum_stages,
    val_target_build_id, val_target_seed_id, cache_path, effective_batch, rollout_seq_len, use_rollout,
    node_input_size, latent_size, hidden_size, num_message_passing_steps, output_size, edge_feat_size
)

from dataset import SimulationDataset
from utils import (
    augment_data, custom_collate, combined_acc_loss,
    get_num_steps, get_step_data, load_static_data, is_valid_data, is_dynamic_step,
    compute_physics_loss, get_steps_per_seed, run_validation,
    seed_worker, find_resume_checkpoint, filter_indices_by_stage, SmartProgress
)
from normalizer import FixedNormalizer, initialize_fixed_normalizer
from diagnostics import TrainingDiagnostics
from GNN import PhysicsGNN

def train_model(checkpoint_dir='checkpoints'):
    os.makedirs(checkpoint_dir, exist_ok=True)
    normalizer_path = os.path.join(checkpoint_dir, 'normalizer.pth')
    
    model = PhysicsGNN(
        node_input_size=node_input_size,
        latent_size=latent_size,
        hidden_size=hidden_size,
        num_message_passing_steps=num_message_passing_steps,
        output_size=output_size,
        edge_feat_size=edge_feat_size
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    #scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=scaler_patience, min_lr=1e-6
    )
    scaler = GradScaler(enabled=(device == 'cuda'))
    model.to(device)
    
    logger.info("Чтение метаданных датасета (кол-во шагов по сидам)...")
    steps_per_seed = get_steps_per_seed(dataset_dir, build_dirs)
  
    #val_build_id = build_dirs[val_target_build_id].split(os.sep)[-1]  # e.g. 'build_0'
    val_build_path = build_dirs[val_target_build_id]
    val_build_name = val_build_path.split(os.sep)[-1]
    
    train_build_ids = [b.split(os.sep)[-1] for b in build_dirs if b != build_dirs[val_target_build_id]]
    
    hash_payload = {
        'data_structure': sorted([(k, len(v), v[0], v[-1]) for k, v in steps_per_seed.items() if v]),
        'val_build': val_target_build_id,
        'val_seed': val_target_seed_id,
        'train_builds': train_build_ids,
        'seq_len': sequence_length  
    }
    
    #dataset_struct_str = str(sorted([(k, len(v), v[0], v[-1]) for k, v in steps_per_seed.items() if v])) + val_build_id

    payload_str = json.dumps(hash_payload, sort_keys=True, default=str)
    current_dataset_hash = hashlib.md5(payload_str.encode('utf-8')).hexdigest()
    
    loaded_from_cache = False
    
    train_idx, val_idx = [], []
    invalid = 0
    skipped = 0
    
    train_seed_ids = []  # list of (build_id, seed_id)
    val_seed_ids = []
    for key in steps_per_seed:
        b_id, s_id = key
        if b_id == val_build_name and s_id == val_target_seed_id:
            val_seed_ids.append(key)
        elif b_id in train_build_ids or (b_id == val_build_name and s_id != val_target_seed_id):
            train_seed_ids.append(key)
    
    if os.path.exists(cache_path):
        try:
            with open(cache_path, 'r') as f:
                cache_data = json.load(f)
            
            if cache_data.get('hash') == current_dataset_hash:
                logger.info(f"кэш существует, используем его. отсюда: {cache_path}")
                # JSON сохраняет кортежи как списки, нужно преобразовать обратно
                train_idx = [tuple(x) for x in cache_data['train_idx']]
                val_idx = [tuple(x) for x in cache_data['val_idx']]
                invalid = cache_data.get('invalid', 0)
                skipped = cache_data.get('skipped', 0)
                loaded_from_cache = True
            else:
                logger.info("датасет изменился. пересчитываем индексы")
        except Exception as e:
            logger.warning(f"ошибка {e}. заново формируем индексы")
    
    if not loaded_from_cache:
        logger.info("Формирование индексов тренировочной выборки...")
        for key in tqdm(train_seed_ids, desc=f'Формирование индексов тренировочной выборки', leave=False):
            b_id, s_id = key
            steps = steps_per_seed[key]
            num_steps = len(steps)
            dynamic = True
            
            try:
                static_data = load_static_data(b_id, s_id, base_dir=dataset_dir)
            except Exception as e:
                logger.warning(f"Не удалось загрузить статику для {b_id}/{s_id}: {e}")
                invalid += num_steps 
                continue
            
            for s in range(num_steps - sequence_length):
                    if not dynamic:
                        skipped += num_steps - sequence_length - s
                        break  # если предыдущий был static, skip rest
                    
                    try:
                        # Загружаем current step
                        step_key = steps[s]
                        sd = get_step_data(b_id, s_id, step_key, static_data=static_data)
                        #if not is_valid_data(sd):  
                        #    invalid += 1
                        #    continue
                        #
                        ## Для dynamic: проверяем diff только с next (approx для seq)
                        #next_step_key = steps[s + 1] if s + 1 < num_steps else None
                        #next_sd = get_step_data(b_id, s_id, next_step_key, static_data=static_data) if next_step_key else None
                        #if next_sd and not is_valid_data(next_sd):
                        #    invalid += 1
                        #    continue
                        #
                        #if not is_dynamic_step(sd, next_sd):
                        #    dynamic = False  

                        train_idx.append((b_id, s_id, s))
                    except Exception:
                        invalid += 1
    
        logger.info("Формирование индексов валидационной выборки...")
        for key in tqdm(val_seed_ids, desc=f'Формирование индексов валидационной выборки', leave=False):
            build_id, seed_id = key
            steps = steps_per_seed[key]
            num_steps = len(steps)
            dynamic = True
            
            try:
                static_data = load_static_data(build_id, seed_id, base_dir=dataset_dir)
            except Exception as e:
                logger.warning(f"Не удалось загрузить статику для {build_id}/{seed_id}: {e}")
                invalid += num_steps
                continue
            
            for s in range(num_steps - sequence_length):
                if not dynamic:
                    skipped += num_steps - sequence_length - s
                    break  # если предыдущий был static, skip rest

                try:
                    step_key = steps[s]
                    sd = get_step_data(build_id, seed_id, step_key, static_data=static_data)
                    #if not is_valid_data(sd):  
                    #        invalid += 1
                    #        continue
                    #    
                    #next_step_key = steps[s + 1] if s + 1 < num_steps else None
                    #next_sd = get_step_data(build_id, seed_id, next_step_key, static_data=static_data) if next_step_key else None
                    #if next_sd and not is_valid_data(next_sd):
                    #        invalid += 1
                    #        continue
                    #    
                    #if not is_dynamic_step(sd, next_sd):
                    #    dynamic = False  
                        #continue 
                    val_idx.append((build_id, seed_id, s))
                except Exception as e:
                    logger.debug(f"Ошибка в {build_id}, seed {seed_id}, step {s}: {e}")
                    invalid += 1

        try:
            with open(cache_path, 'w') as f:
                json.dump({
                    'hash': current_dataset_hash,
                    'train_idx': train_idx,
                    'val_idx': val_idx,
                    'invalid': invalid,
                    'skipped': skipped
                }, f)
            logger.info(f"индексы сохранены в кэш: {cache_path}")
        except Exception as e:
            logger.warning(f"не удалось сохранить кэш индексов: {e}")
    
    current_dataset_len = len(train_idx)
    logger.info(f"Train steps: {len(train_idx)}, Val steps: {len(val_idx)}, Invalid: {invalid}, skipped: {skipped}")

    rollout_idx = []
    for key in val_seed_ids:
        b_id, s_id = key
        steps = steps_per_seed[key]
        
        if len(steps) >= rollout_seq_len:
            rollout_idx.append((b_id, s_id, 0))
    
    logger.info(f"Rollout sequences: {len(rollout_idx)}")
    
    start_epoch = 0
    global_step = 0
    samples_processed_in_epoch = 0
    best_val_loss = float('inf')
    patience_counter = 0
    current_stage_idx = 0
    
    resume_path = find_resume_checkpoint(checkpoint_dir)
    
    if resume_path:
        logger.info(f"Найдено сохранение: {resume_path}")
        checkpoint = torch.load(resume_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        # нужно в случае, когда в середине обучения хотим поменять patience у lr. 
        scheduler.patience = scaler_patience
        
        saved_epoch = checkpoint.get('epoch', 0)
        global_step = checkpoint.get('global_step', 0)
        best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        patience_counter = checkpoint.get('patience_counter', 0) 
        current_stage_idx = checkpoint.get('current_stage_idx', 0)
        
        saved_dataset_len = checkpoint.get('dataset_len', current_dataset_len)
        saved_samples_processed = checkpoint.get('samples_processed', 0)
        
        saved_hash = checkpoint.get('dataset_hash')
        dataset_changed = False

        if saved_hash is not None:
            if saved_hash != current_dataset_hash:
                logger.warning(f"хеш датасета изменился (сохранённый: {saved_hash[:8]}, текущий: {current_dataset_hash[:8]})")
                dataset_changed = True
        else:
            if saved_dataset_len != current_dataset_len:
                logger.warning(f"размер датасета изменился (с {saved_dataset_len} на {current_dataset_len}).")
                dataset_changed = True
        
        if dataset_changed:
            logger.warning(f"датасет изменился. сброс прогресса внутри эпохи.")
            start_epoch = saved_epoch
            samples_processed_in_epoch = 0
        else:
            start_epoch = saved_epoch
            samples_processed_in_epoch = saved_samples_processed
            if samples_processed_in_epoch > 0:
                logger.info(f"Продолжаем эпоху {start_epoch}, пропуская {samples_processed_in_epoch} сэмплов.")
            else:
                logger.info(f"Начинаем эпоху {start_epoch} с начала.")

    if os.path.exists(normalizer_path):
        normalizer_checkpoint = torch.load(normalizer_path, map_location=device)
        normalizer = FixedNormalizer({}, device=device)
        normalizer.load_state_dict(normalizer_checkpoint['normalizer_state_dict'])
        logger.info(f"Загружен нормализатор из {normalizer_path}")
    else:
        logger.info("Нормализатор не найден — вычисляем статистики...")
        normalizer = initialize_fixed_normalizer(
            data_dirs=data_dirs,  
            device=device,
            transform_types=transform_types, use_normalize=use_normalize, num_samples=2000000000
        )
        torch.save({'normalizer_state_dict': normalizer.state_dict()}, normalizer_path)
        logger.info(f"Сохранён normalizer -> {normalizer_path}")
    
    if current_stage_idx >= len(curriculum_stages):
        current_stage_idx = len(curriculum_stages) - 1
    
    master_train_idx = list(train_idx)
    master_val_idx = list(val_idx)
    
    train_dataset = SimulationDataset(train_seed_ids, steps_per_seed, sequence_length, normalizer=normalizer, base_dir=dataset_dir)
    
    val_dataset = SimulationDataset(val_seed_ids, steps_per_seed, sequence_length, normalizer=normalizer, base_dir=dataset_dir)
    
    rollout_dataset = SimulationDataset(val_seed_ids, steps_per_seed, sequence_length=rollout_seq_len, normalizer=normalizer, base_dir=dataset_dir)
    
    rollout_dataset.valid_indices = rollout_idx
    
    #val_dataset.valid_indices = val_idx
    
    current_stage_conf = curriculum_stages[current_stage_idx]
    logger.info(f"этап {current_stage_idx}: {current_stage_conf['name']} ({current_stage_conf['slice']})")
    
    active_train_indices = filter_indices_by_stage(master_train_idx, current_stage_conf['slice'])
    active_val_indices = filter_indices_by_stage(master_val_idx, current_stage_conf['slice'])
    logger.info(f"индексов на этапе (Train): {len(active_train_indices)}, (Val): {len(active_val_indices)}")
    
    val_dataset.valid_indices = active_val_indices
    
    # размер батча этапа
    current_batch_size = current_stage_conf.get('batch_size', batch_size)
    
    num_workers = 0 if os.name == 'nt' else min(4, os.cpu_count() // 2 if os.cpu_count() else 1)
    print(f"num_workers на системе {os.name} = {num_workers}")
    
    g_torch = torch.Generator()
    g_torch.manual_seed(generator_seed)

    use_pin_memory = (device == 'cuda')
    
    val_ld = DataLoader(val_dataset, batch_size=current_batch_size, shuffle=False,
                        num_workers=num_workers, collate_fn=custom_collate, pin_memory=use_pin_memory)

    rollout_ld = DataLoader(rollout_dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=custom_collate, pin_memory=use_pin_memory)
    
    last_save_time = time.time()
    
    total_train_loss, total_train_lin_acc_loss, total_train_ang_acc_loss, batches = 0.0, 0.0, 0.0, 0
    total_train_e_dist_loss, total_train_e_rot_loss = 0.0, 0.0
    
    # инициализация инструмента диагностики
    diagnostics_tool = TrainingDiagnostics(device)
    
    for epoch in range(start_epoch, num_epochs):
        model.train()
        
        current_train_indices = list(active_train_indices)
        rnd = random.Random(generator_seed + epoch)
        rnd.shuffle(current_train_indices)
        
        if epoch == start_epoch and samples_processed_in_epoch > 0:
            if samples_processed_in_epoch < len(current_train_indices):
                current_train_indices = current_train_indices[samples_processed_in_epoch:]
            else:
                current_train_indices = [] 
        
        train_dataset.valid_indices = current_train_indices
        
        tr_ld = DataLoader(train_dataset, batch_size=current_batch_size, shuffle=False, 
                           num_workers=num_workers, collate_fn=custom_collate,
                           worker_init_fn=seed_worker, generator=g_torch, pin_memory=use_pin_memory)
        
        #pbar = tqdm(tr_ld, desc=f"Epoch {epoch} Train", leave=False)
        pbar = SmartProgress(tr_ld, desc=f"Epoch {epoch} Train", log_interval=60*5) # раз в 5 минут (60 в секундах = минута) 
        
        diagnostics_tool.last_end_time = time.perf_counter()
        
        optimizer.zero_grad() # тут из-за аккумуляции градиентов
        
        total_batches = len(tr_ld)
        
        accumulation_steps = int(effective_batch // current_batch_size) 
        
        for i, batch in enumerate(pbar):
            try:
                #optimizer.zero_grad() 

                start_compute_ts = diagnostics_tool.before_batch()
                
                batch_loss, batch_lin_acc_loss, batch_ang_acc_loss = 0.0, 0.0, 0.0
                batch_dist_edge_loss, batch_rot_edge_loss = 0.0, 0.0
                with autocast(device_type='cuda', enabled=(device == 'cuda')):
                    total_l, avg_lin, avg_ang, avg_e_dist, avg_e_rot = compute_physics_loss(model, batch, normalizer)
                    
                    loss_scaled = total_l / accumulation_steps
                
                batch_loss = total_l.item()
                batch_lin_acc_loss = avg_lin
                batch_ang_acc_loss = avg_ang
                batch_dist_edge_loss = avg_e_dist
                batch_rot_edge_loss = avg_e_rot

                scaler.scale(loss_scaled).backward() # loss_scaled при аккумуляции
                
                is_accumulation_full_cycle = (i + 1) % accumulation_steps == 0
                is_last_batch = (i + 1) == total_batches
                
                if is_accumulation_full_cycle or is_last_batch:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    
                    optimizer.zero_grad()

                diagnostics_tool.after_batch(start_compute_ts, current_batch_size)

                global_step += len(batch.meta)
                samples_processed_in_epoch += len(batch.meta)

                pbar.set_postfix({'loss': f"{total_l.item():.4f}"})

                total_train_loss += batch_loss 
                total_train_lin_acc_loss += batch_lin_acc_loss 
                total_train_ang_acc_loss += batch_ang_acc_loss 
                total_train_e_dist_loss += batch_dist_edge_loss
                total_train_e_rot_loss += batch_rot_edge_loss

                batches += 1

                current_time = time.time()
                diff = current_time - last_save_time

                if (diff > 3600 * save_interval_hours and global_step > 0) and (is_accumulation_full_cycle or is_last_batch):
                    avg_val_loss, avg_val_lin_acc_loss, avg_val_ang_acc_loss, avg_val_e_dist_loss, avg_val_e_rot_loss = run_validation(model, val_ld, 'Этапная валидация', normalizer)
                    
                    #if len(active_val_indices) < len(master_val_idx):
                        #val_dataset.valid_indices = master_val_idx
                        #full_loss, full_lin, full_ang, full_ed, full_er = run_validation(model, val_ld, 'Rollout валидация', normalizer, mode='rollout')
                        
                        #val_dataset.valid_indices = active_val_indices
                    #else:
                        #full_loss, full_lin, full_ang, full_ed, full_er = avg_val_loss, avg_val_lin_acc_loss, avg_val_ang_acc_loss, avg_val_e_dist_loss, avg_val_e_rot_loss
                    
                    if use_rollout == True:
                        full_loss, full_lin, full_ang, full_ed, full_er = run_validation(model, rollout_ld, 'Rollout валидация', normalizer, mode='rollout')
                    
                    avg_train_loss = total_train_loss / max(1, batches)
                    avg_train_lin_acc_loss = total_train_lin_acc_loss / max(1, batches)
                    avg_train_ang_acc_loss = total_train_ang_acc_loss / max(1, batches)
                    avg_train_e_dist_loss = total_train_e_dist_loss / max(1, batches)
                    avg_train_e_rot_loss = total_train_e_rot_loss / max(1, batches)

                    current_lr = optimizer.param_groups[0]['lr']

                    logger.info(f'Шаг {global_step} | LR: {current_lr:.2e}')
                    logger.info(f'Тренировочная потеря: {avg_train_loss:.6f} (Lin_acc: {avg_train_lin_acc_loss:.6f}, Ang_acc: {avg_train_ang_acc_loss:.6f}, Edge_dist: {avg_train_e_dist_loss:.6f}, Edge_rot: {avg_train_e_rot_loss:.6f})')
                    logger.info(f'Валидационная потеря: {avg_val_loss:.6f} (Lin_acc: {avg_val_lin_acc_loss:.6f}, Ang_acc: {avg_val_ang_acc_loss:.6f}, Edge_dist: {avg_val_e_dist_loss:.6f}, Edge_rot: {avg_val_e_rot_loss:.6f})')
                    if use_rollout == True: logger.info(f'Rollout потеря: {full_loss:.6f} (Lin_pos: {full_lin:.6f}, Ang_pos: {full_ang:.6f}, Edge_dist: {full_ed:.6f}, Edge_rot: {full_er:.6f})')

                    diagnostics_report = diagnostics_tool.get_report()

                    for line in diagnostics_report.split('\n'):
                        logger.info(line)

                    diagnostics_tool.reset()

                    total_train_loss, total_train_lin_acc_loss, total_train_ang_acc_loss, batches = 0.0, 0.0, 0.0, 0

                    torch.save({'normalizer_state_dict': normalizer.state_dict()}, normalizer_path)

                    if avg_val_loss < best_val_loss:
                        best_val_loss = avg_val_loss
                        patience_counter = 0
                        best_state_dict = {
                        'epoch': epoch,
                        'global_step': global_step,
                        'samples_processed': samples_processed_in_epoch,
                        'dataset_len': current_dataset_len,
                        'dataset_hash': current_dataset_hash,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'scaler_state_dict': scaler.state_dict(),
                        'scheduler_state_dict': scheduler.state_dict(),
                        'best_val_loss': best_val_loss,
                        'val_loss': avg_val_loss,
                        'patience_counter': patience_counter,
                        'current_stage_idx': current_stage_idx
                        }
                        torch.save(best_state_dict, os.path.join(checkpoint_dir, "physics_model_best.pth"))
                        torch.save({'normalizer_state_dict': normalizer.state_dict()}, normalizer_path)
                        logger.info('Сохранена лучшая модель и нормализатор')
                    else:
                        patience_counter += 1

                    stage_done_patience = patience_counter >= current_stage_conf.get('patience', 10)
                    stage_done_loss = False

                    if 'stop_loss' in current_stage_conf and current_stage_conf['stop_loss'] > 0:
                        if avg_val_loss <= current_stage_conf['stop_loss']:
                            stage_done_loss = True

                    # условия перехода, то есть не последний этап и кончилось терпение или лосс нужный
                    if (stage_done_patience or stage_done_loss) and current_stage_idx < len(curriculum_stages) - 1:

                        logger.info(f"этап {current_stage_conf['name']} завершился с (patience: {stage_done_patience}, loss: {stage_done_loss})")

                        current_stage_idx += 1
                        current_stage_conf = curriculum_stages[current_stage_idx]

                        # точно не уверен, но чтобы обучение новое сразу не стагнировало и рано не останавливалось, мб ещё lr инициализировать нужно
                        best_val_loss = float('inf')
                        patience_counter = 0

                        if hasattr(scheduler, 'best'):
                            scheduler.best = float('inf') 
                        if hasattr(scheduler, 'num_bad_epochs'):
                            scheduler.num_bad_epochs = 0

                        logger.info(f"этап {current_stage_idx}: {current_stage_conf['name']} ({current_stage_conf['slice']})")

                        active_train_indices = filter_indices_by_stage(master_train_idx, current_stage_conf['slice'])
                        train_dataset.valid_indices = current_train_indices
                        
                        active_val_indices = filter_indices_by_stage(master_val_idx, current_stage_conf['slice'])
                        val_dataset.valid_indices = active_val_indices

                        tr_ld = DataLoader(train_dataset, batch_size=current_batch_size, shuffle=False, 
                           num_workers=num_workers, collate_fn=custom_collate,
                           worker_init_fn=seed_worker, generator=g_torch, pin_memory=use_pin_memory)
                        
                        #logger.info(f"новое количество индексов: {len(active_train_indices)}")
                        logger.info(f"Новый Batch Size: {current_batch_size} | Accumulation: {accumulation_steps}")
                        logger.info(f"Новое количество индексов: (train: {len(active_train_indices)}, val: {len(active_val_indices)})")

                    # в конце валидации
                    ckpt_name = f"physics_model_epoch_{epoch}_step_{global_step}.pth"
                    save_path = os.path.join(checkpoint_dir, ckpt_name)

                    state_dict = {
                        'epoch': epoch,
                        'global_step': global_step,
                        'samples_processed': samples_processed_in_epoch,
                        'dataset_len': current_dataset_len,
                        'dataset_hash': current_dataset_hash,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'scaler_state_dict': scaler.state_dict(),
                        'scheduler_state_dict': scheduler.state_dict(),
                        'best_val_loss': best_val_loss,
                        'val_loss': avg_val_loss,
                        'patience_counter': patience_counter,
                        'current_stage_idx': current_stage_idx
                    }
                    torch.save(state_dict, save_path)

                    if current_stage_idx == len(curriculum_stages) - 1:
                            if patience_counter >= patience:
                                logger.info(f'Ранняя остановка (Early Stopping) на шаге {global_step}')
                                return model, normalizer

                    scheduler.step(avg_val_loss)
                    model.train()
                    last_save_time = current_time

                    gc.collect()
                    if device == 'cuda':
                        torch.cuda.empty_cache()
            except Exception as e:
                print(f"\nCRITICAL ERROR CAUGHT ON STEP {global_step}:", file=sys.stderr)
                print(str(e), file=sys.stderr)
                
                traceback.print_exc(file=sys.stderr)
                
                sys.stderr.flush()
                sys.stdout.flush()
                
                time.sleep(1) 
                raise e
                    
        samples_processed_in_epoch = 0 
    return model, normalizer
