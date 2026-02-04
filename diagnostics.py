import time
import torch
import numpy as np
import psutil
import os

class TrainingDiagnostics:
    def __init__(self, device):
        self.device = device
        self.process = psutil.Process(os.getpid())  
        
        # GPU
        if self.device == 'cuda' or (isinstance(self.device, str) and self.device.startswith('cuda')):
             self.total_vram = torch.cuda.get_device_properties(self.device).total_memory
        else:
             self.total_vram = 0

        self.reset()

    def reset(self):
        self.data_times = []
        self.compute_times = []
        self.batch_sizes = []
        
        # рам и cpu
        self.cpu_usages = []
        self.ram_percent = [] 
        self.ram_usages_gb = []
        
        # VRAM
        self.vram_reserved = []
        self.vram_allocated = []
        
        self.last_end_time = time.perf_counter()

    def before_batch(self):
        current_time = time.perf_counter()
        data_time = current_time - self.last_end_time
        self.data_times.append(data_time)
        
        # сброс пиков VRAM для чистоты замера на этом батче
        if self.device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
            
        return current_time

    def after_batch(self, start_compute_time, current_batch_size):
        end_time = time.perf_counter()
        compute_time = end_time - start_compute_time
        
        self.compute_times.append(compute_time)
        self.batch_sizes.append(current_batch_size)
        
        if self.device == 'cuda':
            self.vram_allocated.append(torch.cuda.max_memory_allocated())
            self.vram_reserved.append(torch.cuda.max_memory_reserved())
        
        self.cpu_usages.append(psutil.cpu_percent(interval=None)) 
        
        mem_info = psutil.virtual_memory()
        self.ram_usages_gb.append(mem_info.used / (1024**3))
        self.ram_percent.append(mem_info.percent)
        
        self.last_end_time = end_time

    def get_report(self):
        if not self.data_times or not self.compute_times:
            return "нет данных для диагностики."

        avg_data = np.mean(self.data_times)
        max_data = np.max(self.data_times) 
        avg_compute = np.mean(self.compute_times)
        
        total_time_per_step = avg_data + avg_compute
        total_samples = sum(self.batch_sizes)
        total_time_window = sum(self.data_times) + sum(self.compute_times)
        
        samples_per_sec = total_samples / total_time_window if total_time_window > 0 else 0
        
        # GPU Duty Cycle - сколько девайс работал (gpu только при наличии куда, иначе - cpu)
        gpu_duty_cycle = (avg_compute / total_time_per_step * 100) if total_time_per_step > 0 else 0
        
        # System Stats
        avg_cpu = np.mean(self.cpu_usages)
        max_ram_gb = np.max(self.ram_usages_gb)
        avg_ram_percent = np.mean(self.ram_percent)
        
        # репорт
        report = []
        report.append(f"--- [DIAGNOSTICS] ---")
        report.append(f"Perf: {samples_per_sec:.1f} samples/sec | Step Time: {total_time_per_step:.4f}s")
        report.append(f"Times: Compute {avg_compute:.4f}s | Data Wait {avg_data:.4f}s (Max Wait: {max_data:.4f}s)")
        report.append(f"Device Usage: {self.device} Active {gpu_duty_cycle:.1f}% | CPU Avg {avg_cpu:.1f}% | Sys RAM {max_ram_gb:.1f}GB ({avg_ram_percent:.1f}%)")

        # VRAM Stats
        if self.device == 'cuda' and self.total_vram > 0:
            max_res = np.max(self.vram_reserved)
            mem_usage_percent = (max_res / self.total_vram) * 100
            report.append(f"VRAM Peak: {max_res / 1e9:.2f} GB ({mem_usage_percent:.1f}%)")
        else:
            mem_usage_percent = 0

        advice = []
        
        # простои
        if gpu_duty_cycle < 70:
            if avg_cpu > 85: # уменьшить воркеров?
                advice.append("🟡 CPU Bottleneck: GPU ждет, а CPU больше 85. уменьшить воркеров?")
            elif avg_cpu < 20: # совсем беда, данные слишком медленно обрабатываются
                advice.append("🟡 I/O Bottleneck: GPU ждет, CPU спит. совсем беда, данные слишком медленно обрабатываются")
            else:
                advice.append(f"🟡 Data Starvation: GPU работает только {gpu_duty_cycle:.1f}% времени")

        # проверка на oom
        if avg_ram_percent > 90:
            advice.append("🔴 RAM Critical: использование ram > 90, риск oom. batch_size можно уменьшить или кэши проверить")
        
        # тоже на oom, но для врама
        if self.device == 'cuda':
            if mem_usage_percent > 90:
                advice.append("🔴 VRAM Critical: Риск OOM на GPU. batch_size уменьшить нужно")
            elif mem_usage_percent < 50 and gpu_duty_cycle > 90:
                advice.append("🟢 Ресурс есть: gpu работает, есть свободное врам")

        if not advice:
            advice.append("🟢 всё сбалансировано.")

        report.append(f"совет: {' '.join(advice)}")
        report.append(f"---------------------")
        
        return "\n".join(report)