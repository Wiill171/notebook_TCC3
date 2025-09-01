import time
import psutil
import subprocess
import numpy as np
from pyRAPL import Measurement, Meter

class MetricsCollector:
    def __init__(self):
        self.meter = Meter()
        self.meter.begin()
        
    def start_measurement(self):
        self.start_time = time.time()
        self.start_cpu = psutil.cpu_percent(interval=None)
        self.start_memory = psutil.virtual_memory().used
        self.meter.begin()
        
    def end_measurement(self):
        self.meter.end()
        
        end_time = time.time()
        end_cpu = psutil.cpu_percent(interval=None)
        end_memory = psutil.virtual_memory().used
        
        execution_time = end_time - self.start_time
        cpu_usage = (self.start_cpu + end_cpu) / 2
        memory_usage = end_memory - self.start_memory
        energy_consumption = self.meter.result
        
        # Medir temperatura (Linux)
        try:
            temp = self.get_cpu_temperature()
        except:
            temp = None
        
        return {
            'execution_time_ms': execution_time * 1000,
            'cpu_usage_percent': cpu_usage,
            'memory_usage_bytes': memory_usage,
            'energy_consumption_joules': energy_consumption,
            'temperature_celsius': temp
        }
    
    def get_cpu_temperature(self):
        try:
            temp = subprocess.check_output(["vcgencmd", "measure_temp"])
            return float(temp.decode().split('=')[1].split("'")[0])
        except:
            return None
    
    def measure_compression_metrics(self, original_data, compressed_data):
        original_size = len(original_data) if hasattr(original_data, '__len__') else original_data.nbytes
        compressed_size = len(compressed_data) if hasattr(compressed_data, '__len__') else compressed_data.nbytes
        
        compression_ratio = original_size / compressed_size if compressed_size > 0 else 0
        space_saving = (1 - (compressed_size / original_size)) * 100 if original_size > 0 else 0
        
        return {
            'original_size_bytes': original_size,
            'compressed_size_bytes': compressed_size,
            'compression_ratio': compression_ratio,
            'space_saving_percent': space_saving
        }