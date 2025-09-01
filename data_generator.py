import numpy as np
import pandas as pd
import requests
import zipfile
import io
import os
from pathlib import Path

class DataGenerator:
    def __init__(self, config):
        self.config = config
        self.datasets_dir = Path("datasets")
        self.datasets_dir.mkdir(exist_ok=True)
    
    def download_uci_datasets(self):
        datasets = self.config['datasets']
        
        for dataset in datasets:
            dataset_path = self.datasets_dir / dataset['name']
            dataset_path.mkdir(exist_ok=True)
            
            print(f"Downloading {dataset['name']}...")
            response = requests.get(dataset['url'])
            
            if response.status_code == 200:
                with zipfile.ZipFile(io.BytesIO(response.content)) as zip_ref:
                    zip_ref.extractall(dataset_path)
                print(f"Downloaded and extracted {dataset['name']}")
            else:
                print(f"Failed to download {dataset['name']}")
    
    def generate_synthetic_data(self, size, data_type="sensor"):
        if data_type == "sensor":
            # Dados de sensor com padrões sazonais
            time = np.arange(size)
            base_signal = np.sin(2 * np.pi * time / 1000)  # Padrão base
            noise = np.random.normal(0, 0.1, size)        # Ruído
            trend = 0.001 * time                          # Tendência
            
            data = base_signal + noise + trend
            return data.astype(np.float32)
        
        elif data_type == "random":
            return np.random.random(size).astype(np.float32)
        
        elif data_type == "constant":
            base = np.ones(size) * 25.0  # Valor constante típico de sensor
            noise = np.random.normal(0, 0.5, size)
            return (base + noise).astype(np.float32)
    
    def preprocess_data(self, data, target_size):
        if len(data) > target_size:
            # Amostragem aleatória
            indices = np.random.choice(len(data), target_size, replace=False)
            return data[indices]
        elif len(data) < target_size:
            # Preenchimento com zeros
            padded = np.zeros(target_size)
            padded[:len(data)] = data
            return padded
        return data
    
    def prepare_test_cases(self):
        test_cases = []
        
        # Dados sintéticos
        for size in self.config['experiment']['data_sizes']:
            for data_type in ["sensor", "random", "constant"]:
                data = self.generate_synthetic_data(size, data_type)
                test_cases.append({
                    'name': f"synthetic_{data_type}_{size}",
                    'data': data,
                    'type': data_type,
                    'size': size
                })
        
        # Dados reais (se disponíveis)
        real_datasets = self.load_real_datasets()
        test_cases.extend(real_datasets)
        
        return test_cases
    
    def load_real_datasets(self):
        real_data = []
        # Implementar carregamento de datasets reais
        return real_data