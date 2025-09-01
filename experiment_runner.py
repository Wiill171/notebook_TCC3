import time
import json
import numpy as np
from pathlib import Path
from tqdm import tqdm
from compression_algorithms import CompressionAlgorithms
from metrics_collector import MetricsCollector

class ExperimentRunner:
    def __init__(self, config):
        self.config = config
        self.results_dir = Path("results/raw_data")
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_collector = MetricsCollector()
        
    def run_single_experiment(self, algorithm, data):
        metrics = {}
        
        try:
            # Medir métricas de compressão
            self.metrics_collector.start_measurement()
            
            if algorithm == 'huffman':
                compressed, _ = CompressionAlgorithms.huffman_compress(data.tobytes())
            elif algorithm == 'lz77':
                compressed = CompressionAlgorithms.lz77_compress(data.tobytes())
            elif algorithm == 'lz4':
                compressed = CompressionAlgorithms.lz4_compress(data.tobytes())
            elif algorithm == 'zstandard':
                compressed = CompressionAlgorithms.zstd_compress(data.tobytes())
            elif algorithm == 'snappy':
                compressed = CompressionAlgorithms.snappy_compress(data.tobytes())
            elif algorithm == 'blosc':
                compressed = CompressionAlgorithms.blosc_compress(data)
            else:
                raise ValueError(f"Algorithm {algorithm} not supported")
            
            performance_metrics = self.metrics_collector.end_measurement()
            compression_metrics = self.metrics_collector.measure_compression_metrics(data, compressed)
            
            metrics = {**performance_metrics, **compression_metrics}
            metrics['success'] = True
            
        except Exception as e:
            metrics = {
                'success': False,
                'error': str(e),
                'execution_time_ms': 0,
                'compression_ratio': 0
            }
        
        return metrics
    
    def run_full_experiment(self, test_cases):
        all_results = []
        
        algorithms = self.config['experiment']['algorithms']
        num_runs = self.config['experiment']['num_runs']
        
        for test_case in tqdm(test_cases, desc="Test Cases"):
            for algorithm in tqdm(algorithms, desc="Algorithms", leave=False):
                for run in range(num_runs):
                    result = self.run_single_experiment(algorithm, test_case['data'])
                    
                    result.update({
                        'algorithm': algorithm,
                        'dataset': test_case['name'],
                        'data_type': test_case['type'],
                        'data_size': test_case['size'],
                        'run_number': run + 1
                    })
                    
                    all_results.append(result)
                    
                    # Salvar resultados periodicamente
                    if len(all_results) % 100 == 0:
                        self.save_results(all_results)
        
        self.save_results(all_results)
        return all_results
    
    def save_results(self, results):
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = self.results_dir / f"results_{timestamp}.json"
        
        with open(filename, 'w') as f:
            json.dump(results, f, indent=2)