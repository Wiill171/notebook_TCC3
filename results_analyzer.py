import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats

class ResultsAnalyzer:
    def __init__(self):
        self.results_dir = Path("results/raw_data")
        self.processed_dir = Path("results/processed_data")
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        
    def load_results(self):
        all_results = []
        
        for result_file in self.results_dir.glob("*.json"):
            with open(result_file, 'r') as f:
                results = json.load(f)
                all_results.extend(results)
        
        return pd.DataFrame(all_results)
    
    def preprocess_data(self, df):
        # Filtrar execuções bem-sucedidas
        df = df[df['success'] == True]
        
        # Calcular métricas agregadas
        grouped = df.groupby(['algorithm', 'dataset', 'data_type', 'data_size'])
        
        aggregated = grouped.agg({
            'execution_time_ms': ['mean', 'std', 'count'],
            'compression_ratio': ['mean', 'std'],
            'energy_consumption_joules': ['mean', 'std'],
            'memory_usage_bytes': ['mean', 'std']
        }).round(3)
        
        aggregated.columns = ['_'.join(col).strip() for col in aggregated.columns.values]
        aggregated.reset_index(inplace=True)
        
        return aggregated
    
    def perform_statistical_analysis(self, df):
        algorithms = df['algorithm'].unique()
        statistical_results = {}
        
        for metric in ['execution_time_ms_mean', 'compression_ratio_mean', 'energy_consumption_joules_mean']:
            for algo1 in algorithms:
                for algo2 in algorithms:
                    if algo1 != algo2:
                        data1 = df[df['algorithm'] == algo1][metric]
                        data2 = df[df['algorithm'] == algo2][metric]
                        
                        if len(data1) > 1 and len(data2) > 1:
                            t_stat, p_value = stats.ttest_ind(data1, data2)
                            statistical_results[f"{algo1}_vs_{algo2}_{metric}"] = {
                                't_statistic': t_stat,
                                'p_value': p_value,
                                'significant': p_value < 0.05
                            }
        
        return statistical_results
    
    def create_visualizations(self, df):
        # Gráfico de comparação de algoritmos
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Tempo de execução vs Taxa de compressão
        sns.scatterplot(data=df, x='compression_ratio_mean', y='execution_time_ms_mean', 
                       hue='algorithm', size='data_size', ax=axes[0,0])
        axes[0,0].set_title('Compression Ratio vs Execution Time')
        axes[0,0].set_xlabel('Compression Ratio')
        axes[0,0].set_ylabel('Execution Time (ms)')
        
        # Energia vs Taxa de compressão
        sns.scatterplot(data=df, x='compression_ratio_mean', y='energy_consumption_joules_mean', 
                       hue='algorithm', size='data_size', ax=axes[0,1])
        axes[0,1].set_title('Compression Ratio vs Energy Consumption')
        axes[0,1].set_xlabel('Compression Ratio')
        axes[0,1].set_ylabel('Energy Consumption (J)')
        
        # Comparação por tipo de dado
        sns.boxplot(data=df, x='algorithm', y='compression_ratio_mean', hue='data_type', ax=axes[1,0])
        axes[1,0].set_title('Compression Ratio by Algorithm and Data Type')
        axes[1,0].tick_params(axis='x', rotation=45)
        
        # Heatmap de performance
        pivot_data = df.pivot_table(values='compression_ratio_mean', 
                                   index='algorithm', columns='data_size')
        sns.heatmap(pivot_data, annot=True, cmap='viridis', ax=axes[1,1])
        axes[1,1].set_title('Compression Ratio by Algorithm and Data Size')
        
        plt.tight_layout()
        plt.savefig(self.processed_dir / 'performance_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def generate_report(self, df, statistical_results):
        report = {
            'summary_statistics': df.describe().to_dict(),
            'best_per_algorithm': self.find_best_per_algorithm(df),
            'statistical_significance': statistical_results,
            'recommendations': self.generate_recommendations(df)
        }
        
        with open(self.processed_dir / 'analysis_report.json', 'w') as f:
            json.dump(report, f, indent=2)
        
        return report
    
    def find_best_per_algorithm(self, df):
        best_results = {}
        
        for algo in df['algorithm'].unique():
            algo_data = df[df['algorithm'] == algo]
            best_compression = algo_data.loc[algo_data['compression_ratio_mean'].idxmax()]
            best_speed = algo_data.loc[algo_data['execution_time_ms_mean'].idxmin()]
            best_energy = algo_data.loc[algo_data['energy_consumption_joules_mean'].idxmin()]
            
            best_results[algo] = {
                'best_compression': best_compression.to_dict(),
                'best_speed': best_speed.to_dict(),
                'best_energy': best_energy.to_dict()
            }
        
        return best_results
    
    def generate_recommendations(self, df):
        recommendations = []
        
        # Analisar trade-offs e gerar recomendações
        for data_type in df['data_type'].unique():
            type_data = df[df['data_type'] == data_type]
            
            best_overall = type_data.loc[
                (type_data['compression_ratio_mean'] > type_data['compression_ratio_mean'].median()) &
                (type_data['execution_time_ms_mean'] < type_data['execution_time_ms_mean'].median()) &
                (type_data['energy_consumption_joules_mean'] < type_data['energy_consumption_joules_mean'].median())
            ]
            
            if not best_overall.empty:
                best_algo = best_overall.iloc[0]['algorithm']
                recommendations.append({
                    'data_type': data_type,
                    'recommended_algorithm': best_algo,
                    'reason': 'Best balance of compression, speed, and energy efficiency'
                })
        
        return recommendations