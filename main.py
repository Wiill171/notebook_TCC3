import yaml
from data_generator import DataGenerator
from experiment_runner import ExperimentRunner
from results_analyzer import ResultsAnalyzer

def main():
    # Carregar configuração
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    print("=== Iniciando Experimento de Compressão ===")
    
    # Gerar dados de teste
    print("\n1. Preparando dados...")
    data_gen = DataGenerator(config)
    data_gen.download_uci_datasets()
    test_cases = data_gen.prepare_test_cases()
    
    # Executar experimentos
    print("\n2. Executando experimentos...")
    runner = ExperimentRunner(config)
    results = runner.run_full_experiment(test_cases)
    
    # Analisar resultados
    print("\n3. Analisando resultados...")
    analyzer = ResultsAnalyzer()
    df = analyzer.load_results()
    processed_df = analyzer.preprocess_data(df)
    stats_results = analyzer.perform_statistical_analysis(processed_df)
    analyzer.create_visualizations(processed_df)
    report = analyzer.generate_report(processed_df, stats_results)
    
    print("\n4. Experimento concluído!")
    print(f"Resultados salvos em: results/processed_data/")
    print(f"Algoritmo recomendado para dados de sensor: {report['recommendations'][0]['recommended_algorithm']}")

if __name__ == "__main__":
    main()