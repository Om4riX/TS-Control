#!/usr/bin/env python3
"""
Comprehensive Ablation Study Analysis for TSDiff with ControlNet

This script performs complete ablation study analysis by:
1. Collecting results from all experiment runs
2. Finding the best CRPS for each dataset across different configurations
3. Comparing against baseline (no control) model
4. Generating comparison tables and analysis
5. Creating publication-quality visualizations
6. Generating comprehensive documentation

Usage:
    python analyze_ablation_study.py \
        --experiments-dir ./experiments \
        --output-dir ./ablation_results
"""

import argparse
import logging
import yaml
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple
import json
from datetime import datetime

# Set publication-quality style
plt.style.use('seaborn-v0_8-paper')
sns.set_palette("husl")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 9

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class AblationStudy:
    """Main class for running comprehensive ablation studies"""
    
    def __init__(self, experiments_dir: Path):
        self.experiments_dir = Path(experiments_dir)
        self.results = {}
        
        # Define experiment configurations
        self.baseline_dir = self.experiments_dir / "tsdiff_no_control_20251201_172932"
        self.control_dir = self.experiments_dir / "tsdiff_deepar"
        
        # Datasets with lags
        self.datasets_with_lags = [
            "electricity_nips",
            "exchange_rate_nips",
            "kdd_cup_2018_without_missing",
            "solar_nips",
            "traffic_nips",
            "uber_tlc_hourly",
        ]
        
        # Datasets without lags
        self.datasets_no_lags = [
            "m4_hourly",
            "wiki2000_nips",
        ]
        
    def load_results_yaml(self, yaml_path: Path) -> Dict:
        """Load results from a YAML file"""
        try:
            with open(yaml_path, 'r') as f:
                data = yaml.safe_load(f)
            return data
        except Exception as e:
            logger.warning(f"Failed to load {yaml_path}: {e}")
            return None
    
    def extract_metrics(self, results_data: Dict) -> Dict:
        """Extract key metrics from results data"""
        if not results_data or 'metrics' not in results_data:
            return None
        
        metrics = results_data['metrics']
        if isinstance(metrics, list) and len(metrics) > 0:
            metrics = metrics[0]  # Take first scenario
        
        return {
            'CRPS': metrics.get('mean_wQuantileLoss', None),
            'ND': metrics.get('ND', None),
            'NRMSE': metrics.get('NRMSE', None),
            'MSE': metrics.get('MSE', None),
        }
    
    def extract_val_loss_from_csv(self, csv_path: Path) -> float:
        """Extract the best validation CRPS from metrics.csv"""
        try:
            import pandas as pd
            df = pd.read_csv(csv_path)
            
            # Filter rows that have val_CRPS
            val_crps_rows = df[df['val_CRPS'].notna()]
            
            if len(val_crps_rows) > 0:
                # Get the minimum (best) validation CRPS
                best_val_crps = val_crps_rows['val_CRPS'].min()
                return best_val_crps
            
            return None
        except Exception as e:
            logger.warning(f"Failed to extract val loss from {csv_path}: {e}")
            return None
    
    def collect_baseline_results(self) -> Dict:
        """Collect results from baseline (no control) experiments"""
        logger.info("=" * 80)
        logger.info("Collecting Baseline Results (No Control)")
        logger.info("=" * 80)
        
        baseline_results = {}
        
        # Check with_lags datasets
        for dataset in self.datasets_with_lags:
            # Try with_lags structure first
            results_path = (
                self.baseline_dir / "with_lags" / dataset / "forecasting" / 
                "lightning_logs" / "version_0" / "results.yaml"
            )
            
            # If not found, try flat structure
            if not results_path.exists():
            results_path = (
                self.baseline_dir / dataset / "forecasting" / 
                "lightning_logs" / "version_0" / "results.yaml"
            )
            
            if results_path.exists():
                data = self.load_results_yaml(results_path)
                metrics = self.extract_metrics(data)
                
                # Also extract validation loss from metrics.csv
                metrics_csv_path = results_path.parent / "metrics.csv"
                val_loss = self.extract_val_loss_from_csv(metrics_csv_path) if metrics_csv_path.exists() else None
                
                if metrics and metrics['CRPS'] is not None:
                    baseline_results[dataset] = {
                        'metrics': metrics,
                        'val_loss': val_loss,
                        'config': data.get('config', {}),
                        'path': str(results_path)
                    }
                    val_loss_str = f"{val_loss:.6f}" if val_loss is not None else "N/A"
                    logger.info(f"✓ {dataset}: CRPS = {metrics['CRPS']:.6f}, Val Loss = {val_loss_str}")
                else:
                    logger.warning(f"✗ {dataset}: No valid metrics found")
            else:
                logger.warning(f"✗ {dataset}: Results file not found")
        
        # Check no_lags datasets
        for dataset in self.datasets_no_lags:
            # Try no_lags structure first
            results_path = (
                self.baseline_dir / "no_lags" / dataset / "forecasting" / 
                "lightning_logs" / "version_0" / "results.yaml"
            )
            
            # If not found, try flat structure
            if not results_path.exists():
                results_path = (
                    self.baseline_dir / dataset / "forecasting" / 
                    "lightning_logs" / "version_0" / "results.yaml"
                )
            
            if results_path.exists():
                data = self.load_results_yaml(results_path)
                metrics = self.extract_metrics(data)
                
                # Also extract validation loss from metrics.csv
                metrics_csv_path = results_path.parent / "metrics.csv"
                val_loss = self.extract_val_loss_from_csv(metrics_csv_path) if metrics_csv_path.exists() else None
                
                if metrics and metrics['CRPS'] is not None:
                    baseline_results[dataset] = {
                        'metrics': metrics,
                        'val_loss': val_loss,
                        'config': data.get('config', {}),
                        'path': str(results_path)
                    }
                    val_loss_str = f"{val_loss:.6f}" if val_loss is not None else "N/A"
                    logger.info(f"✓ {dataset}: CRPS = {metrics['CRPS']:.6f}, Val Loss = {val_loss_str}")
                else:
                    logger.warning(f"✗ {dataset}: No valid metrics found")
            else:
                logger.warning(f"✗ {dataset}: Results file not found")
        
        return baseline_results
    
    def collect_control_results(self) -> Dict:
        """Collect results from tsdiff_deepar control experiment"""
        logger.info("\n" + "=" * 80)
        logger.info("Collecting Control Experiment Results (DeepAR)")
        logger.info("=" * 80)
        
        control_results = {}
        
        if not self.control_dir.exists():
            logger.warning(f"  Directory not found: {self.control_dir}")
            return control_results
        
        logger.info(f"\n📁 Experiment: tsdiff_deepar")
        
        # Check with_lags datasets
        for dataset in self.datasets_with_lags:
            results_path = (
                self.control_dir / "with_lags" / dataset / "forecasting" / 
                "lightning_logs" / "version_0" / "results.yaml"
            )
            
            if results_path.exists():
                data = self.load_results_yaml(results_path)
                metrics = self.extract_metrics(data)
                
                # Also extract validation loss from metrics.csv
                metrics_csv_path = results_path.parent / "metrics.csv"
                val_loss = self.extract_val_loss_from_csv(metrics_csv_path) if metrics_csv_path.exists() else None
                
                if metrics and metrics['CRPS'] is not None:
                    control_results[dataset] = {
                        'metrics': metrics,
                        'val_loss': val_loss,
                        'config': data.get('config', {}),
                        'path': str(results_path),
                        'lags': True
                    }
                    val_loss_str = f"{val_loss:.6f}" if val_loss is not None else "N/A"
                    logger.info(f"  ✓ {dataset} (with_lags): CRPS = {metrics['CRPS']:.6f}, Val Loss = {val_loss_str}")
                else:
                    logger.warning(f"  ✗ {dataset} (with_lags): No valid metrics")
            else:
                logger.warning(f"  ✗ {dataset} (with_lags): Not found")
        
        # Check no_lags datasets
        for dataset in self.datasets_no_lags:
            results_path = (
                self.control_dir / "no_lags" / dataset / "forecasting" / 
                "lightning_logs" / "version_0" / "results.yaml"
            )
            
            if results_path.exists():
                data = self.load_results_yaml(results_path)
                metrics = self.extract_metrics(data)
                
                # Also extract validation loss from metrics.csv
                metrics_csv_path = results_path.parent / "metrics.csv"
                val_loss = self.extract_val_loss_from_csv(metrics_csv_path) if metrics_csv_path.exists() else None
                
                if metrics and metrics['CRPS'] is not None:
                    control_results[dataset] = {
                        'metrics': metrics,
                        'val_loss': val_loss,
                        'config': data.get('config', {}),
                        'path': str(results_path),
                        'lags': False
                    }
                    val_loss_str = f"{val_loss:.6f}" if val_loss is not None else "N/A"
                    logger.info(f"  ✓ {dataset} (no_lags): CRPS = {metrics['CRPS']:.6f}, Val Loss = {val_loss_str}")
                else:
                    logger.warning(f"  ✗ {dataset} (no_lags): No valid metrics")
            else:
                logger.warning(f"  ✗ {dataset} (no_lags): Not found")
        
        return control_results
    
    def prepare_control_results(self, control_results: Dict) -> Dict:
        """Prepare control results for comparison (no need to find best, just use tsdiff_deepar)"""
        logger.info("\n" + "=" * 80)
        logger.info("Preparing Control Results for Comparison")
        logger.info("=" * 80)
        
        prepared_results = {}
        
        for dataset, data in control_results.items():
            prepared_results[dataset] = {
                'experiment': 'tsdiff_deepar',
                'metrics': data['metrics'],
                'val_loss': data.get('val_loss'),
                'config': data['config'],
                'path': data['path'],
                'lags': data.get('lags', True)
            }
            logger.info(f"✓ {dataset}: CRPS = {data['metrics']['CRPS']:.6f}")
        
        return prepared_results
    
    def compute_improvements(self, baseline_results: Dict, best_control_results: Dict) -> pd.DataFrame:
        """Compute improvement metrics comparing control vs baseline"""
        logger.info("\n" + "=" * 80)
        logger.info("Computing Improvements")
        logger.info("=" * 80)
        
        comparison_data = []
        
        for dataset in sorted(baseline_results.keys()):
            if dataset not in best_control_results:
                logger.warning(f"⚠ {dataset}: No control results to compare")
                continue
            
            baseline_metrics = baseline_results[dataset]['metrics']
            control_metrics = best_control_results[dataset]['metrics']
            baseline_val_loss = baseline_results[dataset].get('val_loss')
            control_val_loss = best_control_results[dataset].get('val_loss')
            
            # Compute improvements (positive = better, so we negate the percentage)
            crps_improvement = -((control_metrics['CRPS'] - baseline_metrics['CRPS']) / 
                               baseline_metrics['CRPS'] * 100)
            nd_improvement = -((control_metrics['ND'] - baseline_metrics['ND']) / 
                             baseline_metrics['ND'] * 100) if baseline_metrics['ND'] else None
            nrmse_improvement = -((control_metrics['NRMSE'] - baseline_metrics['NRMSE']) / 
                                baseline_metrics['NRMSE'] * 100) if baseline_metrics['NRMSE'] else None
            
            # Compute validation loss improvement (positive = better)
            val_loss_improvement = None
            if baseline_val_loss is not None and control_val_loss is not None:
                val_loss_improvement = -((control_val_loss - baseline_val_loss) / 
                                       baseline_val_loss * 100)
            
            comparison_data.append({
                'Dataset': dataset,
                'Baseline_CRPS': baseline_metrics['CRPS'],
                'Control_CRPS': control_metrics['CRPS'],
                'CRPS_Improvement_%': crps_improvement,
                'Baseline_Val_Loss': baseline_val_loss,
                'Control_Val_Loss': control_val_loss,
                'Val_Loss_Improvement_%': val_loss_improvement,
                'Baseline_ND': baseline_metrics['ND'],
                'Control_ND': control_metrics['ND'],
                'ND_Improvement_%': nd_improvement,
                'Baseline_NRMSE': baseline_metrics['NRMSE'],
                'Control_NRMSE': control_metrics['NRMSE'],
                'NRMSE_Improvement_%': nrmse_improvement,
                'Best_Experiment': best_control_results[dataset]['experiment'],
                'Uses_Lags': best_control_results[dataset].get('lags', True)
            })
            
            # Log improvement
            improvement_indicator = "✓" if crps_improvement > 0 else "✗"
            logger.info(f"{improvement_indicator} {dataset}: {crps_improvement:+.2f}% CRPS improvement")
        
        df = pd.DataFrame(comparison_data)
        return df
    
    def generate_summary_tables(self, df: pd.DataFrame, output_dir: Path):
        """Generate summary tables and save to files"""
        logger.info("\n" + "=" * 80)
        logger.info("Generating Summary Tables")
        logger.info("=" * 80)
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Check if dataframe is empty
        if len(df) == 0:
            logger.error("No data to generate tables - comparison dataframe is empty!")
            logger.error("Please ensure both baseline and control results are available.")
            return None, None
        
        # Table 1: Simple Baseline vs Best Control CRPS Table
        simple_table = df[['Dataset', 'Baseline_CRPS', 'Control_CRPS']].copy()
        simple_table.columns = ['Dataset', 'Baseline CRPS', 'Best Control CRPS']
        simple_file = output_dir / "baseline_vs_control_crps.csv"
        simple_table.to_csv(simple_file, index=False, float_format='%.6f')
        logger.info(f"✓ Baseline vs Control CRPS table saved to: {simple_file}")
        
        # Table 1b: Validation Loss Comparison
        val_loss_cols = ['Dataset', 'Baseline_Val_Loss', 'Control_Val_Loss', 'Val_Loss_Improvement_%']
        if all(col in df.columns for col in val_loss_cols):
            val_loss_table = df[val_loss_cols].copy()
            val_loss_table.columns = ['Dataset', 'Baseline Val Loss', 'Control Val Loss', 'Val Loss Improvement %']
            val_loss_file = output_dir / "baseline_vs_control_val_loss.csv"
            val_loss_table.to_csv(val_loss_file, index=False, float_format='%.6f')
            logger.info(f"✓ Baseline vs Control Val Loss table saved to: {val_loss_file}")
        
        # Table 2: CRPS Comparison with Improvement
        crps_table = df[['Dataset', 'Baseline_CRPS', 'Control_CRPS', 'CRPS_Improvement_%', 'Best_Experiment']]
        crps_file = output_dir / "crps_comparison.csv"
        crps_table.to_csv(crps_file, index=False, float_format='%.6f')
        logger.info(f"✓ CRPS comparison saved to: {crps_file}")
        
        # Table 3: All Metrics Comparison
        all_metrics_file = output_dir / "all_metrics_comparison.csv"
        df.to_csv(all_metrics_file, index=False, float_format='%.6f')
        logger.info(f"✓ All metrics comparison saved to: {all_metrics_file}")
        
        # Table 4: Summary Statistics
        summary_stats = {
            'Total_Datasets': len(df),
            'Improved_Datasets': len(df[df['CRPS_Improvement_%'] > 0]),
            'Degraded_Datasets': len(df[df['CRPS_Improvement_%'] < 0]),
            'Mean_CRPS_Improvement_%': df['CRPS_Improvement_%'].mean(),
            'Median_CRPS_Improvement_%': df['CRPS_Improvement_%'].median(),
            'Best_CRPS_Improvement_%': df['CRPS_Improvement_%'].min(),
            'Worst_CRPS_Improvement_%': df['CRPS_Improvement_%'].max(),
            'Mean_Baseline_CRPS': df['Baseline_CRPS'].mean(),
            'Mean_Control_CRPS': df['Control_CRPS'].mean(),
        }
        
        summary_file = output_dir / "summary_statistics.json"
        with open(summary_file, 'w') as f:
            json.dump(summary_stats, f, indent=2)
        logger.info(f"✓ Summary statistics saved to: {summary_file}")
        
        # Table 5: Formatted text table for easy viewing
        self.generate_text_table(df, output_dir)
        
        return crps_table, summary_stats
    
    def generate_text_table(self, df: pd.DataFrame, output_dir: Path):
        """Generate a nicely formatted text table"""
        text_file = output_dir / "baseline_vs_control_table.txt"
        
        with open(text_file, 'w') as f:
            f.write("=" * 100 + "\n")
            f.write("BASELINE vs BEST CONTROL CRPS COMPARISON\n")
            f.write("=" * 100 + "\n\n")
            
            # Header
            f.write(f"{'Dataset':<35} {'Baseline CRPS':>15} {'Best Control CRPS':>18} {'Improvement':>12}\n")
            f.write("-" * 100 + "\n")
            
            # Data rows
            for idx, row in df.iterrows():
                dataset = row['Dataset']
                baseline = row['Baseline_CRPS']
                control = row['Control_CRPS']
                improvement = row['CRPS_Improvement_%']
                
                # Add indicator
                indicator = "✓" if improvement > 0 else "✗"
                
                f.write(f"{dataset:<35} {baseline:>15.6f} {control:>18.6f} {improvement:>11.2f}% {indicator}\n")
            
            f.write("-" * 100 + "\n")
            
            # Summary row
            f.write(f"{'MEAN':<35} {df['Baseline_CRPS'].mean():>15.6f} {df['Control_CRPS'].mean():>18.6f} ")
            f.write(f"{df['CRPS_Improvement_%'].mean():>11.2f}%\n")
            
            f.write("=" * 100 + "\n\n")
            
            # Validation Loss Comparison
            if 'Baseline_Val_Loss' in df.columns and 'Control_Val_Loss' in df.columns:
                f.write("=" * 100 + "\n")
                f.write("BASELINE vs BEST CONTROL VALIDATION LOSS (DENOISER) COMPARISON\n")
                f.write("=" * 100 + "\n\n")
                
                f.write(f"{'Dataset':<35} {'Baseline Val Loss':>18} {'Control Val Loss':>18} {'Improvement':>12}\n")
                f.write("-" * 100 + "\n")
                
                for idx, row in df.iterrows():
                    dataset = row['Dataset']
                    baseline_val = row.get('Baseline_Val_Loss')
                    control_val = row.get('Control_Val_Loss')
                    val_improvement = row.get('Val_Loss_Improvement_%')
                    
                    if baseline_val is not None and control_val is not None:
                        indicator = "✓" if val_improvement > 0 else "✗"
                        f.write(f"{dataset:<35} {baseline_val:>18.6f} {control_val:>18.6f} {val_improvement:>11.2f}% {indicator}\n")
                    else:
                        f.write(f"{dataset:<35} {'N/A':>18} {'N/A':>18} {'N/A':>12}\n")
                
                f.write("-" * 100 + "\n")
                
                # Mean for val loss
                valid_val_loss = df[df['Baseline_Val_Loss'].notna() & df['Control_Val_Loss'].notna()]
                if len(valid_val_loss) > 0:
                    f.write(f"{'MEAN':<35} {valid_val_loss['Baseline_Val_Loss'].mean():>18.6f} ")
                    f.write(f"{valid_val_loss['Control_Val_Loss'].mean():>18.6f} ")
                    f.write(f"{valid_val_loss['Val_Loss_Improvement_%'].mean():>11.2f}%\n")
                
                f.write("=" * 100 + "\n\n")
            
            # Additional statistics
            f.write("SUMMARY STATISTICS:\n")
            f.write("-" * 100 + "\n")
            f.write(f"Total Datasets:        {len(df)}\n")
            f.write(f"Improved:              {len(df[df['CRPS_Improvement_%'] > 0])}\n")
            f.write(f"Degraded:              {len(df[df['CRPS_Improvement_%'] < 0])}\n")
            f.write(f"Mean Improvement:      {df['CRPS_Improvement_%'].mean():.2f}%\n")
            f.write(f"Median Improvement:    {df['CRPS_Improvement_%'].median():.2f}%\n")
            f.write(f"Best Improvement:      {df['CRPS_Improvement_%'].min():.2f}%\n")
            f.write(f"Worst Improvement:     {df['CRPS_Improvement_%'].max():.2f}%\n")
            
            if 'Val_Loss_Improvement_%' in df.columns:
                valid_val_loss = df[df['Val_Loss_Improvement_%'].notna()]
                if len(valid_val_loss) > 0:
                    f.write(f"\nValidation Loss Statistics:\n")
                    f.write(f"Mean Val Loss Improvement:  {valid_val_loss['Val_Loss_Improvement_%'].mean():.2f}%\n")
                    f.write(f"Best Val Loss Improvement:  {valid_val_loss['Val_Loss_Improvement_%'].min():.2f}%\n")
            
            f.write("=" * 100 + "\n")
        
        logger.info(f"✓ Formatted text table saved to: {text_file}")
    
    def print_summary(self, df: pd.DataFrame, summary_stats: Dict):
        """Print a formatted summary to console"""
        logger.info("\n" + "=" * 80)
        logger.info("ABLATION STUDY SUMMARY")
        logger.info("=" * 80)
        
        logger.info(f"\n📊 Overall Statistics:")
        logger.info(f"  Total Datasets: {summary_stats['Total_Datasets']}")
        logger.info(f"  Improved: {summary_stats['Improved_Datasets']}")
        logger.info(f"  Degraded: {summary_stats['Degraded_Datasets']}")
        logger.info(f"  Mean CRPS Improvement: {summary_stats['Mean_CRPS_Improvement_%']:+.2f}%")
        logger.info(f"  Median CRPS Improvement: {summary_stats['Median_CRPS_Improvement_%']:+.2f}%")
        logger.info(f"  Best Improvement: {summary_stats['Best_CRPS_Improvement_%']:+.2f}%")
        logger.info(f"  Worst Improvement: {summary_stats['Worst_CRPS_Improvement_%']:+.2f}%")
        
        logger.info(f"\n📈 Baseline vs Best Control CRPS:")
        logger.info("=" * 100)
        
        # Print formatted table
        print(f"\n{'Dataset':<35} {'Baseline CRPS':>15} {'Best Control CRPS':>18} {'Improvement':>12}")
        print("-" * 100)
        for idx, row in df.iterrows():
            indicator = "✓" if row['CRPS_Improvement_%'] > 0 else "✗"
            print(f"{row['Dataset']:<35} {row['Baseline_CRPS']:>15.6f} {row['Control_CRPS']:>18.6f} "
                  f"{row['CRPS_Improvement_%']:>11.2f}% {indicator}")
        print("-" * 100)
        print(f"{'MEAN':<35} {df['Baseline_CRPS'].mean():>15.6f} {df['Control_CRPS'].mean():>18.6f} "
              f"{df['CRPS_Improvement_%'].mean():>11.2f}%")
        
        logger.info("\n" + "=" * 80)
        logger.info("Top 3 Improvements:")
        top_3 = df.nsmallest(3, 'CRPS_Improvement_%')
        for idx, row in top_3.iterrows():
            logger.info(f"  {row['Dataset']}: {row['CRPS_Improvement_%']:+.2f}% (from {row['Best_Experiment']})")
        
        logger.info("\n" + "=" * 80)
        logger.info("Top 3 Degradations:")
        bottom_3 = df.nlargest(3, 'CRPS_Improvement_%')
        for idx, row in bottom_3.iterrows():
            logger.info(f"  {row['Dataset']}: {row['CRPS_Improvement_%']:+.2f}% (from {row['Best_Experiment']})")
    
    def generate_latex_table(self, df: pd.DataFrame, output_dir: Path):
        """Generate LaTeX table for paper"""
        logger.info("\n" + "=" * 80)
        logger.info("Generating LaTeX Table")
        logger.info("=" * 80)
        
        latex_file = output_dir / "ablation_table.tex"
        
        with open(latex_file, 'w') as f:
            f.write("\\begin{table}[htbp]\n")
            f.write("\\centering\n")
            f.write("\\caption{Ablation Study: CRPS Comparison}\n")
            f.write("\\label{tab:ablation}\n")
            f.write("\\begin{tabular}{lcccr}\n")
            f.write("\\toprule\n")
            f.write("Dataset & Baseline & With Control & Improvement & Best Config \\\\\n")
            f.write("\\midrule\n")
            
            for idx, row in df.iterrows():
                dataset_name = row['Dataset'].replace('_', '\\_')
                baseline_crps = f"{row['Baseline_CRPS']:.4f}"
                control_crps = f"{row['Control_CRPS']:.4f}"
                improvement = f"{row['CRPS_Improvement_%']:+.2f}\\%"
                
                # Highlight improvements in bold
                if row['CRPS_Improvement_%'] > 0:
                    control_crps = f"\\textbf{{{control_crps}}}"
                    improvement = f"\\textbf{{{improvement}}}"
                
                # Shorten experiment name
                exp_short = row['Best_Experiment'].split('_')[-1]
                
                f.write(f"{dataset_name} & {baseline_crps} & {control_crps} & {improvement} & {exp_short} \\\\\n")
            
            f.write("\\midrule\n")
            f.write(f"Mean & {df['Baseline_CRPS'].mean():.4f} & {df['Control_CRPS'].mean():.4f} & ")
            f.write(f"{df['CRPS_Improvement_%'].mean():+.2f}\\% & - \\\\\n")
            f.write("\\bottomrule\n")
            f.write("\\end{tabular}\n")
            f.write("\\end{table}\n")
        
        logger.info(f"✓ LaTeX table saved to: {latex_file}")
    
    def generate_documentation(self, df: pd.DataFrame, summary_stats: Dict, output_dir: Path):
        """Generate comprehensive documentation"""
        logger.info("\n" + "=" * 80)
        logger.info("Generating Documentation")
        logger.info("=" * 80)
        
        doc_file = output_dir / "ABLATION_STUDY.txt"
        
        doc_lines = []
        doc_lines.append("=" * 80)
        doc_lines.append("ABLATION STUDY DOCUMENTATION")
        doc_lines.append("TSDiff with ControlNet vs Baseline")
        doc_lines.append("=" * 80)
        doc_lines.append("")
        doc_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        doc_lines.append(f"Results Directory: {output_dir}")
        doc_lines.append("")
        
        # Overview
        doc_lines.append("=" * 80)
        doc_lines.append("1. OVERVIEW")
        doc_lines.append("=" * 80)
        doc_lines.append("")
        doc_lines.append("This ablation study compares the performance of TSDiff with and without")
        doc_lines.append("the novel ControlNet approach for time series forecasting.")
        doc_lines.append("")
        doc_lines.append("Experiments Compared:")
        doc_lines.append("  - Baseline: tsdiff_no_control (standard TSDiff)")
        doc_lines.append("  - Control Experiment: tsdiff_deepar (TSDiff with DeepAR control)")
        doc_lines.append("")
        doc_lines.append("For each dataset, the CRPS result from tsdiff_deepar is compared")
        doc_lines.append("against the baseline.")
        doc_lines.append("")
        
        # Summary Statistics
        doc_lines.append("=" * 80)
        doc_lines.append("2. SUMMARY STATISTICS")
        doc_lines.append("=" * 80)
        doc_lines.append("")
        doc_lines.append(f"Total Datasets Evaluated: {summary_stats['Total_Datasets']}")
        doc_lines.append(f"Datasets with Improvement: {summary_stats['Improved_Datasets']}")
        doc_lines.append(f"Datasets with Degradation: {summary_stats['Degraded_Datasets']}")
        doc_lines.append("")
        doc_lines.append("CRPS Improvement Statistics:")
        doc_lines.append(f"  Mean Improvement:   {summary_stats['Mean_CRPS_Improvement_%']:>8.2f}%")
        doc_lines.append(f"  Median Improvement: {summary_stats['Median_CRPS_Improvement_%']:>8.2f}%")
        doc_lines.append(f"  Best Improvement:   {summary_stats['Best_CRPS_Improvement_%']:>8.2f}%")
        doc_lines.append(f"  Worst Improvement:  {summary_stats['Worst_CRPS_Improvement_%']:>8.2f}%")
        doc_lines.append("")
        doc_lines.append("Mean CRPS Values:")
        doc_lines.append(f"  Baseline:   {summary_stats['Mean_Baseline_CRPS']:.6f}")
        doc_lines.append(f"  ControlNet: {summary_stats['Mean_Control_CRPS']:.6f}")
        doc_lines.append("")
        
        # Detailed Results
        doc_lines.append("=" * 80)
        doc_lines.append("3. DETAILED RESULTS BY DATASET")
        doc_lines.append("=" * 80)
        doc_lines.append("")
        
        # Sort by improvement
        df_sorted = df.sort_values('CRPS_Improvement_%')
        
        for idx, row in df_sorted.iterrows():
            doc_lines.append("-" * 80)
            doc_lines.append(f"Dataset: {row['Dataset']}")
            doc_lines.append("-" * 80)
            doc_lines.append(f"  Best Experiment: {row['Best_Experiment']}")
            doc_lines.append(f"  Uses Lags: {row.get('Uses_Lags', 'N/A')}")
            doc_lines.append("")
            doc_lines.append("  CRPS:")
            doc_lines.append(f"    Baseline:   {row['Baseline_CRPS']:.6f}")
            doc_lines.append(f"    ControlNet: {row['Control_CRPS']:.6f}")
            doc_lines.append(f"    Improvement: {row['CRPS_Improvement_%']:+.2f}%")
            doc_lines.append("")
            
            if pd.notna(row.get('Baseline_ND')):
                doc_lines.append("  ND (Normalized Deviation):")
                doc_lines.append(f"    Baseline:   {row['Baseline_ND']:.6f}")
                doc_lines.append(f"    ControlNet: {row['Control_ND']:.6f}")
                doc_lines.append(f"    Improvement: {row['ND_Improvement_%']:+.2f}%")
                doc_lines.append("")
            
            if pd.notna(row.get('Baseline_NRMSE')):
                doc_lines.append("  NRMSE (Normalized RMSE):")
                doc_lines.append(f"    Baseline:   {row['Baseline_NRMSE']:.6f}")
                doc_lines.append(f"    ControlNet: {row['Control_NRMSE']:.6f}")
                doc_lines.append(f"    Improvement: {row['NRMSE_Improvement_%']:+.2f}%")
                doc_lines.append("")
        
        # Top Improvements
        doc_lines.append("=" * 80)
        doc_lines.append("4. TOP IMPROVEMENTS")
        doc_lines.append("=" * 80)
        doc_lines.append("")
        
        top_3 = df.nsmallest(3, 'CRPS_Improvement_%')
        for i, (idx, row) in enumerate(top_3.iterrows(), 1):
            doc_lines.append(f"{i}. {row['Dataset']}")
            doc_lines.append(f"   Improvement: {row['CRPS_Improvement_%']:+.2f}%")
            doc_lines.append(f"   Baseline CRPS: {row['Baseline_CRPS']:.6f}")
            doc_lines.append(f"   ControlNet CRPS: {row['Control_CRPS']:.6f}")
            doc_lines.append(f"   Best Config: {row['Best_Experiment']}")
            doc_lines.append("")
        
        # Experiment Contribution
        doc_lines.append("=" * 80)
        doc_lines.append("5. EXPERIMENT CONFIGURATION ANALYSIS")
        doc_lines.append("=" * 80)
        doc_lines.append("")
        doc_lines.append("Number of datasets where each configuration achieved best results:")
        doc_lines.append("")
        
        exp_counts = df['Best_Experiment'].value_counts()
        for exp_name, count in exp_counts.items():
            doc_lines.append(f"  {exp_name}: {count} dataset(s)")
        doc_lines.append("")
        
        # Conclusion
        doc_lines.append("=" * 80)
        doc_lines.append("6. CONCLUSION")
        doc_lines.append("=" * 80)
        doc_lines.append("")
        
        if summary_stats['Mean_CRPS_Improvement_%'] > 0:
            doc_lines.append(f"The ControlNet approach shows an average improvement of")
            doc_lines.append(f"{summary_stats['Mean_CRPS_Improvement_%']:.2f}% in CRPS across all datasets.")
            doc_lines.append("")
            doc_lines.append(f"Out of {summary_stats['Total_Datasets']} datasets evaluated:")
            doc_lines.append(f"  - {summary_stats['Improved_Datasets']} showed improvement")
            doc_lines.append(f"  - {summary_stats['Degraded_Datasets']} showed degradation")
            doc_lines.append("")
            doc_lines.append("This demonstrates the effectiveness of the ControlNet approach")
            doc_lines.append("for improving time series forecasting performance.")
        else:
            doc_lines.append("The results show mixed performance with the ControlNet approach.")
            doc_lines.append("Further analysis and hyperparameter tuning may be needed.")
        
        doc_lines.append("")
        doc_lines.append("=" * 80)
        doc_lines.append("END OF DOCUMENTATION")
        doc_lines.append("=" * 80)
        
        # Write to file
        with open(doc_file, 'w') as f:
            f.write('\n'.join(doc_lines))
        
        logger.info(f"✓ Documentation saved to: {doc_file}")
    
    def load_validation_crps(self, metrics_csv_path):
        """Load validation CRPS from CSV file"""
        try:
            df = pd.read_csv(metrics_csv_path)
            # Load validation CRPS (val_CRPS column)
            df_val = df[['step', 'val_CRPS']].dropna()
            return df_val
        except Exception as e:
            return None
    
    def load_training_loss(self, metrics_csv_path):
        """Load training denoiser loss from CSV file"""
        try:
            df = pd.read_csv(metrics_csv_path)
            # Load training loss (train_loss or train_elbo_loss column)
            if 'train_loss' in df.columns:
            df_train = df[['step', 'train_loss']].dropna()
            return df_train
            elif 'train_elbo_loss' in df.columns:
                df_train = df[['step', 'train_elbo_loss']].dropna()
                df_train.columns = ['step', 'train_loss']
                return df_train
            return None
        except Exception as e:
            return None
    
    def plot_results_table(self, df: pd.DataFrame, output_dir: Path):
        """Create a clean table visualization showing baseline vs control CRPS with improvement"""
        # Prepare data
        datasets = df['Dataset'].tolist()
        baseline_crps = df['Baseline_CRPS'].tolist()
        control_crps = df['Control_CRPS'].tolist()
        improvements = df['CRPS_Improvement_%'].tolist()
        
        # Create figure with no axes
        fig, ax = plt.subplots(figsize=(14, len(datasets) * 0.6 + 1))
        ax.axis('tight')
        ax.axis('off')
        
        # Prepare table data
        table_data = []
        table_data.append(['Dataset', 'Baseline CRPS', 'ControlNet CRPS', 'Improvement (%)'])
        
        for i in range(len(datasets)):
            # Clean up dataset name
            dataset_name = datasets[i].replace('_', ' ').title()
            improvement_str = f'+{improvements[i]:.2f}' if improvements[i] > 0 else f'{improvements[i]:.2f}'
            table_data.append([
                dataset_name,
                f'{baseline_crps[i]:.4f}',
                f'{control_crps[i]:.4f}',
                improvement_str
            ])
        
        # Create table
        table = ax.table(cellText=table_data, cellLoc='center', loc='center',
                         colWidths=[0.4, 0.2, 0.2, 0.2])
        
        # Style the table - Academic black and white style
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2.2)
        
        # Header styling - Black background with white text
        for i in range(4):
            cell = table[(0, i)]
            cell.set_facecolor('black')
            cell.set_text_props(weight='bold', color='white', fontsize=11)
            cell.set_edgecolor('black')
            cell.set_linewidth(1.5)
        
        # Data rows styling - Clean black and white
        for i in range(1, len(table_data)):
            for j in range(4):
                cell = table[(i, j)]
                # Alternating light gray and white
                if i % 2 == 0:
                    cell.set_facecolor('#F5F5F5')
                else:
                    cell.set_facecolor('white')
                
                cell.set_edgecolor('black')
                cell.set_linewidth(0.5)
                
                # Bold the improvement if it's positive (positive percentage = improvement)
                if j == 3 and improvements[i-1] > 0:
                    cell.set_text_props(weight='bold')
        
        plt.title('CRPS Comparison: Baseline vs ControlNet', 
                  fontsize=13, fontweight='bold', pad=20, family='serif')
        
        plt.tight_layout()
        plt.savefig(output_dir / 'results_table.png', bbox_inches='tight', dpi=300)
        plt.close()
        
        logger.info(f"✓ Results table plot saved")
    
    def plot_improvement_percentages(self, df: pd.DataFrame, output_dir: Path):
        """Plot improvement percentages"""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Sort by improvement
        df_sorted = df.sort_values('CRPS_Improvement_%', ascending=False)
        
        colors = ['#27ae60' if x > 0 else '#e74c3c' for x in df_sorted['CRPS_Improvement_%']]
        
        bars = ax.barh(df_sorted['Dataset'], df_sorted['CRPS_Improvement_%'], color=colors, alpha=0.8)
        
        ax.set_xlabel('CRPS Improvement (%)')
        ax.set_ylabel('Dataset')
        ax.set_title('CRPS Improvement with ControlNet (positive = better)')
        ax.axvline(x=0, color='black', linestyle='--', linewidth=1)
        ax.grid(axis='x', alpha=0.3)
        
        # Add value labels
        for i, (idx, row) in enumerate(df_sorted.iterrows()):
            value = row['CRPS_Improvement_%']
            ax.text(value, i, f'{value:.1f}%', 
                    va='center', ha='left' if value > 0 else 'right',
                    fontsize=8, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(output_dir / 'improvement_percentages.png', bbox_inches='tight', dpi=300)
        plt.close()
        
        logger.info(f"✓ Improvement percentages plot saved")
    
    def plot_validation_curves(self, output_dir: Path):
        """Plot both validation CRPS and validation denoiser loss curves for all datasets"""
        all_datasets = self.datasets_with_lags + self.datasets_no_lags
        
        # Create subdirectories
        crps_dir = output_dir / "validation_crps_curves"
        crps_dir.mkdir(parents=True, exist_ok=True)
        
        loss_dir = output_dir / "validation_loss_curves"
        loss_dir.mkdir(parents=True, exist_ok=True)
        
        datasets_crps_data = {}
        datasets_loss_data = {}
        
        for dataset in all_datasets:
            # Load baseline - try both with_lags and flat structure
            baseline_path = None
            if dataset in self.datasets_with_lags:
                baseline_path = self.baseline_dir / "with_lags" / dataset / "forecasting" / "lightning_logs" / "version_0" / "metrics.csv"
                if not baseline_path.exists():
            baseline_path = self.baseline_dir / dataset / "forecasting" / "lightning_logs" / "version_0" / "metrics.csv"
            else:
                baseline_path = self.baseline_dir / "no_lags" / dataset / "forecasting" / "lightning_logs" / "version_0" / "metrics.csv"
                if not baseline_path.exists():
                    baseline_path = self.baseline_dir / dataset / "forecasting" / "lightning_logs" / "version_0" / "metrics.csv"
            
            # Load control from tsdiff_deepar
            control_path = None
            if dataset in self.datasets_with_lags:
                control_path = self.control_dir / "with_lags" / dataset / "forecasting" / "lightning_logs" / "version_0" / "metrics.csv"
            else:
                control_path = self.control_dir / "no_lags" / dataset / "forecasting" / "lightning_logs" / "version_0" / "metrics.csv"
            
            # Load CRPS data
            baseline_crps = self.load_validation_crps(baseline_path) if baseline_path and baseline_path.exists() else None
            control_crps = self.load_validation_crps(control_path) if control_path and control_path.exists() else None
            
            if baseline_crps is not None or control_crps is not None:
                datasets_crps_data[dataset] = {'baseline': baseline_crps, 'control': control_crps}
            
            # Load Training Loss data
            baseline_loss = self.load_training_loss(baseline_path) if baseline_path and baseline_path.exists() else None
            control_loss = self.load_training_loss(control_path) if control_path and control_path.exists() else None
            
            if baseline_loss is not None or control_loss is not None:
                datasets_loss_data[dataset] = {'baseline': baseline_loss, 'control': control_loss}
        
        # ========== Plot CRPS curves ==========
        logger.info("  Generating Validation CRPS curves...")
        for dataset_name, data in datasets_crps_data.items():
            fig, ax = plt.subplots(figsize=(10, 6))
            
            baseline_df = data['baseline']
            control_df = data['control']
            
            if baseline_df is not None and len(baseline_df) > 0:
                ax.plot(baseline_df['step'], baseline_df['val_CRPS'],
                       label='Baseline (No Control)', color='#e74c3c', linewidth=2, alpha=0.8)
            
            if control_df is not None and len(control_df) > 0:
                ax.plot(control_df['step'], control_df['val_CRPS'],
                       label='With ControlNet', color='#3498db', linewidth=2, alpha=0.8)
            
            ax.set_xlabel('Training Steps')
            ax.set_ylabel('Validation CRPS (Lower is Better)')
            ax.set_title(f'Validation CRPS: {dataset_name.replace("_", " ").title()}')
            ax.legend()
            ax.grid(alpha=0.3)
            
            plt.tight_layout()
            safe_name = dataset_name.replace('_', '-')
            plt.savefig(crps_dir / f'{safe_name}_val_crps.png', bbox_inches='tight', dpi=300)
            plt.close()
        
        # ========== Plot Training Loss curves ==========
        logger.info("  Generating Training Denoiser Loss curves...")
        for dataset_name, data in datasets_loss_data.items():
            fig, ax = plt.subplots(figsize=(10, 6))
            
            baseline_df = data['baseline']
            control_df = data['control']
            
            if baseline_df is not None and len(baseline_df) > 0:
                ax.plot(baseline_df['step'], baseline_df['train_loss'],
                       label='Baseline (No Control)', color='#e74c3c', linewidth=2, alpha=0.8)
            
            if control_df is not None and len(control_df) > 0:
                ax.plot(control_df['step'], control_df['train_loss'],
                       label='With ControlNet', color='#3498db', linewidth=2, alpha=0.8)
            
            ax.set_xlabel('Training Steps')
            ax.set_ylabel('Training Denoiser Loss (Lower is Better)')
            ax.set_title(f'Training Denoiser Loss: {dataset_name.replace("_", " ").title()}')
            ax.legend()
            ax.grid(alpha=0.3)
            
            plt.tight_layout()
            safe_name = dataset_name.replace('_', '-')
            plt.savefig(loss_dir / f'{safe_name}_train_loss.png', bbox_inches='tight', dpi=300)
            plt.close()
        
        # ========== Plot CRPS grid ==========
        logger.info("  Generating Validation CRPS grid...")
        n_datasets = len(datasets_crps_data)
        if n_datasets > 0:
        n_cols = 3
        n_rows = (n_datasets + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
        axes = axes.flatten() if n_datasets > 1 else [axes]
        
            for idx, (dataset_name, data) in enumerate(datasets_crps_data.items()):
                ax = axes[idx]
                baseline_df = data['baseline']
                control_df = data['control']
                
                if baseline_df is not None and len(baseline_df) > 0:
                    ax.plot(baseline_df['step'], baseline_df['val_CRPS'],
                           label='Baseline', color='#e74c3c', linewidth=1.5, alpha=0.8)
                
                if control_df is not None and len(control_df) > 0:
                    ax.plot(control_df['step'], control_df['val_CRPS'],
                           label='ControlNet', color='#3498db', linewidth=1.5, alpha=0.8)
                
                ax.set_xlabel('Training Steps', fontsize=9)
                ax.set_ylabel('Validation CRPS', fontsize=9)
                ax.set_title(dataset_name.replace('_', ' ').title(), fontsize=10)
                ax.legend(fontsize=8)
                ax.grid(alpha=0.3)
            
            # Hide unused subplots
            for idx in range(n_datasets, len(axes)):
                axes[idx].axis('off')
            
            plt.suptitle('Validation CRPS: Baseline vs ControlNet', fontsize=14, fontweight='bold', y=1.00)
            plt.tight_layout()
            plt.savefig(crps_dir / 'all_datasets_val_crps.png', bbox_inches='tight', dpi=300)
            plt.close()
        
        # ========== Plot Training Loss grid ==========
        logger.info("  Generating Training Denoiser Loss grid...")
        n_datasets = len(datasets_loss_data)
        if n_datasets > 0:
            n_cols = 3
            n_rows = (n_datasets + n_cols - 1) // n_cols
            
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
            axes = axes.flatten() if n_datasets > 1 else [axes]
            
            for idx, (dataset_name, data) in enumerate(datasets_loss_data.items()):
            ax = axes[idx]
            baseline_df = data['baseline']
            control_df = data['control']
            
            if baseline_df is not None and len(baseline_df) > 0:
                ax.plot(baseline_df['step'], baseline_df['train_loss'],
                       label='Baseline', color='#e74c3c', linewidth=1.5, alpha=0.8)
            
            if control_df is not None and len(control_df) > 0:
                ax.plot(control_df['step'], control_df['train_loss'],
                       label='ControlNet', color='#3498db', linewidth=1.5, alpha=0.8)
            
            ax.set_xlabel('Training Steps', fontsize=9)
            ax.set_ylabel('Training Loss', fontsize=9)
            ax.set_title(dataset_name.replace('_', ' ').title(), fontsize=10)
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)
        
        # Hide unused subplots
        for idx in range(n_datasets, len(axes)):
            axes[idx].axis('off')
        
            plt.suptitle('Training Denoiser Loss: Baseline vs ControlNet', fontsize=14, fontweight='bold', y=1.00)
        plt.tight_layout()
            plt.savefig(loss_dir / 'all_datasets_train_loss.png', bbox_inches='tight', dpi=300)
        plt.close()
        
        logger.info(f"✓ Validation CRPS curves saved to validation_crps_curves/")
        logger.info(f"✓ Training Denoiser Loss curves saved to validation_loss_curves/")
    
    def generate_visualizations(self, df: pd.DataFrame, summary_stats: Dict, output_dir: Path):
        """Generate all visualizations"""
        logger.info("\n" + "=" * 80)
        logger.info("Generating Visualizations")
        logger.info("=" * 80)
        
        # Create plots directory
        plots_dir = output_dir / "plots"
        plots_dir.mkdir(exist_ok=True)
        
        # Generate plots
        self.plot_results_table(df, plots_dir)
        self.plot_improvement_percentages(df, plots_dir)
        self.plot_validation_curves(plots_dir)
        
        logger.info(f"✓ All plots saved to: {plots_dir}")
    
    def run(self, output_dir: Path):
        """Run the complete ablation study"""
        logger.info("=" * 80)
        logger.info("STARTING COMPREHENSIVE ABLATION STUDY")
        logger.info("=" * 80)
        logger.info(f"Experiments Directory: {self.experiments_dir}")
        logger.info(f"Output Directory: {output_dir}")
        
        # Step 1: Collect baseline results
        baseline_results = self.collect_baseline_results()
        
        # Step 2: Collect control experiment results
        control_results = self.collect_control_results()
        
        # Step 3: Prepare control results for comparison
        best_control_results = self.prepare_control_results(control_results)
        
        # Step 4: Compute improvements
        comparison_df = self.compute_improvements(baseline_results, best_control_results)
        
        # Step 5: Generate summary tables
        crps_table, summary_stats = self.generate_summary_tables(comparison_df, output_dir)
        
        # Check if we have valid results
        if crps_table is None or summary_stats is None:
            logger.error("\n" + "=" * 80)
            logger.error("ABLATION STUDY FAILED - No valid comparison data")
            logger.error("=" * 80)
            return
        
        # Step 6: Print summary
        self.print_summary(comparison_df, summary_stats)
        
        # Step 7: Generate LaTeX table
        self.generate_latex_table(comparison_df, output_dir)
        
        # Step 8: Generate documentation
        self.generate_documentation(comparison_df, summary_stats, output_dir)
        
        # Step 9: Generate visualizations
        self.generate_visualizations(comparison_df, summary_stats, output_dir)
        
        # Step 10: Save complete results
        complete_results = {
            'timestamp': datetime.now().isoformat(),
            'baseline_results': {k: {'metrics': v['metrics'], 'path': v['path']} 
                                for k, v in baseline_results.items()},
            'best_control_results': {k: {'metrics': v['metrics'], 'experiment': v['experiment'], 'path': v['path']} 
                                    for k, v in best_control_results.items()},
            'summary_statistics': summary_stats,
        }
        
        complete_file = output_dir / "complete_ablation_results.json"
        with open(complete_file, 'w') as f:
            json.dump(complete_results, f, indent=2)
        logger.info(f"\n✓ Complete results saved to: {complete_file}")
        
        logger.info("\n" + "=" * 80)
        logger.info("ABLATION STUDY COMPLETE")
        logger.info("=" * 80)
        logger.info(f"All results saved to: {output_dir}")
        logger.info("")
        logger.info("Generated files:")
        logger.info("  Data files:")
        logger.info("    - baseline_vs_control_crps.csv")
        logger.info("    - crps_comparison.csv")
        logger.info("    - all_metrics_comparison.csv")
        logger.info("    - summary_statistics.json")
        logger.info("    - complete_ablation_results.json")
        logger.info("  Documentation:")
        logger.info("    - ABLATION_STUDY.txt")
        logger.info("    - baseline_vs_control_table.txt")
        logger.info("    - ablation_table.tex")
        logger.info("  Visualizations (in plots/):")
        logger.info("    - results_table.png")
        logger.info("    - improvement_percentages.png")
        logger.info("    - validation_crps_curves/ (Validation CRPS comparison)")
        logger.info("    - validation_loss_curves/ (Training Denoiser Loss comparison)")


def main():
    parser = argparse.ArgumentParser(
        description="Run comprehensive ablation study comparing TSDiff with and without ControlNet",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example usage:
  python analyze_ablation_study.py \\
      --experiments-dir ./experiments \\
      --output-dir ./ablation_results
        """
    )
    parser.add_argument(
        "--experiments-dir",
        type=str,
        default="./experiments",
        help="Path to experiments directory"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./ablation_results",
        help="Path to output directory for results"
    )
    
    args = parser.parse_args()
    
    experiments_dir = Path(args.experiments_dir)
    output_dir = Path(args.output_dir)
    
    if not experiments_dir.exists():
        logger.error(f"Experiments directory not found: {experiments_dir}")
        return
    
    # Run ablation study
    study = AblationStudy(experiments_dir)
    study.run(output_dir)


if __name__ == "__main__":
    main()

