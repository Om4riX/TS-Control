#!/usr/bin/env python3
"""
Ablation study script for TSdiff and TSTR experiments.
Extracts CRPS metrics and creates comparison tables and visualizations.
"""

import os
import re
import yaml
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple, Optional

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10


def parse_experiment_name(exp_name: str) -> Dict[str, any]:
    """Parse experiment directory name to extract configuration."""
    config = {
        'control_model': None,
        'quantiles': None,
        'control_epochs': None,
        'is_median': False
    }
    
    if 'quantiles_' in exp_name:
        quantiles_match = re.search(r'quantiles_\[([^\]]+)\]', exp_name)
        if quantiles_match:
            quantiles_str = quantiles_match.group(1)
            quantiles = [float(q.strip()) for q in quantiles_str.split(',')]
            config['quantiles'] = quantiles
            config['is_median'] = len(quantiles) == 1 and quantiles[0] == 0.5
    
    if 'control' in exp_name:
        control_match = re.search(r'control(\d+)', exp_name)
        if control_match:
            config['control_epochs'] = int(control_match.group(1))
    
    if '_deepar' in exp_name:
        config['control_model'] = 'DeepAR'
    elif '_tft' in exp_name:
        config['control_model'] = 'TFT'
    
    return config


def get_experiment_description(config: Dict) -> str:
    """Generate experiment description in the required format."""
    model = config['control_model'] or 'Unknown'
    epochs = config['control_epochs'] or 'Unknown'
    
    if config['is_median']:
        desc = f"({model} - {epochs} epoch - median)"
    else:
        quantiles_str = ','.join([str(q) for q in config['quantiles']])
        desc = f"({model} - {epochs} epoch - multi-quantile [{quantiles_str}])"
    
    return desc


def extract_crps_from_yaml(yaml_path: Path) -> Optional[float]:
    """Extract CRPS (mean_wQuantileLoss) from results YAML file."""
    try:
        with open(yaml_path, 'r') as f:
            data = yaml.safe_load(f)
            if 'metrics' in data and len(data['metrics']) > 0:
                return data['metrics'][0].get('mean_wQuantileLoss')
    except Exception as e:
        print(f"Error reading {yaml_path}: {e}")
    return None


def find_best_crps_from_results_dir(results_dir: Path) -> Optional[float]:
    """Find best CRPS from all YAML files in results directory."""
    best_crps = None
    if results_dir.exists():
        for yaml_file in results_dir.glob("*.yaml"):
            if 'best_crps' in yaml_file.name or 'crps' in yaml_file.name.lower():
                crps = extract_crps_from_yaml(yaml_file)
                if crps is not None:
                    if best_crps is None or crps < best_crps:
                        best_crps = crps
    return best_crps


def collect_tsdiff_baseline_results(base_dir: Path) -> Dict[str, float]:
    """Collect baseline CRPS results."""
    baseline_results = {}
    baseline_exp_dir = base_dir / "experiments" / "tsdiff_baseline"
    
    if not baseline_exp_dir.exists():
        return baseline_results
    
    for exp_dir in baseline_exp_dir.iterdir():
        if exp_dir.is_dir():
            for dataset_dir in exp_dir.iterdir():
                if dataset_dir.is_dir():
                    results_dirs = [
                        dataset_dir / "forecasting" / "lightning_logs" / "version_0" / "results",
                        dataset_dir / "forecasting" / "lightning_logs" / "version_0" / "results_midpoint",
                        dataset_dir / "forecasting" / "lightning_logs" / "version_0" / "results_final"
                    ]
                    
                    dataset_name = dataset_dir.name
                    best_crps = None
                    
                    for results_dir in results_dirs:
                        if results_dir.exists():
                            crps = find_best_crps_from_results_dir(results_dir)
                            if crps is not None:
                                if best_crps is None or crps < best_crps:
                                    best_crps = crps
                    
                    if best_crps is not None:
                        baseline_results[dataset_name] = best_crps
                        print(f"Baseline {dataset_name}: CRPS = {best_crps:.6f}")
    
    return baseline_results


def collect_tsdiff_control_results(base_dir: Path) -> List[Tuple[str, Dict[str, float]]]:
    """Collect control experiment results. Returns list of (description, {dataset: crps})."""
    control_results = []
    control_exp_dir = base_dir / "experiments" / "tsdiff_with_control"
    
    if not control_exp_dir.exists():
        return control_results
    
    for exp_dir in sorted(control_exp_dir.iterdir()):
        if not exp_dir.is_dir():
            continue
        
        config = parse_experiment_name(exp_dir.name)
        exp_description = get_experiment_description(config)
        
        dataset_results = {}
        
        for dataset_dir in exp_dir.iterdir():
            if not dataset_dir.is_dir():
                continue
            
            dataset_name = dataset_dir.name
            version_dir = dataset_dir / "forecasting" / "lightning_logs" / "version_0"
            
            if not version_dir.exists():
                dataset_results[dataset_name] = None
                continue
            
            best_crps = None
            
            for results_subdir in ['results', 'results_midpoint', 'results_final']:
                results_dir = version_dir / results_subdir
                crps = find_best_crps_from_results_dir(results_dir)
                if crps is not None:
                    if best_crps is None or crps < best_crps:
                        best_crps = crps
            
            dataset_results[dataset_name] = best_crps if best_crps is not None else None
        
        control_results.append((exp_description, dataset_results))
    
    return control_results


def create_tsdiff_ablation_table(baseline_results: Dict[str, float],
                                  control_results: List[Tuple[str, Dict[str, float]]],
                                  output_path: Path):
    """Create ablation study table for TSdiff experiments."""
    all_datasets = set(baseline_results.keys())
    for _, dataset_results in control_results:
        all_datasets.update(dataset_results.keys())
    
    all_datasets = sorted(all_datasets)
    
    data = []
    
    baseline_row = {'Experiment': 'Baseline'}
    for dataset in all_datasets:
        baseline_row[dataset] = baseline_results.get(dataset, '-')
    data.append(baseline_row)
    
    for exp_description, dataset_results in control_results:
        row = {'Experiment': f'Control-TS\n{exp_description}'}
        for dataset in all_datasets:
            crps = dataset_results.get(dataset)
            if crps is not None:
                row[dataset] = crps
            else:
                row[dataset] = '-'
        data.append(row)
    
    df = pd.DataFrame(data)
    df = df.set_index('Experiment')
    
    csv_path = output_path / "tsdiff_ablation_table.csv"
    df.to_csv(csv_path)
    print(f"Saved ablation table to {csv_path}")
    
    return df, all_datasets


def create_experiment_crps_graphs(base_dir: Path, baseline_results: Dict[str, float],
                                   control_results: List[Tuple[str, Dict[str, float]]],
                                   output_path: Path):
    """Create CRPS comparison graphs only for experiments with best CRPS per dataset."""
    ablation_table_path = output_path / "tsdiff_ablation_table.csv"
    
    if not ablation_table_path.exists():
        print("Ablation table not found, skipping graph creation")
        return
    
    df = pd.read_csv(ablation_table_path, index_col=0)
    
    best_experiments = {}
    for dataset in df.columns:
        best_value = None
        best_exp = None
        
        for exp_name in df.index:
            val = df.loc[exp_name, dataset]
            if val != '-' and not (isinstance(val, float) and pd.isna(val)):
                try:
                    num_val = float(val)
                    if best_value is None or num_val < best_value:
                        best_value = num_val
                        best_exp = exp_name
                except:
                    pass
        
        if best_exp and best_exp != 'Baseline':
            if best_exp not in best_experiments:
                best_experiments[best_exp] = []
            best_experiments[best_exp].append(dataset)
    
    control_exp_dir = base_dir / "experiments" / "tsdiff_with_control"
    baseline_exp_dir = base_dir / "experiments" / "tsdiff_baseline"
    
    if not control_exp_dir.exists():
        return
    
    baseline_metrics = {}
    if baseline_exp_dir.exists():
        for exp_dir in baseline_exp_dir.iterdir():
            if exp_dir.is_dir():
                for dataset_dir in exp_dir.iterdir():
                    if dataset_dir.is_dir():
                        dataset_name = dataset_dir.name
                        version_dir = dataset_dir / "forecasting" / "lightning_logs" / "version_0"
                        if version_dir.exists():
                            baseline_csv = version_dir / "metrics.csv"
                            if baseline_csv.exists():
                                try:
                                    baseline_df = pd.read_csv(baseline_csv)
                                    if 'val_CRPS' in baseline_df.columns:
                                        baseline_metrics[dataset_name] = baseline_df
                                except Exception as e:
                                    print(f"Error reading baseline metrics for {dataset_name}: {e}")
    
    for exp_dir in sorted(control_exp_dir.iterdir()):
        if not exp_dir.is_dir():
            continue
        
        config = parse_experiment_name(exp_dir.name)
        exp_description = get_experiment_description(config)
        safe_exp_name = re.sub(r'[^\w\s-]', '', exp_dir.name).strip().replace(' ', '_')
        
        exp_name_in_table = f"Control-TS\n{exp_description}"
        
        if exp_name_in_table not in best_experiments:
            continue
        
        datasets_to_plot = best_experiments[exp_name_in_table]
        exp_output_dir = output_path / "experiment_graphs" / safe_exp_name
        exp_output_dir.mkdir(parents=True, exist_ok=True)
        
        for dataset_dir in exp_dir.iterdir():
            if not dataset_dir.is_dir():
                continue
            
            dataset_name = dataset_dir.name
            if dataset_name not in datasets_to_plot:
                continue
            
            version_dir = dataset_dir / "forecasting" / "lightning_logs" / "version_0"
            
            if not version_dir.exists():
                continue
            
            metrics_csv = version_dir / "metrics.csv"
            if not metrics_csv.exists():
                continue
            
            try:
                df_metrics = pd.read_csv(metrics_csv)
                if 'val_CRPS' not in df_metrics.columns:
                    continue
                
                control_crps_values = df_metrics['val_CRPS'].dropna()
                if len(control_crps_values) == 0:
                    continue
                
                control_epochs = df_metrics.loc[control_crps_values.index, 'epoch'].values if 'epoch' in df_metrics.columns else range(len(control_crps_values))
                
                best_checkpoint_epoch = None
                best_checkpoint_crps = None
                
                for results_subdir in ['results', 'results_midpoint', 'results_final']:
                    results_dir = version_dir / results_subdir
                    if results_dir.exists():
                        for yaml_file in results_dir.glob("*best*.yaml"):
                            try:
                                with open(yaml_file, 'r') as f:
                                    data = yaml.safe_load(f)
                                    checkpoint_path = data.get('checkpoint_path', '')
                                    if 'epoch' in checkpoint_path:
                                        epoch_match = re.search(r'epoch(\d+)', checkpoint_path)
                                        if epoch_match:
                                            epoch_num = int(epoch_match.group(1))
                                            crps = data.get('metrics', [{}])[0].get('mean_wQuantileLoss')
                                            if crps is not None:
                                                if best_checkpoint_crps is None or crps < best_checkpoint_crps:
                                                    best_checkpoint_crps = crps
                                                    best_checkpoint_epoch = epoch_num
                            except Exception as e:
                                continue
                
                fig, ax = plt.subplots(figsize=(10, 6))
                
                ax.plot(control_epochs, control_crps_values.values, label='Control-TS', linewidth=2, marker='o', markersize=3, color='#2196F3')
                
                if best_checkpoint_epoch is not None:
                    epoch_idx = None
                    for i, epoch in enumerate(control_epochs):
                        if epoch == best_checkpoint_epoch:
                            epoch_idx = i
                            break
                    
                    if epoch_idx is not None and epoch_idx < len(control_crps_values):
                        best_crps_val = control_crps_values.iloc[epoch_idx]
                        ax.scatter([best_checkpoint_epoch], [best_crps_val], 
                                 s=200, color='gold', marker='*', 
                                 edgecolors='black', linewidths=2, zorder=5,
                                 label=f'Best Checkpoint (epoch {best_checkpoint_epoch})')
                
                if dataset_name in baseline_metrics:
                    baseline_df = baseline_metrics[dataset_name]
                    baseline_crps_values = baseline_df['val_CRPS'].dropna()
                    if len(baseline_crps_values) > 0:
                        baseline_epochs = baseline_df.loc[baseline_crps_values.index, 'epoch'].values if 'epoch' in baseline_df.columns else range(len(baseline_crps_values))
                        ax.plot(baseline_epochs, baseline_crps_values.values, label='Baseline', linewidth=2, marker='s', markersize=3, color='r', linestyle='--', alpha=0.8)
                
                ax.set_xlabel('Epoch', fontweight='bold')
                ax.set_ylabel('CRPS (lower is better)', fontweight='bold')
                ax.set_title(f'{dataset_name}\n{exp_description}', fontweight='bold')
                ax.legend()
                ax.grid(True, alpha=0.3)
                
                plt.tight_layout()
                plot_path = exp_output_dir / f"{dataset_name}_crps_comparison.png"
                plt.savefig(plot_path, dpi=300, bbox_inches='tight')
                plt.close()
                
                print(f"Saved graph to {plot_path}")
                
            except Exception as e:
                print(f"Error creating graph for {dataset_name} in {exp_dir.name}: {e}")


def collect_tstr_results(base_dir: Path) -> Dict[str, Dict[str, List[float]]]:
    """Collect TSTR experiment results. Returns {experiment_type: {dataset: [crps1, crps2, crps3]}}."""
    tstr_results = {
        'Baseline': defaultdict(list),
        'Control-TS': defaultdict(list)
    }
    
    results_dir = base_dir / "results"
    
    if not results_dir.exists():
        return tstr_results
    
    for tstr_dir in sorted(results_dir.iterdir()):
        if not tstr_dir.is_dir() or not tstr_dir.name.startswith('tstr_'):
            continue
        
        is_baseline = 'baseline' in tstr_dir.name
        is_control = 'control' in tstr_dir.name
        
        if not (is_baseline or is_control):
            continue
        
        exp_type = 'Baseline' if is_baseline else 'Control-TS'
        
        for dataset_dir in sorted(tstr_dir.iterdir()):
            if not dataset_dir.is_dir():
                continue
            
            dataset_name = dataset_dir.name
            results_yaml = None
            
            for subdir in dataset_dir.rglob("results.yaml"):
                results_yaml = subdir
                break
            
            if results_yaml and results_yaml.exists():
                try:
                    with open(results_yaml, 'r') as f:
                        data = yaml.safe_load(f)
                        if 'metrics' in data and len(data['metrics']) > 0:
                            crps = data['metrics'][0].get('tstr_metrics', {}).get('mean_wQuantileLoss')
                            if crps is not None:
                                tstr_results[exp_type][dataset_name].append(crps)
                except Exception as e:
                    print(f"Error reading {results_yaml}: {e}")
    
    return tstr_results


def create_tstr_ablation_table(tstr_results: Dict[str, Dict[str, List[float]]], output_path: Path):
    """Create ablation study table for TSTR experiments."""
    all_datasets = set()
    for exp_results in tstr_results.values():
        all_datasets.update(exp_results.keys())
    
    all_datasets = sorted(all_datasets)
    
    data = []
    
    for exp_type in ['Baseline', 'Control-TS']:
        row = {'Experiment': exp_type}
        for dataset in all_datasets:
            crps_list = tstr_results[exp_type].get(dataset, [])
            if len(crps_list) == 0:
                row[dataset] = '-'
            else:
                row[dataset] = '\n'.join([str(val) for val in crps_list])
        data.append(row)
    
    df = pd.DataFrame(data)
    df = df.set_index('Experiment')
    
    csv_path = output_path / "tstr_ablation_table.csv"
    df.to_csv(csv_path)
    print(f"Saved TSTR ablation table to {csv_path}")
    
    return df


def wrap_text(text, max_width=40):
    """Wrap text to fit within max_width characters."""
    if '\n' in text:
        return text
    
    words = text.split(' ')
    lines = []
    current_line = []
    current_length = 0
    
    for word in words:
        word_length = len(word)
        if current_length + word_length + len(current_line) <= max_width:
            current_line.append(word)
            current_length += word_length
        else:
            if current_line:
                lines.append(' '.join(current_line))
            current_line = [word]
            current_length = word_length
    
    if current_line:
        lines.append(' '.join(current_line))
    
    return '\n'.join(lines) if len(lines) > 1 else text


def create_table_image(csv_path: Path, output_path: Path, title: str = "Ablation Study Table"):
    """Create a formal table image from CSV file."""
    df = pd.read_csv(csv_path, index_col=0)
    
    num_cols = len(df.columns) + 1
    num_rows = len(df) + 1
    
    is_tstr = 'tstr' in csv_path.stem.lower()
    
    if is_tstr:
        exp_col_width = 0.2
        data_col_width = (1.0 - exp_col_width) / len(df.columns)
        fig_width = max(24, num_cols * 1.5)
    else:
        exp_col_width = 0.35
        data_col_width = (1.0 - exp_col_width) / len(df.columns)
        fig_width = max(20, num_cols * 1.2)
    
    fig_height = max(12, num_rows * 0.7)
    
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis('tight')
    ax.axis('off')
    
    table_data = []
    for idx, row in df.iterrows():
        exp_text = str(idx)
        exp_text = wrap_text(exp_text, max_width=35)
        row_data = [exp_text]
        for col in df.columns:
            val = row[col]
            if val == '-' or (isinstance(val, float) and pd.isna(val)):
                row_data.append('-')
            elif isinstance(val, str) and '\n' in val:
                row_data.append(val)
            else:
                try:
                    num_val = float(val)
                    row_data.append(f'{num_val:.6f}')
                except:
                    row_data.append(str(val))
        table_data.append(row_data)
    
    columns = ['Experiment'] + [col.replace('_', ' ').title() for col in df.columns]
    
    table = ax.table(cellText=table_data,
                     colLabels=columns,
                     cellLoc='center',
                     loc='center',
                     bbox=[0, 0, 1, 1])
    
    table.auto_set_font_size(False)
    
    for i in range(len(columns)):
        table[(0, i)].set_facecolor('#2E7D32')
        table[(0, i)].set_text_props(weight='bold', color='white', fontsize=9)
        table[(0, i)].set_edgecolor('white')
        table[(0, i)].set_linewidth(1.5)
    
    is_tstr = 'tstr' in csv_path.stem.lower()
    
    bold_cells = {}  # (row, col) -> should be bold
    
    if is_tstr:
        for col_idx, col_name in enumerate(df.columns, start=1):
            baseline_values = []
            control_values = []
            
            baseline_row_idx = None
            control_row_idx = None
            
            for row_idx, (idx_name, _) in enumerate(df.iterrows(), start=1):
                if 'Baseline' in str(idx_name):
                    baseline_row_idx = row_idx
                    val_str = str(df.loc[idx_name, col_name])
                    baseline_values = []
                    for v in val_str.split('\n'):
                        v = v.strip()
                        if v and v != '-':
                            try:
                                baseline_values.append(float(v))
                            except:
                                pass
                elif 'Control-TS' in str(idx_name):
                    control_row_idx = row_idx
                    val_str = str(df.loc[idx_name, col_name])
                    control_values = []
                    for v in val_str.split('\n'):
                        v = v.strip()
                        if v and v != '-':
                            try:
                                control_values.append(float(v))
                            except:
                                pass
            
            if baseline_row_idx and control_row_idx and len(baseline_values) == len(control_values) and len(baseline_values) > 0:
                for i in range(len(baseline_values)):
                    if baseline_values[i] < control_values[i]:
                        bold_cells[(baseline_row_idx, col_idx)] = True
                    elif control_values[i] < baseline_values[i]:
                        bold_cells[(control_row_idx, col_idx)] = True
    else:
        for col_idx, col_name in enumerate(df.columns, start=1):
            best_value = None
            best_row_idx = None
            
            for row_idx, (idx_name, _) in enumerate(df.iterrows(), start=1):
                val = df.loc[idx_name, col_name]
                if val != '-' and not (isinstance(val, float) and pd.isna(val)):
                    try:
                        if isinstance(val, str) and '\n' in val:
                            num_val = float(val.split('\n')[0].strip())
                        else:
                            num_val = float(val)
                        
                        if best_value is None or num_val < best_value:
                            best_value = num_val
                            best_row_idx = row_idx
                    except:
                        pass
            
            if best_row_idx is not None:
                bold_cells[(best_row_idx, col_idx)] = True
    
    for (row_idx, col_idx), _ in bold_cells.items():
        table[(row_idx, col_idx)].set_text_props(fontsize=7, weight='bold')
    
    for i in range(1, len(table_data) + 1):
        for j in range(len(columns)):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#f5f5f5')
            else:
                table[(i, j)].set_facecolor('white')
            table[(i, j)].set_edgecolor('#cccccc')
            table[(i, j)].set_linewidth(1)
            
            if j == 0:
                if table[(i, j)].get_text().get_weight() != 'bold':
                    table[(i, j)].set_text_props(fontsize=7)
            else:
                if table[(i, j)].get_text().get_weight() != 'bold':
                    table[(i, j)].set_text_props(fontsize=7)
    
    for i in range(len(table_data) + 1):
        for j in range(len(columns)):
            cell = table[(i, j)]
            if j == 0:
                cell.set_width(exp_col_width)
                cell_text = str(table_data[i-1][0] if i > 0 else columns[0])
                num_lines = cell_text.count('\n') + 1
                cell.set_height(max(0.12, 0.1 * num_lines))
            else:
                cell.set_width(data_col_width)
                cell.set_height(0.1)
    
    table[(0, 0)].set_text_props(weight='bold', color='white', fontsize=9)
    
    plt.title(title, fontsize=16, fontweight='bold', pad=20, y=0.98)
    
    png_path = output_path / f"{csv_path.stem}.png"
    plt.savefig(png_path, dpi=300, bbox_inches='tight', facecolor='white', pad_inches=0.2)
    plt.close()
    print(f"Saved table image to {png_path}")


def main():
    base_dir = Path(__file__).parent.parent
    output_dir = base_dir / "ablation_studies"
    output_dir.mkdir(exist_ok=True)
    
    print("Collecting TSdiff baseline results...")
    baseline_results = collect_tsdiff_baseline_results(base_dir)
    print(f"Found baseline results for {len(baseline_results)} datasets")
    
    print("\nCollecting TSdiff control results...")
    control_results = collect_tsdiff_control_results(base_dir)
    print(f"Found {len(control_results)} control experiments")
    
    if baseline_results and control_results:
        print("\nCreating TSdiff ablation table...")
        df, datasets = create_tsdiff_ablation_table(baseline_results, control_results, output_dir)
        
        print("\nCreating TSdiff table image...")
        create_table_image(output_dir / "tsdiff_ablation_table.csv", output_dir, "TSdiff Ablation Study")
        
        print("\nCreating CRPS comparison graphs for each experiment...")
        create_experiment_crps_graphs(base_dir, baseline_results, control_results, output_dir)
    
    print("\nCollecting TSTR results...")
    tstr_results = collect_tstr_results(base_dir)
    print(f"Found TSTR results: Baseline={len(tstr_results['Baseline'])} datasets, Control-TS={len(tstr_results['Control-TS'])} datasets")
    
    if tstr_results:
        print("\nCreating TSTR ablation table...")
        tstr_df = create_tstr_ablation_table(tstr_results, output_dir)
        
        print("\nCreating TSTR table image...")
        create_table_image(output_dir / "tstr_ablation_table.csv", output_dir, "TSTR Ablation Study")
    
    print("\nAblation studies complete!")


if __name__ == "__main__":
    main()
