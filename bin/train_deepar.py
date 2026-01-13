#!/usr/bin/env python3
"""Train DeepAR model to use as control net for TSDiff"""
import argparse
import yaml
import pickle
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from gluonts.torch.model.deepar import DeepAREstimator
from gluonts.transform import Chain, AddObservedValuesIndicator
from gluonts.dataset.field_names import FieldName
from gluonts.evaluation import make_evaluation_predictions
from gluonts.model.predictor import Predictor
from uncond_ts_diff.dataset import get_gts_dataset
from uncond_ts_diff.utils import ScaleAndAddMeanFeature
from pytorch_lightning.loggers import CSVLogger

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', type=str, required=True)
    parser.add_argument('-o', '--base_out_dir', type=str, required=True, help='Output directory')
    parser.add_argument('--gpu', type=int, default=0, help='GPU device number (e.g., 0 for cuda:0, 1 for cuda:1)')
    args = parser.parse_args()
    
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    dataset_name = config['dataset']
    setup = config['setup']
    normalization = config['normalization']
    use_validation = config['use_validation_set']
    
    print(f"Training DeepAR model for {dataset_name}")
    print(f"Using {normalization} scaling")
    print(f"Validation: {use_validation}")
    print(f"GPU: cuda:{args.gpu}")
    
    # Load dataset
    dataset = get_gts_dataset(dataset_name)
    
    # Setup output directory structure
    base_dir = Path(args.base_out_dir) / dataset_name / setup
    base_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Creating transformation with external scaling using {normalization}")

    transform = Chain([
        ScaleAndAddMeanFeature(
            target_field=FieldName.TARGET,
            output_field="scale",
            prediction_length=config['prediction_length'],
            use_full_data_for_scale=True,  # Scale using all available data
        ),
        AddObservedValuesIndicator(
            target_field=FieldName.TARGET,
            output_field=FieldName.OBSERVED_VALUES,
        ),
    ])
    
    # Create CSV logger for metrics tracking
    csv_logger = CSVLogger(
        save_dir=str(base_dir),
        name='lightning_logs',
        version=0,
    )
    
    max_epochs = config.get('max_epochs', 200)
    estimator = DeepAREstimator(
        freq=config['freq'],
        prediction_length=config['prediction_length'],
        context_length=config['context_length'],
        num_layers=2,
        hidden_size=40,
        dropout_rate=0.1,
        num_parallel_samples=100,
        patience=200,
        lr=config['lr'],
        batch_size=32,
        num_batches_per_epoch=100,
        scaling=False,  # Disable built-in scaling since we're using external scaling
        trainer_kwargs=dict(
            max_epochs=max_epochs, 
            accelerator='gpu', 
            devices=[args.gpu],
            default_root_dir=str(base_dir),
            logger=csv_logger,
        )
    )
    
    # Apply transformation to datasets (external scaling + observed values indicator)
    print("Applying transformation to training data (scaling all data)...")
    transformed_train = transform.apply(dataset.train, is_train=True)
    
    # Train with or without validation
    print(f"Training DeepAR for {max_epochs} epochs...")
    if use_validation:
        print("Using validation set for model selection")
        print("Applying transformation to validation data (scaling all data)...")
        transformed_test = transform.apply(dataset.test, is_train=False)
        print("\n🔄 Training with validation-based checkpoint selection...")
        print("   (Using external scaling: all data scaled with use_full_data_for_scale=True)")
        predictor = estimator.train(
            training_data=transformed_train,
            validation_data=transformed_test,  # Use test as validation for checkpoint selection
        )
        print("\n✓ Training complete - best model automatically loaded based on validation loss")
        print(f"  Checkpoints saved to: {base_dir}/lightning_logs/version_0/checkpoints/")
    else:
        print("Training without validation (will save final model)")
        predictor = estimator.train(transformed_train)
        print("\n✓ Training complete - using final model (no validation)")
    
    # Save predictor checkpoint (this serializes the best/final model)
    ckpt_path = base_dir / 'deepar_checkpoint'
    ckpt_path.mkdir(parents=True, exist_ok=True)
    print(f"\n💾 Serializing {'best' if use_validation else 'final'} model to: {ckpt_path}")
    predictor.serialize(ckpt_path)
    print(f"✓ Model serialized successfully")
    
    # Save config for later
    control_net_config = {
        'freq': config['freq'],
        'prediction_length': config['prediction_length'],
        'context_length': config['context_length'],
        'dataset': dataset_name,
        'setup': setup,
        'normalization': normalization,
        'num_parallel_samples': 100,
    }
    with open(ckpt_path / 'control_net_config.pkl', 'wb') as f:
        pickle.dump(control_net_config, f)
    
    # Generate validation plots from the best checkpoint
    print(f"\n📊 Generating validation plots...")
    plots_dir = base_dir / 'lightning_logs' / 'version_0' / 'validation_plots' # It is okay being hardcoded here, since we use timestamp as a unique index
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    # Load the saved predictor (best checkpoint)
    loaded_predictor = Predictor.deserialize(ckpt_path)
    
    # Get transformed test dataset for plotting (use the scaled data)
    test_data = list(dataset.test)
    test_data_transformed = list(transform.apply(dataset.test, is_train=False))
    
    # Randomly select 5 samples
    num_plots = min(5, len(test_data_transformed))
    np.random.seed(42)
    selected_indices = np.random.choice(len(test_data_transformed), num_plots, replace=False)
    
    print(f"   Generating {num_plots} validation plots...")
    
    for plot_idx, data_idx in enumerate(selected_indices):
        sample_transformed = test_data_transformed[data_idx]
        
        # Prepare input (context only)
        context_length = config['context_length']
        prediction_length = config['prediction_length']
        
        # Extract context and ground truth from SCALED data
        full_target_scaled = sample_transformed['target']
        context_scaled = full_target_scaled[-context_length - prediction_length : -prediction_length]
        ground_truth_scaled = full_target_scaled[-prediction_length:]
        
        # Create input for prediction (use already transformed data)
        input_data = [{
            'target': context_scaled,
            'start': sample_transformed['start'],
            'scale': sample_transformed['scale'],  # Include the scale feature
            FieldName.OBSERVED_VALUES: np.ones_like(context_scaled),  # All observed
        }]
        
        # Generate forecast (input_data is already scaled and has all required fields)
        forecast_it = loaded_predictor.predict(input_data)
        forecast = next(iter(forecast_it))
        
        # Extract all samples and mean - this is in scaled space
        all_samples = forecast.samples  # Shape: (num_samples, prediction_length)
        prediction_mean = forecast.mean
        
        # Create plot (all in scaled space)
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Plot context (scaled)
        context_x = np.arange(len(context_scaled))
        ax.plot(context_x, context_scaled, label='Context (scaled)', color='blue', linewidth=2)
        
        # Plot ground truth (scaled)
        pred_x = np.arange(len(context_scaled), len(context_scaled) + prediction_length)
        ax.plot(pred_x, ground_truth_scaled, label='Ground Truth (scaled)', color='green', linewidth=2.5)
        
        # Plot prediction distribution using percentile bands with fading colors
        percentiles = [
            (5, 95, 0.15),   # 90% interval - lightest
            (10, 90, 0.25),  # 80% interval
            (25, 75, 0.35),  # 50% interval
            (40, 60, 0.45),  # 20% interval - darkest
        ]
        
        for lower, upper, alpha in percentiles:
            lower_bound = np.percentile(all_samples, lower, axis=0)
            upper_bound = np.percentile(all_samples, upper, axis=0)
            ax.fill_between(pred_x, lower_bound, upper_bound, 
                           color='red', alpha=alpha, linewidth=0)
        
        # Add legend entry for prediction intervals
        ax.fill_between([], [], [], color='red', alpha=0.3, label='Prediction Intervals')
        
        # Plot prediction mean (highlighted in red)
        ax.plot(pred_x, prediction_mean, label='Prediction Mean', color='darkred', linewidth=2.5, linestyle='-')
        
        # Add vertical line separating context and prediction
        ax.axvline(x=len(context_scaled), color='black', linestyle=':', linewidth=1, alpha=0.5)
        
        # Labels and title
        ax.set_xlabel('Time Steps', fontsize=12)
        ax.set_ylabel('Scaled Value', fontsize=12)
        ax.set_title(f'DeepAR Validation (Scaled Data) - Sample {plot_idx + 1}', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Save plot
        plot_path = plots_dir / f'validation_sample_{plot_idx + 1}.png'
        plt.tight_layout()
        plt.savefig(plot_path, dpi=100, bbox_inches='tight')
        plt.close()
        
        print(f"   ✓ Saved plot {plot_idx + 1}/{num_plots}: {plot_path.name}")
    
    print(f"   📁 Plots saved to: {plots_dir}")
    
    print(f"\n{'='*60}")
    print(f"✅ DeepAR Control Model Training Complete")
    print(f"{'='*60}")
    print(f"📦 Model checkpoint: {ckpt_path}")
    print(f"📊 Training logs: {base_dir}/lightning_logs/")
    print(f"📊 Validation plots: {plots_dir}")
    print(f"\nModel Configuration:")
    print(f"  - Dataset: {dataset_name}")
    print(f"  - Scaling: {normalization}")
    print(f"  - Validation: {use_validation} ({'best checkpoint' if use_validation else 'final model'})")
    print(f"  - Num samples: 100")
    print(f"{'='*60}")

if __name__ == '__main__':
    main()