# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Pre-processing utilities to cache feature extraction and transformations.
This speeds up training by avoiding repeated computation of the same transformations.
"""
import logging
from typing import Iterator, List, Dict, Any
import torch
from tqdm.auto import tqdm

logger = logging.getLogger(__name__)


def preprocess_dataset(
    model,
    dataset: Iterator,
    mode: str = "train",
    batch_size: int = 32,
    device: str = "cpu",
    desc: str = "Pre-processing"
) -> List[Dict[str, Any]]:
    """
    Pre-process an entire dataset by applying the model's _extract_features
    transformation to all samples. This caches the expensive computations
    (scaling, lags, features) that would otherwise be repeated every epoch.
    
    Parameters
    ----------
    model
        The model (TSDiff, etc.) with _extract_features method
    dataset
        Iterator over data samples (from DataLoader or similar)
    mode
        One of "train" or "val" - affects what we cache
    batch_size
        Process this many samples at once to avoid OOM
    device
        Device to use for computation ("cpu" or "cuda:X")
    desc
        Description for progress bar
    
    Returns
    -------
    cached_data
        List of dicts, each containing:
        - x: Processed features (scaled + lags)
        - scale: Scale factor used
        - features: Concatenated features
        - control_signal: Control signal (if used)
        - raw_data: Original raw data dict (for validation forecasting)
    """
    logger.info(f"Pre-processing {mode} dataset...")
    
    cached_data = []
    model.eval()  # Set to eval mode for consistent behavior
    
    # Collect all data first (since we need to iterate through dataset)
    all_batches = []
    for batch in tqdm(dataset, desc=f"Loading {mode} data"):
        all_batches.append(batch)
    
    # Process batches
    with torch.no_grad():
        for batch in tqdm(all_batches, desc=desc):
            # Move batch to device
            if isinstance(batch, dict):
                batch_device = {
                    k: v.to(device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()
                }
            else:
                batch_device = batch.to(device) if isinstance(batch, torch.Tensor) else batch
            
            # Extract features using model's transformation
            if isinstance(batch_device, dict):
                extracted = model._extract_features(batch_device)
                
                # Handle both 3-tuple and 4-tuple returns
                if len(extracted) == 4:
                    x, scale, features, control_signal = extracted
                else:
                    x, scale, features = extracted
                    control_signal = None
                
                # Move to CPU and split batch into individual samples
                x_cpu = x.cpu()
                scale_cpu = scale.cpu() if scale is not None else None
                features_cpu = features.cpu() if features is not None else None
                control_signal_cpu = control_signal.cpu() if control_signal is not None else None
                
                # Store each sample separately
                batch_size_actual = x_cpu.shape[0]
                for i in range(batch_size_actual):
                    sample_dict = {
                        'x': x_cpu[i],  # (seq_len, num_channels)
                        'scale': scale_cpu[i] if scale_cpu is not None else None,
                        'features': features_cpu[i] if features_cpu is not None else None,
                        'control_signal': control_signal_cpu[i] if control_signal_cpu is not None else None,
                    }
                    
                    # For validation, also store raw data (needed for guidance sampler)
                    if mode == "val":
                        sample_dict['raw_data'] = {
                            k: v[i].cpu() if isinstance(v, torch.Tensor) else v
                            for k, v in batch.items()
                        }
                    
                    cached_data.append(sample_dict)
            else:
                # Non-dict data (legacy support)
                x, _ = model.scaler(batch_device, torch.ones_like(batch_device))
                x_cpu = x.cpu()
                
                batch_size_actual = x_cpu.shape[0]
                for i in range(batch_size_actual):
                    cached_data.append({
                        'x': x_cpu[i],
                        'scale': None,
                        'features': None,
                        'control_signal': None,
                    })
    
    logger.info(f"Pre-processed {len(cached_data)} samples for {mode} dataset")
    return cached_data


def preprocess_validation_samples(
    model,
    val_data_list: List[Dict[str, Any]],
    num_samples: int = 5,
    device: str = "cpu",
) -> List[Dict[str, Any]]:
    """
    Pre-process a small subset of validation samples for visualization.
    
    Parameters
    ----------
    model
        The model
    val_data_list
        List of raw validation data dicts
    num_samples
        Number of samples to cache for visualization
    device
        Device to use
    
    Returns
    -------
    cached_samples
        List of pre-processed samples with raw data
    """
    num_samples = min(num_samples, len(val_data_list))
    cached_samples = []
    
    model.eval()
    with torch.no_grad():
        for i in range(num_samples):
            data = val_data_list[i]
            
            # Move to device and add batch dimension
            data_device = {
                k: v.unsqueeze(0).to(device) if isinstance(v, torch.Tensor) else v
                for k, v in data.items()
            }
            
            # Extract features
            extracted = model._extract_features(data_device)
            if len(extracted) == 4:
                x, scale, features, control_signal = extracted
            else:
                x, scale, features = extracted
                control_signal = None
            
            # Remove batch dimension and move to CPU
            cached_samples.append({
                'x': x[0].cpu(),
                'scale': scale[0].cpu() if scale is not None else None,
                'features': features[0].cpu() if features is not None else None,
                'control_signal': control_signal[0].cpu() if control_signal is not None else None,
                'raw_data': {
                    k: v.cpu() if isinstance(v, torch.Tensor) else v
                    for k, v in data.items()
                },
            })
    
    return cached_samples

