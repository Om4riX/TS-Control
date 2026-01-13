# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Cached tensor datasets for fast training/validation.
"""
from typing import List, Dict, Any
import torch
from torch.utils.data import Dataset


class CachedTensorDataset(Dataset):
    """
    Dataset that wraps pre-processed cached data.
    
    This avoids repeated feature extraction during training by using
    pre-computed tensors.
    
    Parameters
    ----------
    cached_data
        List of dicts, each containing:
        - x: Processed features (tensor)
        - scale: Scale factor (tensor or None)
        - features: Concatenated features (tensor or None)
        - control_signal: Control signal (tensor or None)
        - raw_data: Original data dict (optional, for validation)
    """
    
    def __init__(self, cached_data: List[Dict[str, Any]]):
        self.cached_data = cached_data
    
    def __len__(self):
        return len(self.cached_data)
    
    def __getitem__(self, idx):
        """
        Returns a dict compatible with the model's training/validation steps.
        
        The returned dict has:
        - x: Pre-processed features
        - scale: Scale factor
        - features: Concatenated features
        - control_signal: Control signal (if applicable)
        - is_cached: Flag to indicate this is pre-cached data
        - raw_data: Original data (if validation mode)
        """
        sample = self.cached_data[idx]
        
        # Return dict with flag indicating it's cached
        result = {
            'x': sample['x'],
            'scale': sample['scale'],
            'features': sample['features'],
            'control_signal': sample['control_signal'],
            'is_cached': True,  # Flag for model to skip _extract_features
        }
        
        # Include raw data if available (for validation forecasting)
        if 'raw_data' in sample:
            result['raw_data'] = sample['raw_data']
        
        return result


def cached_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Custom collate function for cached tensor datasets.
    
    Stacks pre-cached tensors into batches.
    
    Parameters
    ----------
    batch
        List of sample dicts from CachedTensorDataset
    
    Returns
    -------
    batched_dict
        Dict with batched tensors
    """
    # Stack tensors
    x_batch = torch.stack([item['x'] for item in batch])
    
    # Handle optional tensors
    scale_batch = None
    if batch[0]['scale'] is not None:
        scale_batch = torch.stack([item['scale'] for item in batch])
    
    features_batch = None
    if batch[0]['features'] is not None:
        features_batch = torch.stack([item['features'] for item in batch])
    
    control_signal_batch = None
    if batch[0]['control_signal'] is not None:
        control_signal_batch = torch.stack([item['control_signal'] for item in batch])
    
    result = {
        'x': x_batch,
        'scale': scale_batch,
        'features': features_batch,
        'control_signal': control_signal_batch,
        'is_cached': True,
    }
    
    # Include raw data if present (for validation)
    if 'raw_data' in batch[0]:
        # Batch the raw data
        raw_data_keys = batch[0]['raw_data'].keys()
        raw_data_batch = {}
        for key in raw_data_keys:
            values = [item['raw_data'][key] for item in batch]
            if isinstance(values[0], torch.Tensor):
                raw_data_batch[key] = torch.stack(values)
            else:
                raw_data_batch[key] = values
        result['raw_data'] = raw_data_batch
    
    return result

