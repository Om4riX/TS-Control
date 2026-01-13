from pathlib import Path

import torch

import uncond_ts_diff.configs as diffusion_configs
from uncond_ts_diff.model import TSDiff


def create_model(config, logger=None):
    """Create TSDiff model"""
    if logger is None:
        import logging
        logger = logging.getLogger(__name__)
    
    use_control_net = config.get("use_control_net", False)
    control_net_model_type = config.get("control_net_model_type", None)
    control_quantiles = config.get("control_quantiles", None)
    
    if use_control_net and control_net_model_type is None:
        raise ValueError("control_net_model_type must be specified when use_control_net=True")
    
    model = TSDiff(
        **getattr(diffusion_configs, config["diffusion_config"]),
        freq=config["freq"],
        use_features=config["use_features"],
        use_lags=config["use_lags"],
        normalization=config["normalization"],
        context_length=config["context_length"],
        prediction_length=config["prediction_length"],
        lr=config.get("lr", 1e-3),
        init_skip=config["init_skip"],
        use_control_net=use_control_net,
        control_net_model_type=control_net_model_type,
        dataset_name=config["dataset"],
        sampler_params=config.get("sampler_params", {}),
        control_quantiles=control_quantiles,
        zero_conv_kernel_size=config.get("zero_conv_kernel_size", 1),
    )
    
    model.to(config["device"])
    
    for key, value in config.items():
        model.hparams[key] = value
    
    return model


def load_control_model(model, config, logger=None):
    """Load the control model (DeepAR or TFT)"""
    if logger is None:
        import logging
        logger = logging.getLogger(__name__)
    
    control_net_model_type = config.get("control_net_model_type", None)
    if control_net_model_type is None:
        raise ValueError("control_net_model_type must be specified when use_control_net=True")
    control_model_type = control_net_model_type.lower()
    setup = config['setup']
    
    model_dir_map = {
        'deepar': 'deepar_model',
        'tft': 'tft_model',
    }
    
    if control_model_type not in model_dir_map:
        raise ValueError(
            f"Unknown control_net_model_type: {control_model_type}. "
            f"Must be one of: {list(model_dir_map.keys())}"
        )
    
    control_net_checkpoint_base = config.get('control_net_checkpoint_base', None)
    if control_net_checkpoint_base is None:
        raise ValueError("control_net_checkpoint_base must be specified when use_control_net=True")
    control_path = Path(control_net_checkpoint_base) / config['dataset'] / setup / f'{control_model_type}_checkpoint'
    
    if not control_path.exists():
        raise FileNotFoundError(
            f"{control_model_type.upper()} control net not found at: {control_path}\n"
        )
    
    logger.info(f"📦 Loading {control_model_type.upper()} control net from: {control_path}")
    
    from gluonts.model.predictor import Predictor
    model.control_model = Predictor.deserialize(control_path)
    model.control_model_type = control_model_type
    logger.info(f"✓ {control_model_type.upper()} control net loaded from: {control_path}")
    
    target_device = torch.device(config["device"])
    model.control_model.device = target_device
    if hasattr(model.control_model, 'prediction_net'):
        model.control_model.prediction_net = model.control_model.prediction_net.to(target_device)
    logger.info(f"✓ Control net moved to device: {target_device}")
