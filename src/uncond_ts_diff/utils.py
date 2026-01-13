# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy
from typing import Type, Dict
from pathlib import Path
from argparse import ArgumentParser, ArgumentTypeError
from functools import partial
import re

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import pandas as pd
import torch
from torch.utils.data import Dataset
from pandas.tseries.frequencies import to_offset

from gluonts.core.component import validated
from gluonts.dataset import DataEntry
from gluonts.dataset.field_names import FieldName
from gluonts.dataset.split import split
from gluonts.dataset.util import period_index
from gluonts.transform import (
    Chain,
    RemoveFields,
    SetField,
    AsNumpyArray,
    AddObservedValuesIndicator,
    AddTimeFeatures,
    AddAgeFeature,
    VstackFeatures,
    MapTransformation,
    ExpectedNumInstanceSampler,
    InstanceSplitter,
    TestSplitSampler,
    ValidationSplitSampler,
)
from gluonts.model.forecast import SampleForecast

sns.set(
    style="white",
    font_scale=1.1,
    rc={"figure.dpi": 125, "lines.linewidth": 2.5, "axes.linewidth": 1.5},
)


def filter_metrics(metrics, select={"ND", "NRMSE", "mean_wQuantileLoss"}):
    return {m: metrics[m].item() for m in select}


def extract(a, t, x_shape):
    batch_size = t.shape[0]
    out = a.gather(-1, t.cpu())
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(t.device)


def cosine_beta_schedule(timesteps, s=0.008):
    """
    cosine schedule as proposed in https://arxiv.org/abs/2102.09672
    """
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = (
        torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
    )
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.9999)


def linear_beta_schedule(timesteps):
    beta_start = 0.0001
    beta_end = 0.1
    return torch.linspace(beta_start, beta_end, timesteps)


def plot_train_stats(df: pd.DataFrame, y_keys=None, skip_first_epoch=True):
    if skip_first_epoch:
        df = df.iloc[1:, :]
    if y_keys is None:
        y_keys = ["train_loss", "valid_loss"]

    fix, ax = plt.subplots(1, 1, figsize=(6.5, 4))
    for y_key in y_keys:
        sns.lineplot(
            ax=ax,
            data=df,
            x="epochs",
            y=y_key,
            label=y_key.replace("_", " ").capitalize(),
        )
    ax.legend()
    ax.set_ylabel("Loss")
    ax.set_xlabel("Epoch")
    plt.show()


def get_lags_for_freq(freq_str: str):
    offset = to_offset(freq_str)
    if offset.n > 1:
        raise NotImplementedError(
            "Lags for freq multiple > 1 are not implemented yet."
        )
    if offset.name == "H":
        lags_seq = [24 * i for i in [1, 2, 3, 4, 5, 6, 7, 14, 21, 28]]
    elif offset.name == "D" or offset.name == "B":
        # TODO: Fix lags for B
        lags_seq = [30 * i for i in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]]
    else:
        raise NotImplementedError(
            f"Lags for {freq_str} are not implemented yet."
        )
    return lags_seq


def create_transforms(
    num_feat_dynamic_real,
    num_feat_static_cat,
    num_feat_static_real,
    time_features,
    prediction_length,
):
    remove_field_names = []
    if num_feat_static_real == 0:
        remove_field_names.append(FieldName.FEAT_STATIC_REAL)
    if num_feat_dynamic_real == 0:
        remove_field_names.append(FieldName.FEAT_DYNAMIC_REAL)

    return Chain(
        [RemoveFields(field_names=remove_field_names)]
        + (
            [SetField(output_field=FieldName.FEAT_STATIC_CAT, value=[0])]
            if not num_feat_static_cat > 0
            else []
        )
        + (
            [SetField(output_field=FieldName.FEAT_STATIC_REAL, value=[0.0])]
            if not num_feat_static_real > 0
            else []
        )
        + [
            AsNumpyArray(
                field=FieldName.FEAT_STATIC_CAT,
                expected_ndim=1,
                dtype=int,
            ),
            AsNumpyArray(
                field=FieldName.FEAT_STATIC_REAL,
                expected_ndim=1,
            ),
            AsNumpyArray(
                field=FieldName.TARGET,
                expected_ndim=1,
            ),
            AddObservedValuesIndicator(
                target_field=FieldName.TARGET,
                output_field=FieldName.OBSERVED_VALUES,
            ),
            AddTimeFeatures(
                start_field=FieldName.START,
                target_field=FieldName.TARGET,
                output_field=FieldName.FEAT_TIME,
                time_features=time_features,
                pred_length=prediction_length,
            ),
            AddAgeFeature(
                target_field=FieldName.TARGET,
                output_field=FieldName.FEAT_AGE,
                pred_length=prediction_length,
                log_scale=True,
            ),
            AddMeanAndStdFeature(
                target_field=FieldName.TARGET,
                output_field="stats",
            ),
            VstackFeatures(
                output_field=FieldName.FEAT_TIME,
                input_fields=[FieldName.FEAT_TIME, FieldName.FEAT_AGE]
                + (
                    [FieldName.FEAT_DYNAMIC_REAL]
                    if num_feat_dynamic_real > 0
                    else []
                ),
            ),
        ]
    )


def create_splitter(past_length: int, future_length: int, mode: str = "train"):
    if mode == "train":
        instance_sampler = ExpectedNumInstanceSampler(
            num_instances=1,
            min_past=past_length,
            min_future=future_length,
        )
    elif mode == "val":
        instance_sampler = ValidationSplitSampler(min_future=future_length)
    elif mode == "test":
        instance_sampler = TestSplitSampler()

    splitter = InstanceSplitter(
        target_field=FieldName.TARGET,
        is_pad_field=FieldName.IS_PAD,
        start_field=FieldName.START,
        forecast_start_field=FieldName.FORECAST_START,
        instance_sampler=instance_sampler,
        past_length=past_length,
        future_length=future_length,
        time_series_fields=[FieldName.FEAT_TIME, FieldName.OBSERVED_VALUES],
    )
    return splitter


def get_next_file_num(
    base_fname: str,
    base_dir: Path,
    file_type: str = "yaml",
    separator: str = "-",
):
    """Gets the next available file number in a directory.
    e.g., if `base_fname="results"` and `base_dir` has
    files ["results-0.yaml", "results-1.yaml"],
    this function returns 2.

    Parameters
    ----------
    base_fname
        Base name of the file.
    base_dir
        Base directory where files are located.

    Returns
    -------
        Next available file number
    """
    if file_type == "":
        # Directory
        items = filter(
            lambda x: x.is_dir() and x.name.startswith(base_fname),
            base_dir.glob("*"),
        )
    else:
        # File
        items = filter(
            lambda x: x.name.startswith(base_fname),
            base_dir.glob(f"*.{file_type}"),
        )
    run_nums = list(
        map(lambda x: int(x.stem.replace(base_fname + separator, "")), items)
    ) + [-1]

    return max(run_nums) + 1


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise ArgumentTypeError("Boolean value expected.")


def add_config_to_argparser(config: Dict, parser: ArgumentParser):
    for k, v in config.items():
        sanitized_key = re.sub(r"[^\w\-]", "", k).replace("-", "_")
        val_type = type(v)
        if val_type not in {int, float, str, bool}:
            print(f"WARNING: Skipping key {k}!")
            continue
        if val_type == bool:
            parser.add_argument(f"--{sanitized_key}", type=str2bool, default=v)
        else:
            parser.add_argument(f"--{sanitized_key}", type=val_type, default=v)
    return parser


class AddMeanAndStdFeature(MapTransformation):
    @validated()
    def __init__(
        self,
        target_field: str,
        output_field: str,
        dtype: Type = np.float32,
    ) -> None:
        self.target_field = target_field
        self.feature_name = output_field
        self.dtype = dtype

    def map_transform(self, data: DataEntry, is_train: bool) -> DataEntry:
        data[self.feature_name] = np.array(
            [data[self.target_field].mean(), data[self.target_field].std()]
        )

        return data


class ScaleAndAddMeanFeature(MapTransformation):
    def __init__(
        self, 
        target_field: str, 
        output_field: str, 
        prediction_length: int,
        use_full_data_for_scale: bool = False
    ) -> None:
        """Scale the time series using mean scaler and
        add the scale to `output_field`.

        Parameters
        ----------
        target_field
            Key for target time series
        output_field
            Key for the mean feature
        prediction_length
            prediction length, only the time series before the
            last `prediction_length` timesteps is used for
            scale computation (when use_full_data_for_scale=False)
        use_full_data_for_scale
            If True, uses all available data for scale computation.
            Set to True when using control signals in TSDiff where
            the input is context-only (no future values).
            Defaults to False for standard training/evaluation.
        """
        self.target_field = target_field
        self.feature_name = output_field
        self.prediction_length = prediction_length
        self.use_full_data_for_scale = use_full_data_for_scale

    def map_transform(self, data, is_train: bool):        
        target = data[self.target_field]
        
        if self.use_full_data_for_scale:
            context_data = target
        else:
            context_data = target[..., : -self.prediction_length]
        
        scale = np.mean(
            np.abs(context_data),
            axis=-1,
            keepdims=True,
        )
        scale = np.maximum(scale, 1e-7)
        scaled_target = target / scale
        data[self.target_field] = scaled_target
        data[self.feature_name] = scale

        return data


class ScaleAndAddMinMaxFeature(MapTransformation):
    def __init__(
        self, target_field: str, output_field: str, prediction_length: int
    ) -> None:
        """Scale the time series using min-max scaler and
        add the scale to `output_field`.

        Parameters
        ----------
        target_field
            Key for target time series
        output_field
            Key for the min-max feature
        prediction_length
            prediction length, only the time series before the
            last `prediction_length` timesteps is used for
            scale computation
        """
        self.target_field = target_field
        self.feature_name = output_field
        self.prediction_length = prediction_length

    def map_transform(self, data, is_train: bool):
        full_seq = data[self.target_field][..., : -self.prediction_length]
        min_val = np.min(full_seq, axis=-1, keepdims=True)
        max_val = np.max(full_seq, axis=-1, keepdims=True)
        loc = min_val
        scale = np.maximum(max_val - min_val, 1e-7)
        scaled_target = (full_seq - loc) / scale
        data[self.target_field] = scaled_target
        data[self.feature_name] = (loc, scale)

        return data


def descale(data, scale, scaling_type):
    if scaling_type == "mean":
        return data * scale
    elif scaling_type == "min-max":
        loc, scale = scale
        return data * scale + loc
    else:
        raise ValueError(f"Unknown scaling type: {scaling_type}")


def predict_and_descale(predictor, dataset, num_samples, scaling_type):
    """Generates forecasts using the predictor on the test
    dataset and then scales them back to the original space
    using the scale feature from `ScaleAndAddMeanFeature`
    or `ScaleAndAddMinMaxFeature` transformation.

    Parameters
    ----------
    predictor
        GluonTS predictor
    dataset
        Test dataset
    num_samples
        Number of forecast samples
    scaling_type
        Scaling type should be one of {"mean", "min-max"}
        Min-max scaling is used in TimeGAN, defaults to "mean"

    Yields
    ------
        SampleForecast objects

    Raises
    ------
    ValueError
        If the predictor generates Forecast objects other than SampleForecast
    """
    forecasts = predictor.predict(dataset, num_samples=num_samples)
    for input_ts, fcst in zip(dataset, forecasts):
        scale = input_ts["scale"]
        if isinstance(fcst, SampleForecast):
            fcst.samples = descale(
                fcst.samples, scale, scaling_type=scaling_type
            )
        else:
            raise ValueError("Only SampleForecast objects supported!")
        yield fcst


def to_dataframe_and_descale(input_label, scaling_type) -> pd.DataFrame:
    """Glues together "input" and "label" time series and scales
    the back using the scale feature from transformation.

    Parameters
    ----------
    input_label
        Input-Label pair generated from the test template
    scaling_type
        Scaling type should be one of {"mean", "min-max"}
        Min-max scaling is used in TimeGAN, defaults to "mean"

    Returns
    -------
        A DataFrame containing the time series
    """
    start = input_label[0][FieldName.START]
    scale = input_label[0]["scale"]
    targets = [entry[FieldName.TARGET] for entry in input_label]
    full_target = np.concatenate(targets, axis=-1)
    full_target = descale(full_target, scale, scaling_type=scaling_type)
    index = period_index(
        {FieldName.START: start, FieldName.TARGET: full_target}
    )
    return pd.DataFrame(full_target.transpose(), index=index)


def make_evaluation_predictions_with_scaling(
    dataset, predictor, num_samples: int = 100, scaling_type="mean"
):
    """A customized version of `make_evaluation_predictions` utility
    that first scales the test time series, generates the forecast and
    the scales it back to the original space.

    Parameters
    ----------
    dataset
        Test dataset
    predictor
        GluonTS predictor
    num_samples, optional
        Number of test samples, by default 100
    scaling_type, optional
        Scaling type should be one of {"mean", "min-max"}
        Min-max scaling is used in TimeGAN, defaults to "mean"

    Returns
    -------
        A tuple of forecast and time series iterators
    """
    window_length = predictor.prediction_length + predictor.lead_time
    _, test_template = split(dataset, offset=-window_length)
    test_data = test_template.generate_instances(window_length)
    input_test_data = list(test_data.input)

    return (
        predict_and_descale(
            predictor,
            input_test_data,
            num_samples=num_samples,
            scaling_type=scaling_type,
        ),
        map(
            partial(to_dataframe_and_descale, scaling_type=scaling_type),
            test_data,
        ),
    )


class PairDataset(Dataset):
    def __init__(self, x, y) -> None:
        super().__init__()
        assert x.shape[0] == y.shape[0]
        self.x = x
        self.y = y

    def __getitem__(self, index):
        return self.x[index], self.y[index]

    def __len__(self):
        return self.x.shape[0]


class GluonTSNumpyDataset:
    """GluonTS dataset from a numpy array.

    Parameters
    ----------
    data
        Numpy array of samples with shape [N, T].
    start_date, optional
        Dummy start date field, by default pd.Period("2023", "H")
    """

    def __init__(
        self, data: np.ndarray, start_date: pd.Period = pd.Period("2023", "H")
    ):
        self.data = data
        self.start_date = start_date

    def __iter__(self):
        for ts in self.data:
            item = {"target": ts, "start": self.start_date}
            yield item

    def __len__(self):
        return len(self.data)


class MaskInput(MapTransformation):
    @validated()
    def __init__(
        self,
        target_field: str,
        observed_field: str,
        context_length: int,
        missing_scenario: str,
        missing_values: int,
        dtype: Type = np.float32,
    ) -> None:
        # FIXME: Remove hardcoding of fields
        self.target_field = target_field
        self.observed_field = observed_field
        self.context_length = context_length
        self.missing_scenario = missing_scenario
        self.missing_values = missing_values
        self.dtype = dtype

    def map_transform(self, data: DataEntry, is_train: bool) -> DataEntry:
        data = deepcopy(data)
        data["orig_past_target"] = data["past_target"].copy()
        if self.missing_scenario == "BM-E" and self.missing_values > 0:
            data["past_target"][-self.missing_values :] = 0
            data["past_observed_values"][-self.missing_values :] = 0
        elif self.missing_scenario == "BM-B" and self.missing_values > 0:
            data["past_target"][
                -self.context_length : -self.context_length
                + self.missing_values
            ] = 0
            data["past_observed_values"][
                -self.context_length : -self.context_length
                + self.missing_values
            ] = 0
        elif self.missing_scenario == "RM" and self.missing_values > 0:
            weights = torch.ones(self.context_length)
            missing_idxs = -self.context_length + torch.multinomial(
                weights, self.missing_values, replacement=False
            )
            data["past_target"][missing_idxs] = 0
            data["past_observed_values"][missing_idxs] = 0
        return data


class ConcatDataset:
    def __init__(self, test_pairs, axis=-1) -> None:
        self.test_pairs = test_pairs
        self.axis = axis

    def _concat(self, test_pairs):
        for t1, t2 in test_pairs:
            yield {
                "target": np.concatenate(
                    [t1["target"], t2["target"]], axis=self.axis
                ),
                "start": t1["start"],
            }

    def __iter__(self):
        yield from self._concat(self.test_pairs)


def generate_validation_plots(
    model,
    dataset,
    transformation,
    config,
    plots_dir,
    logger,
    guidance_map,
    num_plots=5,
):
    logger.info("Generating validation plots from test dataset...")
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    test_data = list(dataset.test)
    num_plots = min(num_plots, len(test_data))
    selected_indices = np.random.choice(len(test_data), num_plots, replace=False)
    
    logger.info(f"Generating {num_plots} validation plots...")
    model.eval()
    
    for plot_idx, data_idx in enumerate(selected_indices):
        sample = test_data[data_idx]
        # Apply transformations to the sample
        transformed_sample = next(
            iter(transformation.apply([sample.copy()], is_train=False))
        )

        past_length = config["context_length"] + max(model.lags_seq)
        full_target = transformed_sample['target']
        # Extract past and future portions of the target series
        past_target = full_target[-past_length - config["prediction_length"]:-config["prediction_length"]]
        future_target = full_target[-config["prediction_length"]:]
        
        # Handle optional time features if present
        if 'time_feat' in transformed_sample:
            full_time_feat = transformed_sample['time_feat'].T
            past_time_feat = full_time_feat[-past_length - config["prediction_length"]:-config["prediction_length"]]
            future_time_feat = full_time_feat[-config["prediction_length"]:]
        else:
            past_time_feat = None
            future_time_feat = None
        
        # Handle observed values if present, otherwise use ones
        if 'observed_values' in transformed_sample:
            full_observed = transformed_sample['observed_values']
            past_observed_values = full_observed[-past_length - config["prediction_length"]:-config["prediction_length"]]
            future_observed_values = full_observed[-config["prediction_length"]:]
        else:
            past_observed_values = np.ones_like(past_target)
            future_observed_values = np.ones_like(future_target)
        
        device = next(model.parameters()).device
        
        # Prepare batch_data dictionary for the model
        batch_data = {
            'past_target': torch.from_numpy(past_target).unsqueeze(0).float().to(device),
            'future_target': torch.from_numpy(future_target).unsqueeze(0).float().to(device),
            'past_observed_values': torch.from_numpy(past_observed_values).unsqueeze(0).float().to(device),
            'future_observed_values': torch.from_numpy(future_observed_values).unsqueeze(0).float().to(device),
            'feat_static_cat': torch.from_numpy(transformed_sample.get('feat_static_cat', np.array([0]))).unsqueeze(0).to(device) if 'feat_static_cat' in transformed_sample else None,
            'feat_static_real': torch.from_numpy(transformed_sample.get('feat_static_real', np.array([]))).unsqueeze(0).float().to(device) if 'feat_static_real' in transformed_sample and len(transformed_sample.get('feat_static_real', [])) > 0 else None,
            'start': transformed_sample['start'],
            'item_id': transformed_sample.get('item_id', ''),
        }
        
        # Add (time) features if available
        if past_time_feat is not None:
            batch_data['past_time_feat'] = torch.from_numpy(past_time_feat).unsqueeze(0).float().to(device)
            batch_data['future_time_feat'] = torch.from_numpy(future_time_feat).unsqueeze(0).float().to(device)
        else:
            batch_data['past_time_feat'] = None
            batch_data['future_time_feat'] = None
        
        # Add stats if present
        if 'stats' in transformed_sample:
            stats_val = transformed_sample['stats']
            if isinstance(stats_val, np.ndarray):
                batch_data['stats'] = torch.from_numpy(stats_val).to(device)
            else:
                batch_data['stats'] = stats_val.to(device) if isinstance(stats_val, torch.Tensor) else stats_val
        else:
            batch_data['stats'] = None

        # Extract input for denoiser (x) and scale using the model
        with torch.no_grad():
            extracted = model._extract_features(batch_data)
            if len(extracted) == 4:
                x, scale, features, control_signal = extracted
            else:
                x, scale, features = extracted
                control_signal = None
        
        # Extract scale value - handle different possible shapes [batch, 1, 1] or [batch, 1]
        if scale.ndim == 3:
            scale_value = float(scale[0, 0, 0].detach().cpu().item())
        elif scale.ndim == 2:
            scale_value = float(scale[0, 0].detach().cpu().item())
        else:
            scale_value = float(scale[0].detach().cpu().item())
        
        context_length = config['context_length']
        prediction_length = config['prediction_length']
        x_np = x[0].cpu().numpy()
        context_original = x_np[:context_length, 0] * scale_value
        ground_truth_original = x_np[context_length:, 0] * scale_value
        
        # Generate multiple forecast samples using the guidance sampler
        # Pass precomputed values to ensure we use the exact same scale
        with torch.no_grad():
            guidance = guidance_map[config['sampler']](
                model=model,
                prediction_length=config['prediction_length'],
                **config.get('sampler_params', {})
            )
            
            num_samples = 100
            all_samples = []
            
            for _ in range(num_samples):
                forecast_tensor = guidance(
                    past_target=batch_data['past_target'],
                    past_observed_values=batch_data['past_observed_values'],
                    start=batch_data.get('start'),
                    feat_static_cat=batch_data.get('feat_static_cat'),
                    feat_static_real=batch_data.get('feat_static_real'),
                    past_time_feat=batch_data.get('past_time_feat'),
                    future_time_feat=batch_data.get('future_time_feat'),
                    stats=batch_data.get('stats'),
                    precomputed_observation=x,
                    precomputed_scale=scale,
                    precomputed_features=features,
                    precomputed_control_net=control_signal,
                )
                
                forecast_np = forecast_tensor[0, 0, :].cpu().numpy()
                all_samples.append(forecast_np)
            
            all_samples = np.array(all_samples)
            prediction_mean = all_samples.mean(axis=0)
        
        # --- Plotting code ---
        fig, ax = plt.subplots(figsize=(12, 6))
        
        context_x = np.arange(len(context_original))
        ax.plot(context_x, context_original, label='Context (original)', color='blue', linewidth=2)
        
        pred_x = np.arange(len(context_original), len(context_original) + prediction_length)
        ax.plot(pred_x, ground_truth_original, label='Ground Truth (original)', color='green', linewidth=2.5)
        
        # Plot prediction intervals of forecast samples
        percentiles = [
            (5, 95, 0.15),
            (10, 90, 0.25),
            (25, 75, 0.35),
            (40, 60, 0.45),
        ]
        
        for lower, upper, alpha in percentiles:
            lower_bound = np.percentile(all_samples, lower, axis=0)
            upper_bound = np.percentile(all_samples, upper, axis=0)
            ax.fill_between(pred_x, lower_bound, upper_bound, 
                           color='red', alpha=alpha, linewidth=0)
        
        ax.fill_between([], [], [], color='red', alpha=0.3, label='Prediction Intervals')
        # Plot prediction mean
        ax.plot(pred_x, prediction_mean, label='Prediction Mean', color='darkred', linewidth=2.5, linestyle='-')
        # Vertical line to separate context/prediction
        ax.axvline(x=len(context_original), color='black', linestyle=':', linewidth=1, alpha=0.5)
        
        ax.set_xlabel('Time Steps', fontsize=12)
        ax.set_ylabel('Value', fontsize=12)
        ax.set_title(f'TSDiff Validation (Original Space) - Sample {plot_idx + 1}', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Save the plot for this sample
        plot_path = plots_dir / f'validation_sample_{plot_idx + 1}.png'
        plt.tight_layout()
        plt.savefig(plot_path, dpi=100, bbox_inches='tight')
        plt.close()
        
        logger.info(f"✓ Saved plot {plot_idx + 1}/{num_plots}: {plot_path.name}")
    
    logger.info(f"📁 Validation plots saved to: {plots_dir}")
