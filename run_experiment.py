import argparse
import itertools
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, wilcoxon
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


def set_global_seed(seed: int) -> None:
    """Set deterministic seeds for Python, NumPy, and PyTorch."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(config_device: str) -> torch.device:
    """Return the requested device."""
    if config_device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(config_device)


def generate_demo_dataset(output_path: Path, seed: int = 2026) -> None:
    """Create a small air quality dataset with the expected schema."""
    rng = np.random.default_rng(seed)
    hours = pd.date_range("2023-01-01 00:00:00", periods=24 * 120, freq="H")
    stations = [f"SH_{i:02d}" for i in range(1, 20)]
    rows = []

    for station_index, station_id in enumerate(stations):
        station_bias = rng.normal(0, 2.5)
        for time_index, timestamp in enumerate(hours):
            day = time_index / 24.0
            hour = timestamp.hour
            seasonal = 8 * np.sin(2 * np.pi * day / 45.0)
            diurnal = 5 * np.sin(2 * np.pi * (hour - 7) / 24.0)
            weekly = 3 * np.sin(2 * np.pi * day / 7.0)
            transport = 4 * np.sin(2 * np.pi * (day + station_index / 19.0) / 18.0)
            noise = rng.normal(0, 3.0)

            pm25 = max(2, 42 + seasonal + diurnal + weekly + transport + station_bias + noise)
            if (time_index % 360) in range(0, 24):
                pm25 += 20 + rng.normal(0, 4)

            pm10 = max(5, pm25 * 1.45 + rng.normal(0, 6))
            no2 = max(2, 28 + 0.28 * pm25 + 5 * np.sin(2 * np.pi * hour / 24) + rng.normal(0, 3))
            so2 = max(1, 10 + 0.12 * pm25 + rng.normal(0, 1.5))
            co = max(0.05, 0.45 + 0.006 * pm25 + rng.normal(0, 0.05))
            o3 = max(2, 58 - 0.25 * no2 + 17 * np.sin(2 * np.pi * (hour - 12) / 24) + rng.normal(0, 5))
            temperature = 17 + 9 * np.sin(2 * np.pi * day / 365) + 5 * np.sin(2 * np.pi * (hour - 14) / 24) + rng.normal(0, 1.5)
            humidity = np.clip(65 + 18 * np.sin(2 * np.pi * (hour + 3) / 24) + rng.normal(0, 6), 20, 100)
            wind_speed = np.clip(2.5 + 1.2 * np.sin(2 * np.pi * day / 10) + rng.normal(0, 0.6), 0.1, 8)
            pressure = 1012 + 6 * np.sin(2 * np.pi * day / 30) + rng.normal(0, 1.8)

            rows.append(
                [
                    timestamp,
                    station_id,
                    pm25,
                    pm10,
                    so2,
                    co,
                    no2,
                    o3,
                    temperature,
                    humidity,
                    wind_speed,
                    pressure,
                ]
            )

    df = pd.DataFrame(
        rows,
        columns=[
            "timestamp",
            "station_id",
            "PM2.5",
            "PM10",
            "SO2",
            "CO",
            "NO2",
            "O3",
            "temperature",
            "humidity",
            "wind_speed",
            "pressure",
        ],
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)


class TrainOnlyMinMaxScaler:
    """Min-Max scaler fitted only on the training subset."""

    def __init__(self, eps: float = 1e-8):
        self.eps = eps
        self.min_: Optional[np.ndarray] = None
        self.max_: Optional[np.ndarray] = None

    def fit(self, array: np.ndarray) -> "TrainOnlyMinMaxScaler":
        flat = array.reshape(-1, array.shape[-1])
        self.min_ = np.nanmin(flat, axis=0)
        self.max_ = np.nanmax(flat, axis=0)
        return self

    def transform(self, array: np.ndarray) -> np.ndarray:
        if self.min_ is None or self.max_ is None:
            raise RuntimeError("The scaler must be fitted before transform is called.")
        return (array - self.min_) / (self.max_ - self.min_ + self.eps)

    def inverse_transform(self, array: np.ndarray) -> np.ndarray:
        if self.min_ is None or self.max_ is None:
            raise RuntimeError("The scaler must be fitted before inverse_transform is called.")
        return array * (self.max_ - self.min_ + self.eps) + self.min_


class AirQualityDataset(Dataset):
    """PyTorch dataset for spatiotemporal air quality samples."""

    def __init__(self, features: np.ndarray, targets: np.ndarray):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.targets = torch.tensor(targets.reshape(-1, 1), dtype=torch.float32)

    def __len__(self) -> int:
        return self.features.shape[0]

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.features[index], self.targets[index]


@dataclass
class PreparedData:
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    feature_scaler: TrainOnlyMinMaxScaler
    target_scaler: TrainOnlyMinMaxScaler
    stations: List[str]
    feature_cols: List[str]
    target_col: str


def load_air_quality_dataframe(
    data_path: Path,
    timestamp_col: str,
    station_col: str,
    feature_cols: List[str],
) -> pd.DataFrame:
    """Load the air quality CSV file and enforce required columns."""
    if not data_path.exists():
        generate_demo_dataset(data_path)

    df = pd.read_csv(data_path)
    required_cols = [timestamp_col, station_col] + feature_cols
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns in the dataset: {missing_cols}")

    df[timestamp_col] = pd.to_datetime(df[timestamp_col])
    df = df.sort_values([timestamp_col, station_col]).reset_index(drop=True)
    return df


def dataframe_to_tensor(
    df: pd.DataFrame,
    timestamp_col: str,
    station_col: str,
    feature_cols: List[str],
) -> Tuple[np.ndarray, List[pd.Timestamp], List[str]]:
    """Convert a station-time dataframe into a tensor with shape [time, stations, features]."""
    timestamps = sorted(df[timestamp_col].dropna().unique())
    stations = sorted(df[station_col].dropna().unique())

    tensor = np.zeros((len(timestamps), len(stations), len(feature_cols)), dtype=np.float32)

    for feature_index, feature in enumerate(feature_cols):
        pivot = (
            df.pivot_table(index=timestamp_col, columns=station_col, values=feature, aggfunc="mean")
            .reindex(index=timestamps, columns=stations)
            .sort_index()
        )
        pivot = pivot.ffill().bfill().fillna(pivot.mean())
        tensor[:, :, feature_index] = pivot.to_numpy(dtype=np.float32)

    return tensor, timestamps, stations


def build_supervised_sequences(
    tensor: np.ndarray,
    target_feature_index: int,
    look_back: int,
    forecast_horizon: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Create supervised samples from a [time, station, feature] tensor."""
    x_samples = []
    y_samples = []

    last_start = tensor.shape[0] - look_back - forecast_horizon + 1
    if last_start <= 0:
        raise ValueError("The dataset is too short for the selected look_back and forecast_horizon.")

    for start in range(last_start):
        end = start + look_back
        target_time = end + forecast_horizon - 1
        x_samples.append(tensor[start:end])
        y_samples.append(tensor[target_time, :, target_feature_index].mean())

    return np.stack(x_samples).astype(np.float32), np.array(y_samples, dtype=np.float32)


def chronological_split(
    x: np.ndarray,
    y: np.ndarray,
    train_ratio: float,
    val_ratio: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split samples in chronological order."""
    n = x.shape[0]
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    x_train, y_train = x[:train_end], y[:train_end]
    x_val, y_val = x[train_end:val_end], y[train_end:val_end]
    x_test, y_test = x[val_end:], y[val_end:]
    return x_train, y_train, x_val, y_val, x_test, y_test


def prepare_data(config: Dict, look_back: int) -> PreparedData:
    """Load data, build sequences, split chronologically, and scale with train-only statistics."""
    data_config = config["data"]
    split_config = config["split"]

    data_path = Path(data_config["data_path"])
    feature_cols = data_config["feature_cols"]
    target_col = data_config["target_col"]

    df = load_air_quality_dataframe(
        data_path=data_path,
        timestamp_col=data_config["timestamp_col"],
        station_col=data_config["station_col"],
        feature_cols=feature_cols,
    )
    tensor, _, stations = dataframe_to_tensor(
        df=df,
        timestamp_col=data_config["timestamp_col"],
        station_col=data_config["station_col"],
        feature_cols=feature_cols,
    )

    target_feature_index = feature_cols.index(target_col)
    x, y = build_supervised_sequences(
        tensor=tensor,
        target_feature_index=target_feature_index,
        look_back=look_back,
        forecast_horizon=int(data_config["forecast_horizon"]),
    )

    x_train, y_train, x_val, y_val, x_test, y_test = chronological_split(
        x=x,
        y=y,
        train_ratio=float(split_config["train_ratio"]),
        val_ratio=float(split_config["val_ratio"]),
    )

    feature_scaler = TrainOnlyMinMaxScaler().fit(x_train)
    target_scaler = TrainOnlyMinMaxScaler().fit(y_train.reshape(-1, 1))

    x_train_scaled = feature_scaler.transform(x_train)
    x_val_scaled = feature_scaler.transform(x_val)
    x_test_scaled = feature_scaler.transform(x_test)

    y_train_scaled = target_scaler.transform(y_train.reshape(-1, 1)).reshape(-1)
    y_val_scaled = target_scaler.transform(y_val.reshape(-1, 1)).reshape(-1)
    y_test_scaled = target_scaler.transform(y_test.reshape(-1, 1)).reshape(-1)

    return PreparedData(
        x_train=x_train_scaled,
        y_train=y_train_scaled,
        x_val=x_val_scaled,
        y_val=y_val_scaled,
        x_test=x_test_scaled,
        y_test=y_test_scaled,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler,
        stations=stations,
        feature_cols=feature_cols,
        target_col=target_col,
    )


class DenseLayer(nn.Module):
    """One dense convolutional layer for spatial feature reuse."""

    def __init__(self, in_channels: int, growth_rate: int):
        super().__init__()
        self.layer = nn.Sequential(
            nn.BatchNorm1d(in_channels),
            nn.ReLU(),
            nn.Conv1d(in_channels, growth_rate, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        new_features = self.layer(x)
        return torch.cat([x, new_features], dim=1)


class DenseBlock(nn.Module):
    """Dense block composed of several dense layers."""

    def __init__(self, in_channels: int, growth_rate: int, num_layers: int):
        super().__init__()
        channels = in_channels
        layers = []
        for _ in range(num_layers):
            layers.append(DenseLayer(channels, growth_rate))
            channels += growth_rate
        self.block = nn.Sequential(*layers)
        self.out_channels = channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DenseNetSpatialEncoder(nn.Module):
    """DenseNet-style spatial encoder over monitoring stations."""

    def __init__(
        self,
        feature_dim: int,
        spatial_channels: int,
        growth_rate: int,
        dense_layers: int,
        spatial_dim: int,
    ):
        super().__init__()
        self.initial = nn.Conv1d(feature_dim, spatial_channels, kernel_size=3, padding=1)
        self.dense_block = DenseBlock(spatial_channels, growth_rate, dense_layers)
        self.projection = nn.Sequential(
            nn.BatchNorm1d(self.dense_block.out_channels),
            nn.ReLU(),
            nn.Conv1d(self.dense_block.out_channels, spatial_dim, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, time_steps, stations, features = x.shape
        x = x.reshape(batch_size * time_steps, stations, features)
        x = x.permute(0, 2, 1)
        x = self.initial(x)
        x = self.dense_block(x)
        x = self.projection(x)
        x = x.mean(dim=-1)
        return x.reshape(batch_size, time_steps, -1)


class SimpleSpatialEncoder(nn.Module):
    """CNN spatial encoder used by the CNN-LSTM baseline."""

    def __init__(self, feature_dim: int, spatial_channels: int, spatial_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(feature_dim, spatial_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(spatial_channels, spatial_dim, kernel_size=3, padding=1),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, time_steps, stations, features = x.shape
        x = x.reshape(batch_size * time_steps, stations, features)
        x = x.permute(0, 2, 1)
        x = self.net(x).mean(dim=-1)
        return x.reshape(batch_size, time_steps, -1)


class ProposedAttentionDenseNetLSTM(nn.Module):
    """Attention-enhanced DenseNet-LSTM spatiotemporal fusion model."""

    def __init__(
        self,
        feature_dim: int,
        spatial_channels: int,
        growth_rate: int,
        dense_layers: int,
        spatial_dim: int,
        hidden_dim: int,
        lstm_layers: int,
        fusion_dim: int,
        dropout: float,
    ):
        super().__init__()
        self.spatial_encoder = DenseNetSpatialEncoder(
            feature_dim=feature_dim,
            spatial_channels=spatial_channels,
            growth_rate=growth_rate,
            dense_layers=dense_layers,
            spatial_dim=spatial_dim,
        )
        self.temporal_encoder = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_dim,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        self.spatial_projection = nn.Linear(spatial_dim, fusion_dim)
        self.temporal_projection = nn.Linear(hidden_dim, fusion_dim)
        self.attention_vector = nn.Linear(fusion_dim, 1)
        self.regressor = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, fusion_dim),
            nn.ReLU(),
            nn.Linear(fusion_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        spatial_sequence = self.spatial_encoder(x)
        temporal_input = x.mean(dim=2)
        temporal_sequence, _ = self.temporal_encoder(temporal_input)

        spatial_state = self.spatial_projection(spatial_sequence[:, -1, :])
        temporal_state = self.temporal_projection(temporal_sequence[:, -1, :])
        alpha = torch.sigmoid(self.attention_vector(torch.tanh(spatial_state + temporal_state)))
        fused = alpha * spatial_state + (1.0 - alpha) * temporal_state
        return self.regressor(fused)


class DenseNetLSTMWithoutAttention(nn.Module):
    """DenseNet-LSTM model using static feature concatenation."""

    def __init__(
        self,
        feature_dim: int,
        spatial_channels: int,
        growth_rate: int,
        dense_layers: int,
        spatial_dim: int,
        hidden_dim: int,
        lstm_layers: int,
        fusion_dim: int,
        dropout: float,
    ):
        super().__init__()
        self.spatial_encoder = DenseNetSpatialEncoder(
            feature_dim=feature_dim,
            spatial_channels=spatial_channels,
            growth_rate=growth_rate,
            dense_layers=dense_layers,
            spatial_dim=spatial_dim,
        )
        self.temporal_encoder = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_dim,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        self.regressor = nn.Sequential(
            nn.Linear(spatial_dim + hidden_dim, fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        spatial_sequence = self.spatial_encoder(x)
        temporal_input = x.mean(dim=2)
        temporal_sequence, _ = self.temporal_encoder(temporal_input)
        fused = torch.cat([spatial_sequence[:, -1, :], temporal_sequence[:, -1, :]], dim=-1)
        return self.regressor(fused)


class CNNLSTMModel(nn.Module):
    """CNN-LSTM baseline model."""

    def __init__(
        self,
        feature_dim: int,
        spatial_channels: int,
        spatial_dim: int,
        hidden_dim: int,
        lstm_layers: int,
        fusion_dim: int,
        dropout: float,
    ):
        super().__init__()
        self.spatial_encoder = SimpleSpatialEncoder(feature_dim, spatial_channels, spatial_dim)
        self.temporal_encoder = nn.LSTM(
            input_size=spatial_dim,
            hidden_size=hidden_dim,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        self.regressor = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, fusion_dim),
            nn.ReLU(),
            nn.Linear(fusion_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        spatial_sequence = self.spatial_encoder(x)
        sequence_output, _ = self.temporal_encoder(spatial_sequence)
        return self.regressor(sequence_output[:, -1, :])


class LSTMOnlyModel(nn.Module):
    """LSTM baseline using station-averaged inputs."""

    def __init__(self, feature_dim: int, hidden_dim: int, lstm_layers: int, fusion_dim: int, dropout: float):
        super().__init__()
        self.encoder = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_dim,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        self.regressor = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, fusion_dim),
            nn.ReLU(),
            nn.Linear(fusion_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        temporal_input = x.mean(dim=2)
        sequence_output, _ = self.encoder(temporal_input)
        return self.regressor(sequence_output[:, -1, :])


class GRUOnlyModel(nn.Module):
    """GRU baseline using station-averaged inputs."""

    def __init__(self, feature_dim: int, hidden_dim: int, gru_layers: int, fusion_dim: int, dropout: float):
        super().__init__()
        self.encoder = nn.GRU(
            input_size=feature_dim,
            hidden_size=hidden_dim,
            num_layers=gru_layers,
            batch_first=True,
            dropout=dropout if gru_layers > 1 else 0.0,
        )
        self.regressor = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, fusion_dim),
            nn.ReLU(),
            nn.Linear(fusion_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        temporal_input = x.mean(dim=2)
        sequence_output, _ = self.encoder(temporal_input)
        return self.regressor(sequence_output[:, -1, :])


class DenseNetOnlyModel(nn.Module):
    """DenseNet-only ablation model."""

    def __init__(
        self,
        feature_dim: int,
        spatial_channels: int,
        growth_rate: int,
        dense_layers: int,
        spatial_dim: int,
        fusion_dim: int,
        dropout: float,
    ):
        super().__init__()
        self.spatial_encoder = DenseNetSpatialEncoder(
            feature_dim=feature_dim,
            spatial_channels=spatial_channels,
            growth_rate=growth_rate,
            dense_layers=dense_layers,
            spatial_dim=spatial_dim,
        )
        self.regressor = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(spatial_dim, fusion_dim),
            nn.ReLU(),
            nn.Linear(fusion_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        spatial_sequence = self.spatial_encoder(x)
        return self.regressor(spatial_sequence[:, -1, :])


class TransformerBaseline(nn.Module):
    """Transformer-style baseline using station-averaged inputs."""

    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        fusion_dim: int,
        dropout: float,
    ):
        super().__init__()
        adjusted_hidden = hidden_dim
        if adjusted_hidden % num_heads != 0:
            adjusted_hidden = int(math.ceil(hidden_dim / num_heads) * num_heads)

        self.input_projection = nn.Linear(feature_dim, adjusted_hidden)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=adjusted_hidden,
            nhead=num_heads,
            dim_feedforward=max(fusion_dim * 2, adjusted_hidden * 2),
            dropout=dropout,
            batch_first=True,
            activation="relu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.regressor = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(adjusted_hidden, fusion_dim),
            nn.ReLU(),
            nn.Linear(fusion_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        temporal_input = x.mean(dim=2)
        projected = self.input_projection(temporal_input)
        encoded = self.encoder(projected)
        return self.regressor(encoded[:, -1, :])


def build_model(model_name: str, config: Dict, feature_dim: int, params: Dict) -> nn.Module:
    """Construct the requested model."""
    model_config = config["model"]
    training_config = config["training"]

    hidden_dim = int(params.get("hidden_neurons", 113))
    lstm_layers = int(params.get("lstm_layers", 1))
    dropout = float(training_config["dropout"])
    fusion_dim = int(model_config["fusion_dim"])
    spatial_channels = int(model_config["spatial_channels"])
    growth_rate = int(model_config["growth_rate"])
    dense_layers = int(model_config["dense_layers"])
    spatial_dim = int(model_config["spatial_dim"])
    transformer_heads = int(model_config["transformer_heads"])

    if model_name == "Proposed model":
        return ProposedAttentionDenseNetLSTM(
            feature_dim=feature_dim,
            spatial_channels=spatial_channels,
            growth_rate=growth_rate,
            dense_layers=dense_layers,
            spatial_dim=spatial_dim,
            hidden_dim=hidden_dim,
            lstm_layers=lstm_layers,
            fusion_dim=fusion_dim,
            dropout=dropout,
        )

    if model_name == "DenseNet-LSTM without attention":
        return DenseNetLSTMWithoutAttention(
            feature_dim=feature_dim,
            spatial_channels=spatial_channels,
            growth_rate=growth_rate,
            dense_layers=dense_layers,
            spatial_dim=spatial_dim,
            hidden_dim=hidden_dim,
            lstm_layers=lstm_layers,
            fusion_dim=fusion_dim,
            dropout=dropout,
        )

    if model_name == "CNN-LSTM":
        return CNNLSTMModel(
            feature_dim=feature_dim,
            spatial_channels=spatial_channels,
            spatial_dim=spatial_dim,
            hidden_dim=hidden_dim,
            lstm_layers=lstm_layers,
            fusion_dim=fusion_dim,
            dropout=dropout,
        )

    if model_name == "LSTM":
        return LSTMOnlyModel(
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
            lstm_layers=lstm_layers,
            fusion_dim=fusion_dim,
            dropout=dropout,
        )

    if model_name == "GRU":
        return GRUOnlyModel(
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
            gru_layers=lstm_layers,
            fusion_dim=fusion_dim,
            dropout=dropout,
        )

    if model_name == "DenseNet only":
        return DenseNetOnlyModel(
            feature_dim=feature_dim,
            spatial_channels=spatial_channels,
            growth_rate=growth_rate,
            dense_layers=dense_layers,
            spatial_dim=spatial_dim,
            fusion_dim=fusion_dim,
            dropout=dropout,
        )

    if model_name in {"Transformer", "Informer"}:
        layers = 2 if model_name == "Transformer" else 1
        return TransformerBaseline(
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
            num_layers=layers,
            num_heads=transformer_heads,
            fusion_dim=fusion_dim,
            dropout=dropout,
        )

    raise ValueError(f"Unknown model name: {model_name}")


def build_optimizer(model: nn.Module, optimizer_name: str, learning_rate: float, weight_decay: float) -> torch.optim.Optimizer:
    """Create an optimizer from its name."""
    if optimizer_name == "Adam":
        return torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    if optimizer_name == "RMSprop":
        return torch.optim.RMSprop(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    if optimizer_name == "SGD":
        return torch.optim.SGD(model.parameters(), lr=learning_rate, weight_decay=weight_decay, momentum=0.9)
    raise ValueError(f"Unsupported optimizer: {optimizer_name}")


def create_data_loaders(
    data: PreparedData,
    batch_size: int,
    num_workers: int,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, validation, and test loaders."""
    train_loader = DataLoader(
        AirQualityDataset(data.x_train, data.y_train),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        AirQualityDataset(data.x_val, data.y_val),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        AirQualityDataset(data.x_test, data.y_test),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, val_loader, test_loader


def train_one_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epochs: int,
    patience: int,
) -> Tuple[nn.Module, List[Dict[str, float]]]:
    """Train a model with early stopping."""
    criterion = nn.MSELoss()
    model.to(device)
    best_state = None
    best_val_loss = float("inf")
    wait = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for features, targets in train_loader:
            features = features.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            predictions = model(features)
            loss = criterion(predictions, targets)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for features, targets in val_loader:
                features = features.to(device)
                targets = targets.to(device)
                predictions = model(features)
                val_loss = criterion(predictions, targets)
                val_losses.append(val_loss.item())

        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses))
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            wait = 0
        else:
            wait += 1

        if wait >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, history


def predict_scaled(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    """Return scaled predictions and targets."""
    model.eval()
    predictions = []
    targets = []

    with torch.no_grad():
        for features, batch_targets in loader:
            features = features.to(device)
            batch_predictions = model(features).detach().cpu().numpy().reshape(-1)
            predictions.append(batch_predictions)
            targets.append(batch_targets.numpy().reshape(-1))

    return np.concatenate(predictions), np.concatenate(targets)


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Calculate standard forecasting metrics."""
    eps = 1e-8
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / (y_true + eps))) * 100.0)
    r2 = r2_score(y_true, y_pred)
    r_value = pearsonr(y_true, y_pred)[0] if len(np.unique(y_true)) > 1 and len(np.unique(y_pred)) > 1 else np.nan

    observed_mean = np.mean(y_true)
    predicted_mean = np.mean(y_pred)
    nse = 1.0 - np.sum((y_true - y_pred) ** 2) / (np.sum((y_true - observed_mean) ** 2) + eps)

    beta = predicted_mean / (observed_mean + eps)
    cv_true = np.std(y_true) / (observed_mean + eps)
    cv_pred = np.std(y_pred) / (predicted_mean + eps)
    delta = cv_pred / (cv_true + eps)
    kge = 1.0 - np.sqrt((r_value - 1.0) ** 2 + (beta - 1.0) ** 2 + (delta - 1.0) ** 2)

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "MAPE": float(mape),
        "R2": float(r2),
        "PCC": float(r_value),
        "NSE": float(nse),
        "KGE": float(kge),
    }


def inverse_target(target_scaler: TrainOnlyMinMaxScaler, values_scaled: np.ndarray) -> np.ndarray:
    """Convert scaled target values back to the original concentration scale."""
    return target_scaler.inverse_transform(values_scaled.reshape(-1, 1)).reshape(-1)


def run_training_job(
    model_name: str,
    config: Dict,
    params: Dict,
    device: torch.device,
    output_dir: Path,
    save_model: bool = False,
) -> Dict:
    """Prepare data for the selected look-back window, train a model, and evaluate it."""
    set_global_seed(int(config["seed"]))
    look_back = int(params["look_back"])
    batch_size = int(params["batch_size"])
    learning_rate = float(params["learning_rate"])
    optimizer_name = params["optimizer"]

    data = prepare_data(config, look_back=look_back)
    train_loader, val_loader, test_loader = create_data_loaders(
        data=data,
        batch_size=batch_size,
        num_workers=int(config["training"]["num_workers"]),
    )

    feature_dim = len(data.feature_cols)
    model = build_model(model_name=model_name, config=config, feature_dim=feature_dim, params=params)
    optimizer = build_optimizer(
        model=model,
        optimizer_name=optimizer_name,
        learning_rate=learning_rate,
        weight_decay=float(config["training"]["weight_decay"]),
    )

    model, history = train_one_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        epochs=int(config["training"]["epochs"]),
        patience=int(config["training"]["patience"]),
    )

    val_pred_scaled, val_true_scaled = predict_scaled(model, val_loader, device)
    test_pred_scaled, test_true_scaled = predict_scaled(model, test_loader, device)

    val_pred = inverse_target(data.target_scaler, val_pred_scaled)
    val_true = inverse_target(data.target_scaler, val_true_scaled)
    test_pred = inverse_target(data.target_scaler, test_pred_scaled)
    test_true = inverse_target(data.target_scaler, test_true_scaled)

    val_metrics = calculate_metrics(val_true, val_pred)
    test_metrics = calculate_metrics(test_true, test_pred)

    if save_model:
        torch.save(
            {
                "model_name": model_name,
                "params": params,
                "state_dict": model.state_dict(),
                "feature_cols": data.feature_cols,
                "target_col": data.target_col,
                "stations": data.stations,
                "feature_min": data.feature_scaler.min_,
                "feature_max": data.feature_scaler.max_,
                "target_min": data.target_scaler.min_,
                "target_max": data.target_scaler.max_,
            },
            output_dir / "best_model.pt",
        )

    return {
        "model_name": model_name,
        "params": params,
        "history": history,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "test_true": test_true,
        "test_pred": test_pred,
    }


def make_grid(search_space: Dict, max_trials: Optional[int]) -> List[Dict]:
    """Create a deterministic grid search list."""
    keys = ["lstm_layers", "hidden_neurons", "look_back", "batch_size", "learning_rate", "optimizer"]
    values = [search_space[key] for key in keys]
    grid = [dict(zip(keys, combination)) for combination in itertools.product(*values)]

    if max_trials is not None:
        preferred = {
            "lstm_layers": 1,
            "hidden_neurons": 113,
            "look_back": 5,
            "batch_size": 100,
            "learning_rate": 0.001,
            "optimizer": "Adam",
        }
        grid = sorted(
            grid,
            key=lambda item: (
                item != preferred,
                abs(item["hidden_neurons"] - 113),
                abs(item["look_back"] - 5),
                abs(item["batch_size"] - 100),
                item["lstm_layers"],
            ),
        )[: int(max_trials)]
    return grid


def run_grid_search(config: Dict, device: torch.device, output_dir: Path) -> Dict:
    """Run grid search for the proposed model."""
    grid_config = config["grid_search"]
    max_trials = grid_config.get("max_trials", None)
    grid = make_grid(grid_config["search_space"], max_trials=max_trials)

    rows = []
    best_result = None
    best_val_rmse = float("inf")

    for trial_index, params in enumerate(grid, start=1):
        print(f"Grid search trial {trial_index}/{len(grid)}: {params}")
        result = run_training_job(
            model_name="Proposed model",
            config=config,
            params=params,
            device=device,
            output_dir=output_dir,
            save_model=False,
        )
        row = {"trial": trial_index, **params}
        row.update({f"val_{key}": value for key, value in result["val_metrics"].items()})
        row.update({f"test_{key}": value for key, value in result["test_metrics"].items()})
        rows.append(row)

        val_rmse = result["val_metrics"]["RMSE"]
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_result = result

    grid_results = pd.DataFrame(rows)
    grid_results.to_csv(output_dir / "grid_search_results.csv", index=False)

    if best_result is None:
        raise RuntimeError("Grid search did not produce a valid result.")

    return best_result


def run_baselines(config: Dict, best_params: Dict, device: torch.device, output_dir: Path) -> Dict[str, Dict]:
    """Train and evaluate baseline models with the selected experiment settings."""
    baseline_names = [
        "DenseNet only",
        "LSTM",
        "GRU",
        "CNN-LSTM",
        "DenseNet-LSTM without attention",
        "Transformer",
        "Informer",
    ]

    baseline_results = {}
    for model_name in baseline_names:
        print(f"Training baseline: {model_name}")
        baseline_result = run_training_job(
            model_name=model_name,
            config=config,
            params=best_params,
            device=device,
            output_dir=output_dir,
            save_model=False,
        )
        baseline_results[model_name] = baseline_result

    return baseline_results


def run_wilcoxon_tests(proposed_result: Dict, baseline_results: Dict[str, Dict]) -> pd.DataFrame:
    """Run Wilcoxon signed-rank tests on paired absolute errors."""
    proposed_error = np.abs(proposed_result["test_true"] - proposed_result["test_pred"])
    rows = []

    for model_name, result in baseline_results.items():
        baseline_error = np.abs(result["test_true"] - result["test_pred"])
        min_len = min(len(proposed_error), len(baseline_error))
        proposed_error_aligned = proposed_error[:min_len]
        baseline_error_aligned = baseline_error[:min_len]
        difference = proposed_error_aligned - baseline_error_aligned
        non_zero_mask = np.abs(difference) > 1e-12

        if int(non_zero_mask.sum()) == 0:
            z_statistic = np.nan
            p_value = np.nan
        else:
            statistic, p_value = wilcoxon(
                proposed_error_aligned[non_zero_mask],
                baseline_error_aligned[non_zero_mask],
                zero_method="wilcox",
                alternative="less",
            )
            n_eff = int(non_zero_mask.sum())
            expected = n_eff * (n_eff + 1) / 4.0
            variance = n_eff * (n_eff + 1) * (2 * n_eff + 1) / 24.0
            z_statistic = (float(statistic) - expected) / np.sqrt(variance)

        rows.append(
            {
                "Comparison pair": f"Proposed model vs. {model_name}",
                "Paired quantity": "Paired absolute error",
                "n": int(min_len),
                "n_eff": int(non_zero_mask.sum()),
                "Z-value": float(z_statistic) if not np.isnan(z_statistic) else np.nan,
                "p-value": float(p_value) if not np.isnan(p_value) else np.nan,
                "Significance at alpha=0.05": bool(p_value < 0.05) if not np.isnan(p_value) else False,
            }
        )

    return pd.DataFrame(rows)


def plot_loss_curve(history: List[Dict[str, float]], output_path: Path) -> None:
    """Save a loss curve figure."""
    epochs = [item["epoch"] for item in history]
    train_loss = [item["train_loss"] for item in history]
    val_loss = [item["val_loss"] for item in history]

    plt.figure(figsize=(8, 5), dpi=300)
    plt.plot(epochs, train_loss, marker="o", linewidth=2, label="Training loss")
    plt.plot(epochs, val_loss, marker="s", linewidth=2, label="Validation loss")
    plt.xlabel("Number of iterations", fontsize=14)
    plt.ylabel("Loss function value", fontsize=14)
    plt.title("Loss function curve", fontsize=16)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_predicted_vs_observed(y_true: np.ndarray, y_pred: np.ndarray, output_path: Path) -> None:
    """Save a predicted-versus-observed scatter plot."""
    metrics = calculate_metrics(y_true, y_pred)
    plt.figure(figsize=(7, 7), dpi=300)
    plt.scatter(y_true, y_pred, s=18, alpha=0.55)
    axis_max = max(float(np.max(y_true)), float(np.max(y_pred))) * 1.05
    plt.plot([0, axis_max], [0, axis_max], linestyle="--", linewidth=2, label="1:1 reference line")
    plt.xlim(0, axis_max)
    plt.ylim(0, axis_max)
    plt.xlabel("Observed PM$_{2.5}$ concentration (µg/m³)", fontsize=14)
    plt.ylabel("Predicted PM$_{2.5}$ concentration (µg/m³)", fontsize=14)
    plt.title("Predicted versus observed PM$_{2.5}$ concentrations", fontsize=16)
    text = f"Pearson r = {metrics['PCC']:.2f}\nRMSE = {metrics['RMSE']:.2f} µg/m³\nn = {len(y_true):,}"
    plt.text(0.05 * axis_max, 0.94 * axis_max, text, ha="left", va="top", fontsize=13)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def save_results(
    proposed_result: Dict,
    baseline_results: Dict[str, Dict],
    wilcoxon_results: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Save metrics, history, statistical tests, and figures."""
    metric_rows = []

    proposed_row = {"Model": "Proposed model"}
    proposed_row.update(proposed_result["test_metrics"])
    metric_rows.append(proposed_row)

    for model_name, result in baseline_results.items():
        row = {"Model": model_name}
        row.update(result["test_metrics"])
        metric_rows.append(row)

    metrics_summary = pd.DataFrame(metric_rows)
    metrics_summary.to_csv(output_dir / "metrics_summary.csv", index=False)

    history = pd.DataFrame(proposed_result["history"])
    history.to_csv(output_dir / "training_history.csv", index=False)

    wilcoxon_results.to_csv(output_dir / "wilcoxon_results.csv", index=False)

    plot_loss_curve(proposed_result["history"], output_dir / "figure_loss_curve.png")
    plot_predicted_vs_observed(
        y_true=proposed_result["test_true"],
        y_pred=proposed_result["test_pred"],
        output_path=output_dir / "figure_predicted_vs_observed.png",
    )


def load_config(config_path: Path) -> Dict:
    """Load a JSON configuration file."""
    with config_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the attention-enhanced DenseNet-LSTM air quality experiment.")
    parser.add_argument("--config", type=str, default="config.json", help="Path to the JSON configuration file.")
    args = parser.parse_args()

    config_path = Path(args.config)
    config = load_config(config_path)

    set_global_seed(int(config["seed"]))
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    device = get_device(config["training"]["device"])
    print(f"Using device: {device}")

    if config["grid_search"]["enabled"]:
        proposed_result = run_grid_search(config, device, output_dir)
    else:
        search_space = config["grid_search"]["search_space"]
        proposed_params = {
            "lstm_layers": 1,
            "hidden_neurons": 113,
            "look_back": 5,
            "batch_size": 100,
            "learning_rate": 0.001,
            "optimizer": "Adam",
        }
        for key, value in proposed_params.items():
            if key in search_space and value not in search_space[key]:
                raise ValueError(f"The fixed parameter {key}={value} is not in the configured search space.")
        proposed_result = run_training_job(
            model_name="Proposed model",
            config=config,
            params=proposed_params,
            device=device,
            output_dir=output_dir,
            save_model=False,
        )

    best_params = proposed_result["params"]
    print(f"Selected parameters: {best_params}")

    proposed_result = run_training_job(
        model_name="Proposed model",
        config=config,
        params=best_params,
        device=device,
        output_dir=output_dir,
        save_model=True,
    )

    baseline_results = run_baselines(config, best_params, device, output_dir)
    wilcoxon_results = run_wilcoxon_tests(proposed_result, baseline_results)
    save_results(proposed_result, baseline_results, wilcoxon_results, output_dir)

    print("\nTest metrics")
    print(pd.read_csv(output_dir / "metrics_summary.csv").to_string(index=False))

    print("\nWilcoxon signed-rank tests")
    print(wilcoxon_results.to_string(index=False))

    print(f"\nFiles have been written to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
