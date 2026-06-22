# Attention-enhanced DenseNet-LSTM air quality forecasting

This folder contains a complete Python project for the air quality forecasting model described in the manuscript. The code includes the data loading pipeline, chronological data splitting, train-only Min-Max normalization, the proposed DenseNet-LSTM spatiotemporal attention model, baseline models, grid search, statistical testing, metrics, and figure generation.

## Folder layout

```text
stafnet_air_quality_code/
  config.json
  requirements.txt
  run_experiment.py
  data/
    shanghai_air_quality_sample.csv
```

## Data format

The expected CSV file should contain one row per timestamp and monitoring station.

Required columns:

```text
timestamp, station_id, PM2.5, PM10, SO2, CO, NO2, O3,
temperature, humidity, wind_speed, pressure
```

The included `data/shanghai_air_quality_sample.csv` is a runnable sample file with the same schema. Replace it with the full Shanghai air quality dataset when running the full experiment.

## Environment setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run the experiment

```bash
python run_experiment.py --config config.json
```

The script will write all outputs to the `outputs/` folder:

```text
metrics_summary.csv
grid_search_results.csv
wilcoxon_results.csv
training_history.csv
figure_loss_curve.png
figure_predicted_vs_observed.png
best_model.pt
```

## Notes

- The split is chronological: 70% training, 10% validation, and 20% testing.
- Min-Max normalization is fitted only on the training set.
- Random seeds are fixed for Python, NumPy, and PyTorch.
- Set `"max_trials": null` in `config.json` to run the full grid search space.
- The baseline models include LSTM, GRU, CNN-LSTM, DenseNet-LSTM without attention, Transformer, and Informer-style Transformer.
