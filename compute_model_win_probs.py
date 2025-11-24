from darts import TimeSeries
from darts.models import ExponentialSmoothing
from darts.utils.utils import ModelMode
from darts.metrics import mae

import pandas as pd
import numpy as np
import argparse

from src.plotting import plot_forecasts


def backtest_trend_settings(ts, model_name, forecast_horizon=12):
    """
    Backtest different trend settings for ExponentialSmoothing model using Darts backtest method.
    Also tests damped parameter when trend is not None.

    Args:
        ts: TimeSeries object
        model_name: Name of the model (for logging)
        forecast_horizon: Number of steps ahead to forecast (default 12 hours)

    Returns:
        Tuple of (best_trend, best_damped) settings
    """
    # Test combinations: None (no damped), ADDITIVE (damped=False/True), MULTIPLICATIVE (damped=False/True)
    config_options = [
        (None, None),  # No trend, damped is not applicable
        (ModelMode.ADDITIVE, False),
        (ModelMode.ADDITIVE, True),
        (ModelMode.MULTIPLICATIVE, False),
        (ModelMode.MULTIPLICATIVE, True),
    ]

    best_mae = float("inf")
    best_config = (None, None)

    ts_length = len(ts)

    # Use smaller of 168 hours (7 days) or max available
    train_length = 48

    print(f"\n  Backtesting trend settings for {model_name}:")
    print(f"    Series length: {ts_length}, train_length: {train_length}")

    for trend, damped in config_options:
        try:
            model = ExponentialSmoothing(
                trend=trend,
                damped=damped,
                seasonal=None,
            )

            # Use Darts backtest method with rolling window or expanding window
            backtest_result = model.backtest(
                series=ts,
                forecast_horizon=forecast_horizon,
                stride=forecast_horizon,  # Non-overlapping windows
                train_length=train_length,  # None means expanding window
                metric=mae,
                reduction=np.mean,
                retrain=True,
                verbose=False,
                show_warnings=True,
            )

            # Ensure we have a float value - handle different return types
            if isinstance(backtest_result, (list, np.ndarray)):
                backtest_mae = float(np.mean(backtest_result))
            else:
                backtest_mae = float(backtest_result)

            trend_name = "None" if trend is None else trend.name
            damped_str = "" if damped is None else f", damped={damped}"
            print(f"    {trend_name}{damped_str}: MAE = {backtest_mae:.4f}")

            if backtest_mae < best_mae:
                best_mae = backtest_mae
                best_config = (trend, damped)

        except Exception as e:
            trend_name = "None" if trend is None else trend.name
            damped_str = "" if damped is None else f", damped={damped}"
            print(f"    {trend_name}{damped_str}: Failed - {str(e)}")

    best_trend, best_damped = best_config
    best_trend_name = "None" if best_trend is None else best_trend.name
    damped_str = "" if best_damped is None else f", damped={best_damped}"
    print(
        f"  ✓ Best config for {model_name}: {best_trend_name}{damped_str} (MAE = {best_mae:.4f})"
    )

    return best_config


def analyze_final_pnls(
    forecast_series_dict, current_pnl_pct=None, model_id_mapping=None
):
    final_values_dict = {}

    for column, forecast_samples in forecast_series_dict.items():
        final_values_all_samples = forecast_samples.all_values()[-1, 0, :]
        final_values_dict[column] = final_values_all_samples

    final_pnls_df = pd.DataFrame(final_values_dict)

    winners_series = final_pnls_df.idxmax(axis=1)
    losers_series = final_pnls_df.idxmin(axis=1)

    win_proportions = winners_series.value_counts(normalize=True).sort_values(
        ascending=False
    )
    loss_proportions = losers_series.value_counts(normalize=True).sort_values(
        ascending=False
    )

    # Aggregate by model_id if mapping is provided
    if model_id_mapping is not None:
        # Map model_competition_id to model_id and aggregate
        win_proportions_by_model = (
            win_proportions.groupby(win_proportions.index.map(model_id_mapping))
            .sum()
            .sort_values(ascending=False)
        )

        loss_proportions_by_model = (
            loss_proportions.groupby(loss_proportions.index.map(model_id_mapping))
            .sum()
            .sort_values(ascending=False)
        )

        # Aggregate current PnL by model_id (take the mean across competitions)
        if current_pnl_pct is not None:
            current_pnl_by_model = (
                pd.Series(current_pnl_pct)
                .groupby(current_pnl_pct.index.map(model_id_mapping))
                .mean()
            )

        win_proportions = win_proportions_by_model
        loss_proportions = loss_proportions_by_model
        if current_pnl_pct is not None:
            current_pnl_pct = current_pnl_by_model

    # Create DataFrames with win/loss proportions and current PnL
    if current_pnl_pct is not None:
        win_table = pd.DataFrame(
            {
                "win_proportion": win_proportions,
            }
        )
        win_table["current_pnl_pct"] = win_table.index.map(current_pnl_pct)
        win_table = win_table.round(2)

        loss_table = pd.DataFrame(
            {
                "loss_proportion": loss_proportions,
            }
        )
        loss_table["current_pnl_pct"] = loss_table.index.map(current_pnl_pct)
        loss_table = loss_table.round(2)

        print("\n")
        print("Top Win Probabilities:")
        print(win_table.head(10).to_markdown())

        print("\n")
        print("Top Loss Probabilities:")
        print(loss_table.head(10).to_markdown())
    else:
        print("\n")
        print(
            (win_proportions.rename("wins_proportion")).round(2).head(10).to_markdown()
        )

        print("\n")
        print(
            (loss_proportions).rename("loss_proportion").round(2).head(10).to_markdown()
        )

    print("\n")
    print("any > 50k?")
    print(f"{(final_pnls_df > 400).any(axis=1).mean():.2f}")

    return win_proportions, loss_proportions


def main():
    parser = argparse.ArgumentParser(
        description="Compute model win probabilities using exponential smoothing forecasts"
    )
    parser.add_argument(
        "--skip-backtest",
        action="store_true",
        help="Skip backtesting and use trend=None for all models",
    )
    args = parser.parse_args()

    CSV_FILE = "data/historical_pnl_pct.csv"

    try:
        df = pd.read_csv(
            CSV_FILE,
            index_col="timestamp",
            parse_dates=["timestamp"],
        )
        print(df)
    except FileNotFoundError:
        print(f"Error: File not found: '{CSV_FILE}'")
        print("Please run the 'fetch_data.py' script first,")
        print("or make sure the CSV_FILE variable matches your filename.")
        return

    df["model_competition_id"] = df.model_id + "_" + df.competition_name.astype("str")
    pivot_pnl_pct = df.pivot(columns="model_competition_id", values="cum_pnl_pct")
    hourly_pnl_pct = pivot_pnl_pct.resample("h").last().ffill().dropna()
    print(hourly_pnl_pct)

    # Create mapping from model_competition_id to model_id
    model_id_mapping = (
        df[["model_competition_id", "model_id"]]
        .drop_duplicates()
        .set_index("model_competition_id")["model_id"]
        .to_dict()
    )

    model_names = hourly_pnl_pct.columns

    last_timestamp = pivot_pnl_pct.index[-1]
    forecast_start_time = last_timestamp + pd.DateOffset(hours=1)
    forecast_end_time = pd.to_datetime("2025-12-03 21:00:00")

    # Added post comp finish to make final plots
    pnl_pre_end = hourly_pnl_pct.index < forecast_end_time
    hourly_pnl_pct = hourly_pnl_pct[pnl_pre_end]

    comp_is_over = (~pnl_pre_end).any()

    # Calculate the number of steps (hours) to forecast
    n_steps = len(
        pd.date_range(start=forecast_start_time, end=forecast_end_time, freq="h")
    )

    print(f"Last data point: {last_timestamp}")
    print(
        f"Forecasting {n_steps} steps from {forecast_start_time} to {forecast_end_time}."
    )

    all_forecast_samples_dfs = {}
    best_model_configs = {}

    if args.skip_backtest:
        # Skip backtesting and use trend=None for all models
        print("\n" + "=" * 60)
        print("SKIPPING BACKTEST - USING trend=None FOR ALL MODELS")
        print("=" * 60)
        for llm_name in model_names:
            best_model_configs[llm_name] = (None, None)
    else:
        # First, backtest to find the best trend and damped settings for each model
        print("\n" + "=" * 60)
        print("BACKTESTING TREND AND DAMPED SETTINGS")
        print("=" * 60)

        for llm_name in model_names:
            ts = TimeSeries.from_dataframe(hourly_pnl_pct[[llm_name]], freq="h")
            best_config = backtest_trend_settings(ts, llm_name)
            best_model_configs[llm_name] = best_config

        print("\n" + "=" * 60)
        print("SUMMARY OF BEST MODEL CONFIGURATIONS")
        print("=" * 60)
        for llm_name, (trend, damped) in best_model_configs.items():
            trend_name = "None" if trend is None else trend.name
            damped_str = "" if damped is None else f", damped={damped}"
            print(f"{llm_name}: trend={trend_name}{damped_str}")
        print("=" * 60)

    # Now use the best trend settings for final forecasts
    print("\n" + "=" * 60)
    print("GENERATING FORECASTS WITH BEST SETTINGS")
    print("=" * 60)

    # Loop through each column, create a univariate series, and forecast it
    for llm_name in model_names:
        ts = TimeSeries.from_dataframe(hourly_pnl_pct[[llm_name]], freq="h")

        best_trend, best_damped = best_model_configs[llm_name]
        model = ExponentialSmoothing(
            trend=best_trend,
            damped=best_damped,
            seasonal=None,
        )

        trend_name = "None" if best_trend is None else best_trend.name
        damped_str = "" if best_damped is None else f", damped={best_damped}"
        print(f"Fitting model for {llm_name} with trend={trend_name}{damped_str}...")

        model.fit(ts)
        forecast_samples = model.predict(n=n_steps, num_samples=10_000)
        # Convert this column's forecast samples to a DataFrame and store
        all_forecast_samples_dfs[llm_name] = forecast_samples

    # Get win and loss probabilities if competition is not over
    if not comp_is_over:
        # Get the current (last) PnL percentage for each model
        current_pnl_pct = hourly_pnl_pct.iloc[-1]

        win_proportions, loss_proportions = analyze_final_pnls(
            all_forecast_samples_dfs, current_pnl_pct, model_id_mapping
        )

        # Get top 5 by win probability (these are now model_ids)
        top_5_winner_model_ids = win_proportions.head(3).index.tolist()

        # Get top 5 by loss probability (these are now model_ids)
        top_5_loser_model_ids = loss_proportions.head(3).index.tolist()

        # Map model_ids back to model_competition_ids
        top_5_winner_comp_ids = [
            k
            for k in all_forecast_samples_dfs.keys()
            if model_id_mapping.get(k) in top_5_winner_model_ids
        ]
        top_5_loser_comp_ids = [
            k
            for k in all_forecast_samples_dfs.keys()
            if model_id_mapping.get(k) in top_5_loser_model_ids
        ]

        # Create plot for top 5 winners
        top_winners_forecasts = {
            k: v
            for k, v in all_forecast_samples_dfs.items()
            if k in top_5_winner_comp_ids
        }
        top_winners_historical = hourly_pnl_pct[top_5_winner_comp_ids]

        plot_forecasts(
            top_winners_historical,
            top_winners_forecasts,
            save_name=f"data/forecasts_top5_winners_{last_timestamp}.pdf",
        )

        # Create plot for top 5 losers
        top_losers_forecasts = {
            k: v
            for k, v in all_forecast_samples_dfs.items()
            if k in top_5_loser_comp_ids
        }
        top_losers_historical = hourly_pnl_pct[top_5_loser_comp_ids]

        plot_forecasts(
            top_losers_historical,
            top_losers_forecasts,
            save_name=f"data/forecasts_top5_losers_{last_timestamp}.pdf",
        )
    else:
        # If competition is over, just plot all models
        plot_forecasts(
            hourly_pnl_pct,
            all_forecast_samples_dfs,
            save_name=f"data/forecasts_last_point{last_timestamp}.pdf",
        )


if __name__ == "__main__":
    main()
