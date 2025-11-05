"""Forecast evaluation and fallback orchestration."""

import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple
from loguru import logger
import json
from pathlib import Path
import time


class ForecastEvaluator:
    """Evaluate forecast performance and manage fallback strategies."""

    @staticmethod
    def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """
        Calculate forecast accuracy metrics.

        Args:
            y_true: Actual values
            y_pred: Predicted values

        Returns:
            Dictionary of metrics (MAE, RMSE, MAPE, etc.)
        """
        from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error

        metrics = {
            'mae': mean_absolute_error(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mape': mean_absolute_percentage_error(y_true, y_pred),
            'mean_actual': np.mean(y_true),
            'mean_predicted': np.mean(y_pred),
            'std_actual': np.std(y_true),
            'std_predicted': np.std(y_pred)
        }

        return metrics

    @staticmethod
    def evaluate_forecast(forecast_df: pd.DataFrame, actual_df: pd.DataFrame) -> Dict[str, float]:
        """
        Evaluate forecast against actual values.

        Args:
            forecast_df: DataFrame with 'ds' and 'yhat' columns
            actual_df: DataFrame with 'ds' and 'y' columns

        Returns:
            Dictionary of performance metrics
        """
        # Merge forecast and actuals
        merged = pd.merge(
            forecast_df[['ds', 'yhat']],
            actual_df[['ds', 'y']],
            on='ds',
            how='inner'
        )

        if len(merged) == 0:
            logger.warning("No overlapping dates between forecast and actual")
            return {}

        metrics = ForecastEvaluator.calculate_metrics(merged['y'].values, merged['yhat'].values)

        logger.info(f"Forecast Performance: MAE={metrics['mae']:.2f}, RMSE={metrics['rmse']:.2f}, MAPE={metrics['mape']:.2%}")

        return metrics

    @staticmethod
    def validate_forecast(forecast_df: pd.DataFrame, historical_df: pd.DataFrame, max_mape: float = 0.20) -> Tuple[bool, str]:
        """
        Validate forecast meets quality thresholds.

        Args:
            forecast_df: Forecast DataFrame
            historical_df: Historical data for sanity checks
            max_mape: Maximum acceptable MAPE

        Returns:
            Tuple of (is_valid, reason)
        """
        # Check for negative values
        if (forecast_df['yhat'] < 0).any():
            return False, "Forecast contains negative values"

        # Check confidence intervals
        if (forecast_df['yhat_lower'] > forecast_df['yhat']).any():
            return False, "Invalid confidence intervals (lower > prediction)"

        # Sanity check: forecast shouldn't exceed 3x historical max
        hist_max = historical_df.groupby(historical_df['timestamp'].dt.date).size().max()
        forecast_max = forecast_df['yhat'].max()

        if forecast_max > hist_max * 3:
            return False, f"Forecast max ({forecast_max:.0f}) exceeds 3x historical max ({hist_max:.0f})"

        # Check for unrealistic growth
        forecast_growth = forecast_df['yhat'].pct_change().max()
        if forecast_growth > 0.5:  # 50% daily growth
            return False, f"Unrealistic daily growth: {forecast_growth:.1%}"

        return True, "Forecast validation passed"

    @staticmethod
    def save_metrics(metrics: Dict, path: str = "models/performance_metrics.json") -> None:
        """Save performance metrics to JSON."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)

        with open(path, 'w') as f:
            json.dump(metrics, f, indent=2)

        logger.info(f"Saved metrics to {path}")


def forecast_with_fallback(
    historical_df: pd.DataFrame,
    forecast_horizon: int = 365,
    config: Optional[Dict] = None,
    timeout_seconds: int = 120
) -> Tuple[pd.DataFrame, Dict]:
    """
    Generate forecast with automatic fallback strategy.

    Strategy:
    1. Try Prophet (primary)
    2. If Prophet fails, try SARIMA (fallback 1)
    3. If SARIMA fails, use simple moving average + trend (fallback 2)

    Args:
        historical_df: Historical ticket data
        forecast_horizon: Days to forecast
        config: Configuration dictionary
        timeout_seconds: Maximum time for forecasting

    Returns:
        Tuple of (forecast_df, metadata_dict)
    """
    from ..forecasting.prophet_model import ProphetForecaster
    from ..forecasting.sarima_model import SARIMAForecaster

    start_time = time.time()
    metadata = {
        'method': None,
        'success': False,
        'error': None,
        'execution_time_seconds': 0,
        'metrics': {}
    }

    # Try Prophet (primary method)
    try:
        logger.info("Attempting forecast with Prophet...")

        forecaster = ProphetForecaster(config=config.get('prophet_params') if config else None)
        prophet_df = forecaster.prepare_data(historical_df)
        forecaster.fit(prophet_df, timeout_seconds=timeout_seconds)

        forecast_df = forecaster.predict(periods=forecast_horizon)

        # Validate forecast
        is_valid, reason = ForecastEvaluator.validate_forecast(forecast_df, historical_df)

        if is_valid:
            metadata['method'] = 'prophet'
            metadata['success'] = True
            logger.info("✓ Prophet forecast succeeded")

            # Save model
            forecaster.save()

            return forecast_df, metadata
        else:
            logger.warning(f"Prophet forecast validation failed: {reason}")
            raise ValueError(reason)

    except Exception as e:
        logger.error(f"Prophet failed: {str(e)}")
        metadata['error'] = str(e)

    # Try SARIMA (fallback 1)
    try:
        logger.info("Falling back to SARIMA...")

        remaining_time = timeout_seconds - (time.time() - start_time)
        if remaining_time < 30:
            raise TimeoutError("Insufficient time for SARIMA fallback")

        forecaster = SARIMAForecaster(config=config.get('sarima_params') if config else None)
        ts = forecaster.prepare_data(historical_df)
        forecaster.fit(ts, timeout_seconds=int(remaining_time))

        forecast_df = forecaster.predict(periods=forecast_horizon)

        # Validate forecast
        is_valid, reason = ForecastEvaluator.validate_forecast(forecast_df, historical_df)

        if is_valid:
            metadata['method'] = 'sarima'
            metadata['success'] = True
            logger.info("✓ SARIMA forecast succeeded (fallback)")

            # Save model
            forecaster.save()

            return forecast_df, metadata
        else:
            logger.warning(f"SARIMA forecast validation failed: {reason}")
            raise ValueError(reason)

    except Exception as e:
        logger.error(f"SARIMA failed: {str(e)}")
        metadata['error'] = str(e)

    # Simple forecast (fallback 2)
    try:
        logger.warning("Falling back to simple moving average + trend...")

        forecast_df = _simple_forecast(historical_df, forecast_horizon)

        metadata['method'] = 'simple'
        metadata['success'] = True
        logger.info("✓ Simple forecast completed (last resort fallback)")

        return forecast_df, metadata

    except Exception as e:
        logger.error(f"All forecast methods failed: {str(e)}")
        metadata['error'] = str(e)
        raise RuntimeError(f"All forecast methods failed: {str(e)}")

    finally:
        metadata['execution_time_seconds'] = time.time() - start_time


def _simple_forecast(df: pd.DataFrame, periods: int) -> pd.DataFrame:
    """
    Simple forecast using moving average and linear trend.

    Args:
        df: Historical ticket data
        periods: Days to forecast

    Returns:
        Forecast DataFrame
    """
    # Aggregate to daily
    daily_df = df.copy()
    daily_df['date'] = pd.to_datetime(daily_df['timestamp']).dt.date
    daily_counts = daily_df.groupby('date').size().reset_index(name='tickets')
    daily_counts['date'] = pd.to_datetime(daily_counts['date'])

    # Calculate moving average (last 30 days)
    ma_window = min(30, len(daily_counts))
    moving_avg = daily_counts['tickets'].tail(ma_window).mean()

    # Calculate trend (linear regression on last 90 days)
    trend_window = min(90, len(daily_counts))
    recent = daily_counts.tail(trend_window)
    x = np.arange(len(recent))
    y = recent['tickets'].values
    trend = np.polyfit(x, y, 1)[0]  # Slope of linear fit

    # Generate forecast
    last_date = daily_counts['date'].max()
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=periods, freq='D')

    # Forecast = moving average + trend * days_ahead
    forecast_values = [moving_avg + trend * i for i in range(1, periods + 1)]

    # Add confidence intervals (simple heuristic: ±20%)
    forecast_df = pd.DataFrame({
        'ds': future_dates,
        'yhat': forecast_values,
        'yhat_lower': [max(0, v * 0.8) for v in forecast_values],
        'yhat_upper': [v * 1.2 for v in forecast_values]
    })

    logger.info(f"Simple forecast: {moving_avg:.1f} avg, {trend:.2f} trend")

    return forecast_df
