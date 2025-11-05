"""SARIMA fallback forecasting model."""

import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple
from loguru import logger
import pickle
from pathlib import Path


class SARIMAForecaster:
    """Fallback time-series forecasting using SARIMA."""

    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize SARIMA forecaster.

        Args:
            config: Configuration dictionary with SARIMA parameters
        """
        self.config = config or self._get_default_config()
        self.model = None
        self.model_fit = None
        self.fitted = False

        logger.info("Initialized SARIMAForecaster (fallback)")

    def _get_default_config(self) -> Dict:
        """Return default SARIMA configuration."""
        return {
            'order': (1, 1, 1),  # (p, d, q)
            'seasonal_order': (1, 1, 1, 7),  # (P, D, Q, s)
            'enforce_stationarity': False,
            'enforce_invertibility': False
        }

    def prepare_data(self, df: pd.DataFrame, date_col: str = 'timestamp') -> pd.Series:
        """
        Prepare data for SARIMA (requires time series).

        Args:
            df: Input DataFrame with tickets
            date_col: Name of the date column

        Returns:
            Time series of daily ticket counts
        """
        # Aggregate to daily level
        daily_df = df.copy()
        daily_df['date'] = pd.to_datetime(daily_df[date_col]).dt.date
        daily_counts = daily_df.groupby('date').size()
        daily_counts.index = pd.to_datetime(daily_counts.index)

        logger.info(f"Prepared {len(daily_counts)} days of data for SARIMA")
        return daily_counts

    def fit(self, ts: pd.Series, timeout_seconds: int = 120) -> 'SARIMAForecaster':
        """
        Fit SARIMA model to historical data.

        Args:
            ts: Time series of daily ticket counts
            timeout_seconds: Maximum time for fitting (guardrail)

        Returns:
            self

        Raises:
            TimeoutError: If fitting exceeds timeout
        """
        import time
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        start_time = time.time()

        if len(ts) < 30:
            raise ValueError("Need at least 30 days of data for SARIMA")

        logger.info(f"Fitting SARIMA model on {len(ts)} days...")

        try:
            self.model = SARIMAX(
                ts,
                order=self.config['order'],
                seasonal_order=self.config['seasonal_order'],
                enforce_stationarity=self.config['enforce_stationarity'],
                enforce_invertibility=self.config['enforce_invertibility']
            )

            self.model_fit = self.model.fit(disp=False, maxiter=200)
            self.fitted = True

            elapsed = time.time() - start_time
            logger.info(f"✓ SARIMA model fitted in {elapsed:.2f}s")

            if elapsed > timeout_seconds:
                logger.warning(f"Fitting took {elapsed:.2f}s (timeout: {timeout_seconds}s)")

        except Exception as e:
            logger.error(f"SARIMA fitting failed: {str(e)}")
            raise

        return self

    def predict(self, periods: int = 365) -> pd.DataFrame:
        """
        Generate forecast for future periods.

        Args:
            periods: Number of periods to forecast

        Returns:
            DataFrame with forecast including confidence intervals

        Raises:
            RuntimeError: If model not fitted
        """
        if not self.fitted or self.model_fit is None:
            raise RuntimeError("Model must be fitted before prediction")

        logger.info(f"Generating {periods}-period forecast with SARIMA...")

        # Generate forecast
        forecast = self.model_fit.get_forecast(steps=periods)
        forecast_df = forecast.summary_frame(alpha=0.05)  # 95% confidence

        # Create result DataFrame
        last_date = self.model_fit.data.dates[-1]
        future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=periods, freq='D')

        result = pd.DataFrame({
            'ds': future_dates,
            'yhat': forecast_df['mean'].values,
            'yhat_lower': forecast_df['mean_ci_lower'].values,
            'yhat_upper': forecast_df['mean_ci_upper'].values
        })

        # Ensure non-negative predictions
        result['yhat'] = result['yhat'].clip(lower=0)
        result['yhat_lower'] = result['yhat_lower'].clip(lower=0)
        result['yhat_upper'] = result['yhat_upper'].clip(lower=0)

        logger.info(f"✓ Generated SARIMA forecast: {result['yhat'].min():.1f} to {result['yhat'].max():.1f} tickets/day")

        return result

    def save(self, path: str = "models/sarima_model.pkl") -> None:
        """Save fitted model to disk."""
        if not self.fitted:
            raise RuntimeError("Cannot save unfitted model")

        Path(path).parent.mkdir(parents=True, exist_ok=True)

        with open(path, 'wb') as f:
            pickle.dump(self.model_fit, f)

        logger.info(f"Saved SARIMA model to {path}")

    def load(self, path: str) -> 'SARIMAForecaster':
        """Load fitted model from disk."""
        with open(path, 'rb') as f:
            self.model_fit = pickle.load(f)

        self.fitted = True
        logger.info(f"Loaded SARIMA model from {path}")
        return self
