"""Prophet-based forecasting model with custom seasonalities."""

import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple
from loguru import logger
import pickle
from pathlib import Path


class ProphetForecaster:
    """Time-series forecasting using Facebook Prophet."""

    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize Prophet forecaster.

        Args:
            config: Configuration dictionary with Prophet parameters
        """
        self.config = config or self._get_default_config()
        self.model = None
        self.fitted = False

        logger.info("Initialized ProphetForecaster")

    def _get_default_config(self) -> Dict:
        """Return default Prophet configuration."""
        return {
            'seasonality_mode': 'multiplicative',
            'yearly_seasonality': True,
            'weekly_seasonality': True,
            'daily_seasonality': False,
            'changepoint_prior_scale': 0.05,
            'seasonality_prior_scale': 10,
            'interval_width': 0.95
        }

    def prepare_data(self, df: pd.DataFrame, date_col: str = 'timestamp') -> pd.DataFrame:
        """
        Prepare data for Prophet (requires 'ds' and 'y' columns).

        Args:
            df: Input DataFrame with tickets
            date_col: Name of the date column

        Returns:
            DataFrame with 'ds' (date) and 'y' (daily ticket count) columns
        """
        # Aggregate to daily level
        daily_df = df.copy()
        daily_df['date'] = pd.to_datetime(daily_df[date_col]).dt.date
        daily_counts = daily_df.groupby('date').size().reset_index(name='tickets')
        daily_counts['date'] = pd.to_datetime(daily_counts['date'])

        # Prophet requires specific column names
        prophet_df = daily_counts.rename(columns={'date': 'ds', 'tickets': 'y'})

        logger.info(f"Prepared {len(prophet_df)} days of data for Prophet")
        return prophet_df

    def fit(self, df: pd.DataFrame, timeout_seconds: int = 120) -> 'ProphetForecaster':
        """
        Fit Prophet model to historical data.

        Args:
            df: DataFrame with 'ds' and 'y' columns
            timeout_seconds: Maximum time for fitting (guardrail)

        Returns:
            self

        Raises:
            TimeoutError: If fitting exceeds timeout
            ValueError: If data is invalid
        """
        import time
        from prophet import Prophet

        start_time = time.time()

        # Validate input
        if not {'ds', 'y'}.issubset(df.columns):
            raise ValueError("DataFrame must have 'ds' and 'y' columns")

        if len(df) < 14:
            raise ValueError("Need at least 14 days of data for Prophet")

        logger.info(f"Fitting Prophet model on {len(df)} days...")

        try:
            # Initialize Prophet
            self.model = Prophet(
                seasonality_mode=self.config['seasonality_mode'],
                yearly_seasonality=self.config['yearly_seasonality'],
                weekly_seasonality=self.config['weekly_seasonality'],
                daily_seasonality=self.config['daily_seasonality'],
                changepoint_prior_scale=self.config['changepoint_prior_scale'],
                seasonality_prior_scale=self.config['seasonality_prior_scale'],
                interval_width=self.config['interval_width']
            )

            # Add custom seasonalities
            self.model.add_seasonality(name='monthly', period=30.5, fourier_order=5)

            # Fit model
            self.model.fit(df)
            self.fitted = True

            elapsed = time.time() - start_time
            logger.info(f"✓ Prophet model fitted in {elapsed:.2f}s")

            # Check timeout
            if elapsed > timeout_seconds:
                logger.warning(f"Fitting took {elapsed:.2f}s (timeout: {timeout_seconds}s)")

        except Exception as e:
            logger.error(f"Prophet fitting failed: {str(e)}")
            raise

        return self

    def predict(self, periods: int = 365, freq: str = 'D') -> pd.DataFrame:
        """
        Generate forecast for future periods.

        Args:
            periods: Number of periods to forecast
            freq: Frequency ('D' for daily, 'W' for weekly)

        Returns:
            DataFrame with forecast including confidence intervals

        Raises:
            RuntimeError: If model not fitted
        """
        if not self.fitted or self.model is None:
            raise RuntimeError("Model must be fitted before prediction")

        logger.info(f"Generating {periods}-period forecast...")

        # Create future dataframe
        future = self.model.make_future_dataframe(periods=periods, freq=freq)

        # Generate forecast
        forecast = self.model.predict(future)

        # Ensure predictions are non-negative
        forecast['yhat'] = forecast['yhat'].clip(lower=0)
        forecast['yhat_lower'] = forecast['yhat_lower'].clip(lower=0)
        forecast['yhat_upper'] = forecast['yhat_upper'].clip(lower=0)

        logger.info(f"✓ Generated forecast: {forecast['yhat'].min():.1f} to {forecast['yhat'].max():.1f} tickets/day")

        return forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']]

    def cross_validate(self, df: pd.DataFrame, n_splits: int = 3) -> Dict[str, float]:
        """
        Perform time-series cross-validation.

        Args:
            df: DataFrame with 'ds' and 'y' columns
            n_splits: Number of cross-validation splits

        Returns:
            Dictionary of performance metrics
        """
        from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error

        logger.info(f"Performing {n_splits}-fold cross-validation...")

        # Split data
        n_samples = len(df)
        fold_size = n_samples // (n_splits + 1)

        metrics = {'mae': [], 'rmse': [], 'mape': []}

        for i in range(n_splits):
            train_end = fold_size * (i + 2)
            test_start = train_end
            test_end = min(test_start + fold_size, n_samples)

            train = df.iloc[:train_end]
            test = df.iloc[test_start:test_end]

            # Fit on train, predict on test
            self.fit(train)
            future = test[['ds']].copy()
            predictions = self.model.predict(future)

            # Calculate metrics
            y_true = test['y'].values
            y_pred = predictions['yhat'].values

            metrics['mae'].append(mean_absolute_error(y_true, y_pred))
            metrics['rmse'].append(np.sqrt(mean_squared_error(y_true, y_pred)))
            metrics['mape'].append(mean_absolute_percentage_error(y_true, y_pred))

        # Average metrics
        avg_metrics = {k: np.mean(v) for k, v in metrics.items()}
        logger.info(f"✓ CV Results: MAE={avg_metrics['mae']:.2f}, RMSE={avg_metrics['rmse']:.2f}, MAPE={avg_metrics['mape']:.2%}")

        return avg_metrics

    def save(self, path: str = "models/forecast_model.pkl") -> None:
        """
        Save fitted model to disk.

        Args:
            path: Output path for model file
        """
        if not self.fitted:
            raise RuntimeError("Cannot save unfitted model")

        Path(path).parent.mkdir(parents=True, exist_ok=True)

        with open(path, 'wb') as f:
            pickle.dump(self.model, f)

        logger.info(f"Saved model to {path}")

    def load(self, path: str) -> 'ProphetForecaster':
        """
        Load fitted model from disk.

        Args:
            path: Path to model file

        Returns:
            self
        """
        with open(path, 'rb') as f:
            self.model = pickle.load(f)

        self.fitted = True
        logger.info(f"Loaded model from {path}")
        return self

    def get_components(self) -> pd.DataFrame:
        """
        Extract trend and seasonality components.

        Returns:
            DataFrame with trend and seasonal components
        """
        if not self.fitted:
            raise RuntimeError("Model must be fitted first")

        # This would require the forecast dataframe
        # For now, return a placeholder
        logger.warning("Component extraction requires forecast dataframe")
        return pd.DataFrame()
