"""Data loading utilities for dashboard."""

import pandas as pd
from pathlib import Path
from typing import Dict, Optional
from loguru import logger
import glob


def check_data_availability() -> Dict[str, bool]:
    """
    Check which data files are available.

    Returns:
        Dictionary with availability status
    """
    data_dir = Path("data")

    status = {
        'historical': (data_dir / "raw" / "tickets_raw.csv").exists(),
        'forecast': (data_dir / "processed" / "forecast.csv").exists(),
        'scenarios': len(list((data_dir / "processed").glob("capacity_plan_*.csv"))) > 0,
    }

    status['all_available'] = all(status.values())

    return status


def load_historical_data(path: str = "data/raw/tickets_raw.csv") -> pd.DataFrame:
    """
    Load historical ticket data.

    Args:
        path: Path to historical data CSV

    Returns:
        DataFrame with historical tickets
    """
    try:
        df = pd.read_csv(path, parse_dates=['timestamp'])
        logger.info(f"Loaded {len(df)} historical tickets")
        return df
    except FileNotFoundError:
        logger.error(f"Historical data not found: {path}")
        return pd.DataFrame()


def load_forecast_data(path: str = "data/processed/forecast.csv") -> pd.DataFrame:
    """
    Load forecast data.

    Args:
        path: Path to forecast CSV

    Returns:
        DataFrame with forecast
    """
    try:
        df = pd.read_csv(path, parse_dates=['ds'])
        logger.info(f"Loaded forecast with {len(df)} days")
        return df
    except FileNotFoundError:
        logger.error(f"Forecast data not found: {path}")
        return pd.DataFrame()


def load_capacity_scenarios(dir_path: str = "data/processed") -> Dict[float, pd.DataFrame]:
    """
    Load all capacity planning scenarios.

    Args:
        dir_path: Directory containing scenario CSVs

    Returns:
        Dictionary mapping automation rate to DataFrame
    """
    scenarios = {}
    pattern = f"{dir_path}/capacity_plan_*.csv"

    for file_path in glob.glob(pattern):
        # Extract automation rate from filename
        filename = Path(file_path).stem
        rate_str = filename.split('_')[-1].replace('pct', '')

        try:
            rate = int(rate_str) / 100
            df = pd.read_csv(file_path, parse_dates=['date'])
            scenarios[rate] = df
        except Exception as e:
            logger.warning(f"Failed to load scenario {file_path}: {e}")

    logger.info(f"Loaded {len(scenarios)} capacity scenarios")
    return scenarios


def load_scenario_comparison(path: str = "data/processed/scenario_comparison.csv") -> Optional[pd.DataFrame]:
    """
    Load scenario comparison data.

    Args:
        path: Path to comparison CSV

    Returns:
        DataFrame with scenario comparison or None
    """
    try:
        df = pd.read_csv(path)
        return df
    except FileNotFoundError:
        logger.warning(f"Scenario comparison not found: {path}")
        return None


def load_all_data() -> Dict:
    """
    Load all available data for dashboard.

    Returns:
        Dictionary with all loaded data
    """
    data = {}

    # Historical data
    historical = load_historical_data()
    if not historical.empty:
        data['historical'] = historical

    # Forecast
    forecast = load_forecast_data()
    if not forecast.empty:
        data['forecast'] = forecast

    # Capacity scenarios
    scenarios = load_capacity_scenarios()
    if scenarios:
        data['scenarios'] = scenarios

    # Scenario comparison
    comparison = load_scenario_comparison()
    if comparison is not None:
        data['comparison'] = comparison

    return data


def get_data_summary(data: Dict) -> Dict:
    """
    Generate summary statistics from loaded data.

    Args:
        data: Dictionary of loaded data

    Returns:
        Dictionary with summary statistics
    """
    summary = {}

    if 'historical' in data:
        hist = data['historical']
        summary['total_tickets'] = len(hist)
        summary['date_range'] = f"{hist['timestamp'].min()} to {hist['timestamp'].max()}"
        summary['avg_daily_tickets'] = len(hist) / ((hist['timestamp'].max() - hist['timestamp'].min()).days + 1)
        summary['ai_automation_rate'] = hist['ai_automated'].mean()

    if 'forecast' in data:
        forecast = data['forecast']
        summary['forecast_days'] = len(forecast)
        summary['forecast_avg'] = forecast['yhat'].mean()
        summary['forecast_range'] = f"{forecast['ds'].min()} to {forecast['ds'].max()}"

    if 'scenarios' in data:
        summary['num_scenarios'] = len(data['scenarios'])

    return summary
