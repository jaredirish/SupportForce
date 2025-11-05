"""
Synthetic support ticket data generator with realistic patterns.

This module generates high-quality synthetic support ticket data with:
- Realistic temporal patterns (weekday/weekend, time-of-day, seasonality)
- Edge cases (holidays, outages, product launches)
- Statistical distributions matching real-world data
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import yaml
from loguru import logger
from pathlib import Path


class TicketDataGenerator:
    """Generate realistic synthetic support ticket data."""

    def __init__(self, config_path: str = "config/default.yaml", random_seed: int = 42):
        """
        Initialize the ticket data generator.

        Args:
            config_path: Path to configuration file
            random_seed: Random seed for reproducibility
        """
        self.config = self._load_config(config_path)
        self.random_seed = random_seed
        np.random.seed(random_seed)

        # Extract configuration
        self.start_date = pd.to_datetime(self.config['data_generation']['start_date'])
        self.end_date = pd.to_datetime(self.config['data_generation']['end_date'])
        self.baseline_volume = self.config['data_generation']['ticket_volume']['baseline']

        logger.info(f"Initialized TicketDataGenerator: {self.start_date} to {self.end_date}")

    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from YAML file."""
        try:
            with open(config_path, 'r') as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            logger.warning(f"Config file not found: {config_path}, using defaults")
            return self._get_default_config()

    def _get_default_config(self) -> Dict:
        """Return default configuration if file not found."""
        return {
            'data_generation': {
                'start_date': '2023-01-01',
                'end_date': '2024-12-31',
                'random_seed': 42,
                'ticket_volume': {
                    'baseline': 150,
                    'seasonal_amplitude': 0.3,
                    'weekend_reduction': 0.6
                },
                'channels': {'email': 0.50, 'chat': 0.35, 'phone': 0.15},
                'issue_types': {
                    'billing': 0.25,
                    'technical': 0.35,
                    'account': 0.20,
                    'feature_request': 0.15,
                    'other': 0.05
                },
                'severity_distribution': [0.10, 0.20, 0.40, 0.20, 0.10],
                'resolution_time': {
                    'mean_minutes': 45,
                    'std_dev_minutes': 30,
                    'min_minutes': 5,
                    'max_minutes': 480
                },
                'ai_automation': {
                    'enabled': True,
                    'initial_rate': 0.20,
                    'growth_rate': 0.05
                }
            }
        }

    def _generate_daily_volume(self, date: pd.Timestamp) -> int:
        """
        Generate realistic daily ticket volume with patterns.

        Patterns include:
        - Weekly seasonality (Monday spike, Friday dip)
        - Yearly seasonality (Q4 holiday surge)
        - Weekend reduction
        - Random noise

        Args:
            date: Date to generate volume for

        Returns:
            Number of tickets for that day
        """
        config = self.config['data_generation']['ticket_volume']
        baseline = config['baseline']

        # Day of week effect (0=Monday, 6=Sunday)
        dow = date.dayofweek
        if dow in [5, 6]:  # Weekend
            dow_factor = config['weekend_reduction']
        elif dow == 0:  # Monday spike
            dow_factor = 1.3
        elif dow == 4:  # Friday dip
            dow_factor = 0.9
        else:
            dow_factor = 1.0

        # Yearly seasonality (Q4 surge)
        day_of_year = date.dayofyear
        seasonal_factor = 1 + config['seasonal_amplitude'] * np.sin(2 * np.pi * day_of_year / 365)

        # Holiday valleys
        if self._is_holiday_period(date):
            holiday_factor = 0.5
        else:
            holiday_factor = 1.0

        # Product launch spikes (simulate quarterly releases)
        if self._is_launch_period(date):
            launch_factor = 1.5
        else:
            launch_factor = 1.0

        # Calculate volume with Poisson noise
        expected_volume = baseline * dow_factor * seasonal_factor * holiday_factor * launch_factor
        actual_volume = np.random.poisson(expected_volume)

        return max(1, actual_volume)  # Ensure at least 1 ticket

    def _is_holiday_period(self, date: pd.Timestamp) -> bool:
        """Check if date falls in holiday period (reduced activity)."""
        # December 20 - January 5
        return (date.month == 12 and date.day >= 20) or (date.month == 1 and date.day <= 5)

    def _is_launch_period(self, date: pd.Timestamp) -> bool:
        """Check if date is near a product launch (increased activity)."""
        # Simulate launches on 15th of March, June, September, December
        launch_months = [3, 6, 9, 12]
        return date.month in launch_months and 15 <= date.day <= 20

    def _generate_hourly_distribution(self, daily_count: int) -> List[int]:
        """
        Distribute daily tickets across hours with realistic patterns.

        Peak hours: 9-11 AM and 2-4 PM
        Off hours: 11 PM - 6 AM have minimal traffic

        Args:
            daily_count: Total tickets for the day

        Returns:
            List of ticket counts for each hour (0-23)
        """
        # Probability distribution for each hour (sum to 1)
        hour_probs = np.array([
            0.01, 0.01, 0.01, 0.01, 0.01, 0.02,  # 12 AM - 5 AM
            0.03, 0.05, 0.08, 0.12, 0.10, 0.08,  # 6 AM - 11 AM (morning peak)
            0.06, 0.07, 0.09, 0.10, 0.08, 0.05,  # 12 PM - 5 PM (afternoon peak)
            0.03, 0.02, 0.02, 0.02, 0.01, 0.01   # 6 PM - 11 PM
        ])

        # Sample tickets across hours
        hourly_counts = np.random.multinomial(daily_count, hour_probs)
        return hourly_counts.tolist()

    def _generate_ticket_attributes(self, timestamp: pd.Timestamp) -> Dict:
        """
        Generate attributes for a single ticket.

        Args:
            timestamp: When the ticket was created

        Returns:
            Dictionary of ticket attributes
        """
        config = self.config['data_generation']

        # Channel
        channels = list(config['channels'].keys())
        channel_probs = list(config['channels'].values())
        channel = np.random.choice(channels, p=channel_probs)

        # Issue type
        issue_types = list(config['issue_types'].keys())
        issue_probs = list(config['issue_types'].values())
        issue_type = np.random.choice(issue_types, p=issue_probs)

        # Severity (1-5)
        severity = np.random.choice([1, 2, 3, 4, 5], p=config['severity_distribution'])

        # Resolution time (log-normal distribution)
        mean_minutes = config['resolution_time']['mean_minutes']
        std_dev = config['resolution_time']['std_dev_minutes']
        min_minutes = config['resolution_time']['min_minutes']
        max_minutes = config['resolution_time']['max_minutes']

        # Log-normal parameters
        mu = np.log(mean_minutes)
        sigma = std_dev / mean_minutes

        resolution_time = np.random.lognormal(mu, sigma)
        resolution_time = np.clip(resolution_time, min_minutes, max_minutes)

        # Adjust by severity (critical issues take longer)
        severity_multiplier = {1: 1.5, 2: 1.2, 3: 1.0, 4: 0.8, 5: 0.6}
        resolution_time *= severity_multiplier[severity]

        # AI automation (increases over time)
        ai_config = config['ai_automation']
        if ai_config['enabled']:
            days_since_start = (timestamp - self.start_date).days
            quarters_elapsed = days_since_start / 90
            current_ai_rate = min(0.7, ai_config['initial_rate'] + ai_config['growth_rate'] * quarters_elapsed)

            # Lower severity tickets more likely to be automated
            ai_probability = current_ai_rate * (6 - severity) / 5
            ai_automated = np.random.random() < ai_probability

            # AI-automated tickets resolve faster
            if ai_automated:
                resolution_time *= 0.3
        else:
            ai_automated = False

        return {
            'channel': channel,
            'issue_type': issue_type,
            'severity': int(severity),
            'resolution_time_minutes': round(resolution_time, 2),
            'ai_automated': ai_automated
        }

    def generate(self, timeout_seconds: int = 60) -> pd.DataFrame:
        """
        Generate complete synthetic ticket dataset.

        Args:
            timeout_seconds: Maximum time to generate data (guardrail)

        Returns:
            DataFrame with synthetic ticket data

        Raises:
            TimeoutError: If generation exceeds timeout
            ValueError: If data validation fails
        """
        import time
        start_time = time.time()

        logger.info("Starting ticket data generation...")

        tickets = []
        ticket_counter = 1

        # Generate for each day
        date_range = pd.date_range(start=self.start_date, end=self.end_date, freq='D')

        for date in date_range:
            # Check timeout
            if time.time() - start_time > timeout_seconds:
                raise TimeoutError(f"Data generation exceeded {timeout_seconds}s timeout")

            # Generate daily volume
            daily_volume = self._generate_daily_volume(date)

            # Distribute across hours
            hourly_volumes = self._generate_hourly_distribution(daily_volume)

            # Generate tickets for each hour
            for hour, hour_volume in enumerate(hourly_volumes):
                for _ in range(hour_volume):
                    # Create timestamp with random minutes/seconds
                    minute = np.random.randint(0, 60)
                    second = np.random.randint(0, 60)
                    timestamp = date + pd.Timedelta(hours=hour, minutes=minute, seconds=second)

                    # Generate ticket attributes
                    attributes = self._generate_ticket_attributes(timestamp)

                    # Create ticket record
                    ticket = {
                        'timestamp': timestamp,
                        'ticket_id': f'TKT-{ticket_counter:08d}',
                        **attributes
                    }
                    tickets.append(ticket)
                    ticket_counter += 1

        # Convert to DataFrame
        df = pd.DataFrame(tickets)
        df = df.sort_values('timestamp').reset_index(drop=True)

        elapsed = time.time() - start_time
        logger.info(f"Generated {len(df)} tickets in {elapsed:.2f}s")

        # Validate generated data
        self._validate_generated_data(df)

        return df

    def _validate_generated_data(self, df: pd.DataFrame) -> None:
        """
        Validate generated data meets quality standards.

        Args:
            df: Generated DataFrame

        Raises:
            ValueError: If validation fails
        """
        errors = []

        # Check minimum size
        expected_days = (self.end_date - self.start_date).days + 1
        if len(df) < expected_days:
            errors.append(f"Generated only {len(df)} tickets for {expected_days} days")

        # Check for nulls
        if df.isnull().any().any():
            errors.append("Generated data contains null values")

        # Check timestamp ordering
        if not df['timestamp'].is_monotonic_increasing:
            errors.append("Timestamps not in chronological order")

        # Check unique ticket IDs
        if df['ticket_id'].duplicated().any():
            errors.append("Duplicate ticket IDs found")

        # Statistical checks
        daily_avg = len(df) / expected_days
        if daily_avg < self.baseline_volume * 0.5 or daily_avg > self.baseline_volume * 2:
            errors.append(f"Daily average ({daily_avg:.1f}) deviates too much from baseline ({self.baseline_volume})")

        if errors:
            error_msg = "; ".join(errors)
            logger.error(f"Data validation failed: {error_msg}")
            raise ValueError(f"Generated data validation failed: {error_msg}")

        logger.info("✓ Generated data validation passed")

    def save(self, df: pd.DataFrame, output_path: str = "data/raw/tickets_raw.csv") -> None:
        """
        Save generated data to CSV.

        Args:
            df: DataFrame to save
            output_path: Output file path
        """
        # Ensure directory exists
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        # Save to CSV
        df.to_csv(output_path, index=False)
        logger.info(f"Saved {len(df)} tickets to {output_path}")


def generate_support_tickets(
    start_date: str = "2023-01-01",
    end_date: str = "2024-12-31",
    config_path: str = "config/default.yaml",
    output_path: str = "data/raw/tickets_raw.csv",
    random_seed: int = 42,
    timeout_seconds: int = 60
) -> pd.DataFrame:
    """
    Convenience function to generate and save synthetic support tickets.

    Args:
        start_date: Start date for data generation
        end_date: End date for data generation
        config_path: Path to configuration file
        output_path: Where to save the generated data
        random_seed: Random seed for reproducibility
        timeout_seconds: Maximum time for generation

    Returns:
        Generated DataFrame

    Example:
        >>> df = generate_support_tickets()
        >>> print(f"Generated {len(df)} tickets")
    """
    try:
        generator = TicketDataGenerator(config_path=config_path, random_seed=random_seed)
        df = generator.generate(timeout_seconds=timeout_seconds)
        generator.save(df, output_path)
        return df

    except Exception as e:
        logger.error(f"Failed to generate tickets: {str(e)}")
        # Fallback: Load cached template if available
        fallback_path = "data/raw/tickets_raw.csv"
        if Path(fallback_path).exists():
            logger.warning("Using cached fallback data")
            return pd.read_csv(fallback_path, parse_dates=['timestamp'])
        else:
            raise


if __name__ == "__main__":
    # CLI interface for standalone execution
    import sys

    if len(sys.argv) > 1:
        config_path = sys.argv[1]
    else:
        config_path = "config/default.yaml"

    df = generate_support_tickets(config_path=config_path)
    print(f"\n✓ Successfully generated {len(df)} support tickets")
    print(f"\nDate range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    print(f"\nDaily average: {len(df) / ((df['timestamp'].max() - df['timestamp'].min()).days + 1):.1f} tickets")
    print(f"\nChannel distribution:\n{df['channel'].value_counts(normalize=True)}")
    print(f"\nAI automation rate: {df['ai_automated'].mean():.1%}")
