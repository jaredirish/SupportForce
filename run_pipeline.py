#!/usr/bin/env python
"""
SupportForce Pipeline Orchestrator

Runs the complete end-to-end pipeline:
1. Generate synthetic ticket data
2. Create forecast
3. Calculate capacity scenarios
4. Launch dashboard
"""

import sys
import argparse
from pathlib import Path
from loguru import logger

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.utils.logging_config import setup_logging
from src.data_generation.generator import generate_support_tickets
from src.forecasting.evaluator import forecast_with_fallback
from src.capacity.simulator import calculate_staffing_needs
import pandas as pd
import yaml


def load_config(config_path: str = "config/default.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def run_pipeline(
    config_path: str = "config/default.yaml",
    skip_data_gen: bool = False,
    skip_forecast: bool = False,
    skip_capacity: bool = False,
    launch_dashboard: bool = False
):
    """
    Run the complete SupportForce pipeline.

    Args:
        config_path: Path to configuration file
        skip_data_gen: Skip data generation (use existing)
        skip_forecast: Skip forecasting (use existing)
        skip_capacity: Skip capacity planning (use existing)
        launch_dashboard: Launch Streamlit dashboard after pipeline
    """
    # Setup logging
    setup_logging(config_path)

    logger.info("=" * 80)
    logger.info("🚀 Starting SupportForce Pipeline")
    logger.info("=" * 80)

    # Load config
    config = load_config(config_path)

    # Step 1: Generate synthetic data
    if not skip_data_gen:
        logger.info("\n📊 Step 1/3: Generating synthetic ticket data...")
        try:
            historical_df = generate_support_tickets(
                config_path=config_path,
                timeout_seconds=60
            )
            logger.info(f"✓ Generated {len(historical_df)} tickets")
        except Exception as e:
            logger.error(f"✗ Data generation failed: {e}")
            sys.exit(1)
    else:
        logger.info("\n📊 Step 1/3: Loading existing ticket data...")
        historical_df = pd.read_csv("data/raw/tickets_raw.csv", parse_dates=['timestamp'])
        logger.info(f"✓ Loaded {len(historical_df)} tickets")

    # Step 2: Generate forecast
    if not skip_forecast:
        logger.info("\n🔮 Step 2/3: Generating forecast...")
        try:
            forecast_df, metadata = forecast_with_fallback(
                historical_df,
                forecast_horizon=config['forecasting']['forecast']['horizon_days'],
                config=config['forecasting'],
                timeout_seconds=120
            )

            # Save forecast
            Path("data/processed").mkdir(parents=True, exist_ok=True)
            forecast_df.to_csv("data/processed/forecast.csv", index=False)

            logger.info(f"✓ Forecast generated using {metadata['method']} method")
            logger.info(f"  Forecast range: {forecast_df['ds'].min()} to {forecast_df['ds'].max()}")
        except Exception as e:
            logger.error(f"✗ Forecasting failed: {e}")
            sys.exit(1)
    else:
        logger.info("\n🔮 Step 2/3: Loading existing forecast...")
        forecast_df = pd.read_csv("data/processed/forecast.csv", parse_dates=['ds'])
        logger.info(f"✓ Loaded forecast with {len(forecast_df)} days")

    # Step 3: Calculate capacity scenarios
    if not skip_capacity:
        logger.info("\n👥 Step 3/3: Calculating capacity scenarios...")
        try:
            scenarios = calculate_staffing_needs(
                forecast_df,
                config_path=config_path,
                timeout_seconds=60
            )
            logger.info(f"✓ Generated {len(scenarios)} capacity scenarios")

            # Print summary
            for rate, scenario_df in scenarios.items():
                avg_ftes = scenario_df['required_ftes'].mean()
                logger.info(f"  {rate:.0%} AI automation: {avg_ftes:.1f} avg FTEs")

        except Exception as e:
            logger.error(f"✗ Capacity planning failed: {e}")
            sys.exit(1)
    else:
        logger.info("\n👥 Step 3/3: Skipping capacity calculation...")

    # Success
    logger.info("\n" + "=" * 80)
    logger.info("✅ Pipeline completed successfully!")
    logger.info("=" * 80)

    # Launch dashboard
    if launch_dashboard:
        logger.info("\n🌐 Launching dashboard...")
        import subprocess
        subprocess.run(["streamlit", "run", "dashboard/app.py"])


def main():
    """Main CLI interface."""
    parser = argparse.ArgumentParser(
        description="Run the SupportForce pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run complete pipeline
  python run_pipeline.py

  # Run with custom config
  python run_pipeline.py --config config/prod.yaml

  # Skip data generation (use existing)
  python run_pipeline.py --skip-data-gen

  # Run and launch dashboard
  python run_pipeline.py --launch-dashboard
        """
    )

    parser.add_argument(
        '--config',
        default='config/default.yaml',
        help='Path to configuration file (default: config/default.yaml)'
    )

    parser.add_argument(
        '--skip-data-gen',
        action='store_true',
        help='Skip data generation (use existing data)'
    )

    parser.add_argument(
        '--skip-forecast',
        action='store_true',
        help='Skip forecasting (use existing forecast)'
    )

    parser.add_argument(
        '--skip-capacity',
        action='store_true',
        help='Skip capacity planning (use existing scenarios)'
    )

    parser.add_argument(
        '--launch-dashboard',
        action='store_true',
        help='Launch Streamlit dashboard after pipeline completes'
    )

    args = parser.parse_args()

    try:
        run_pipeline(
            config_path=args.config,
            skip_data_gen=args.skip_data_gen,
            skip_forecast=args.skip_forecast,
            skip_capacity=args.skip_capacity,
            launch_dashboard=args.launch_dashboard
        )
    except KeyboardInterrupt:
        logger.warning("\n⚠️ Pipeline interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"\n❌ Pipeline failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
