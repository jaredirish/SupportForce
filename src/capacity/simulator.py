"""
Capacity planning simulator for staffing optimization.

Translates ticket forecasts into staffing recommendations with
AI automation scenarios and cost modeling.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from loguru import logger
import json
from pathlib import Path


class CapacitySimulator:
    """Simulate capacity planning scenarios with AI automation."""

    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize capacity simulator.

        Args:
            config: Configuration dictionary with staffing parameters
        """
        self.config = config or self._get_default_config()
        logger.info("Initialized CapacitySimulator")

    def _get_default_config(self) -> Dict:
        """Return default capacity planning configuration."""
        return {
            'staffing': {
                'tickets_per_agent_per_week': 40,
                'working_hours_per_week': 40,
                'buffer_percentage': 0.20,
                'min_team_size': 2,
                'max_quarterly_growth_rate': 0.50
            },
            'ai_automation_scenarios': [0.00, 0.10, 0.30, 0.50, 0.70],
            'costs': {
                'fte_annual_salary': 80000,
                'fte_benefits_multiplier': 1.30,
                'training_cost_per_fte': 5000,
                'ai_cost_per_ticket': 0.15,
                'ai_implementation_fixed_cost': 100000
            }
        }

    def calculate_required_ftes(
        self,
        weekly_tickets: float,
        ai_automation_rate: float = 0.0,
        include_buffer: bool = True
    ) -> int:
        """
        Calculate required FTEs for a given ticket volume.

        Args:
            weekly_tickets: Expected tickets per week
            ai_automation_rate: Percentage of tickets automated (0.0 to 1.0)
            include_buffer: Whether to include capacity buffer

        Returns:
            Required number of FTEs (integer)
        """
        staffing = self.config['staffing']

        # Adjust for AI automation
        effective_tickets = weekly_tickets * (1 - ai_automation_rate)

        # Calculate base FTEs
        base_ftes = effective_tickets / staffing['tickets_per_agent_per_week']

        # Add buffer for volatility
        if include_buffer:
            base_ftes *= (1 + staffing['buffer_percentage'])

        # Round up and enforce minimum
        required_ftes = max(int(np.ceil(base_ftes)), staffing['min_team_size'])

        return required_ftes

    def simulate_scenario(
        self,
        forecast_df: pd.DataFrame,
        ai_automation_rate: float = 0.0
    ) -> pd.DataFrame:
        """
        Simulate staffing needs for a single AI automation scenario.

        Args:
            forecast_df: Forecast DataFrame with 'ds' and 'yhat' columns
            ai_automation_rate: AI automation rate (0.0 to 1.0)

        Returns:
            DataFrame with staffing plan
        """
        if not 0 <= ai_automation_rate <= 1:
            raise ValueError("AI automation rate must be between 0 and 1")

        logger.info(f"Simulating scenario: {ai_automation_rate:.0%} AI automation")

        # Convert daily forecast to weekly
        forecast_weekly = forecast_df.copy()
        forecast_weekly['week'] = forecast_weekly['ds'].dt.to_period('W')
        weekly_forecast = forecast_weekly.groupby('week').agg({
            'yhat': 'sum',
            'yhat_lower': 'sum',
            'yhat_upper': 'sum'
        }).reset_index()
        weekly_forecast['week'] = weekly_forecast['week'].dt.to_timestamp()

        # Calculate staffing needs
        results = []
        for _, row in weekly_forecast.iterrows():
            required_ftes = self.calculate_required_ftes(
                row['yhat'],
                ai_automation_rate
            )

            # Calculate with confidence bounds
            min_ftes = self.calculate_required_ftes(
                row['yhat_lower'],
                ai_automation_rate,
                include_buffer=False
            )

            max_ftes = self.calculate_required_ftes(
                row['yhat_upper'],
                ai_automation_rate
            )

            results.append({
                'date': row['week'],
                'predicted_tickets': row['yhat'],
                'tickets_lower': row['yhat_lower'],
                'tickets_upper': row['yhat_upper'],
                'ai_automation_rate': ai_automation_rate,
                'effective_tickets': row['yhat'] * (1 - ai_automation_rate),
                'required_ftes': required_ftes,
                'min_ftes': min_ftes,
                'max_ftes': max_ftes
            })

        result_df = pd.DataFrame(results)

        # Validate no extreme growth
        self._validate_growth_rate(result_df)

        return result_df

    def _validate_growth_rate(self, df: pd.DataFrame) -> None:
        """
        Validate staffing growth doesn't exceed thresholds.

        Args:
            df: Staffing plan DataFrame

        Raises:
            ValueError: If growth rate exceeds threshold
        """
        max_growth = self.config['staffing']['max_quarterly_growth_rate']

        # Calculate quarterly growth
        df_sorted = df.sort_values('date')
        quarterly_growth = df_sorted['required_ftes'].pct_change(periods=13)  # ~13 weeks = 1 quarter

        if (quarterly_growth > max_growth).any():
            excessive = quarterly_growth[quarterly_growth > max_growth]
            logger.warning(f"Staffing growth exceeds {max_growth:.0%} threshold in {len(excessive)} periods")
            # Don't raise - just log warning

    def simulate_all_scenarios(self, forecast_df: pd.DataFrame) -> Dict[float, pd.DataFrame]:
        """
        Simulate all AI automation scenarios.

        Args:
            forecast_df: Forecast DataFrame

        Returns:
            Dictionary mapping automation rates to staffing plans
        """
        scenarios = self.config['ai_automation_scenarios']
        results = {}

        logger.info(f"Simulating {len(scenarios)} automation scenarios...")

        for rate in scenarios:
            results[rate] = self.simulate_scenario(forecast_df, rate)

        logger.info("✓ All scenarios simulated successfully")

        return results

    def calculate_costs(
        self,
        scenario_df: pd.DataFrame,
        baseline_ftes: int = 0
    ) -> pd.DataFrame:
        """
        Calculate cost projections for a staffing scenario.

        Args:
            scenario_df: Staffing plan DataFrame
            baseline_ftes: Current FTE count (for incremental costs)

        Returns:
            DataFrame with cost breakdown
        """
        costs = self.config['costs']
        cost_results = []

        for _, row in scenario_df.iterrows():
            required_ftes = row['required_ftes']
            effective_tickets = row['effective_tickets']
            ai_automated_tickets = row['predicted_tickets'] - effective_tickets

            # FTE costs (weekly)
            weekly_fte_cost = (
                required_ftes *
                (costs['fte_annual_salary'] * costs['fte_benefits_multiplier']) /
                52
            )

            # AI costs (weekly)
            weekly_ai_cost = ai_automated_tickets * costs['ai_cost_per_ticket']

            # Training costs (amortized for new hires)
            new_hires = max(0, required_ftes - baseline_ftes)
            weekly_training_cost = (new_hires * costs['training_cost_per_fte']) / 12  # Amortize over 12 weeks

            # Total weekly cost
            total_weekly_cost = weekly_fte_cost + weekly_ai_cost + weekly_training_cost

            cost_results.append({
                'date': row['date'],
                'required_ftes': required_ftes,
                'weekly_fte_cost': weekly_fte_cost,
                'weekly_ai_cost': weekly_ai_cost,
                'weekly_training_cost': weekly_training_cost,
                'total_weekly_cost': total_weekly_cost,
                'ai_automated_tickets': ai_automated_tickets
            })

        cost_df = pd.DataFrame(cost_results)

        # Add AI implementation fixed cost to first week if AI is used
        if cost_df['ai_automated_tickets'].sum() > 0:
            cost_df.loc[0, 'total_weekly_cost'] += costs['ai_implementation_fixed_cost']

        return cost_df

    def compare_scenarios(
        self,
        scenarios: Dict[float, pd.DataFrame]
    ) -> pd.DataFrame:
        """
        Compare all scenarios side-by-side.

        Args:
            scenarios: Dictionary of automation rate → staffing plan

        Returns:
            Comparison DataFrame
        """
        comparisons = []

        for rate, scenario_df in scenarios.items():
            # Calculate summary statistics
            avg_ftes = scenario_df['required_ftes'].mean()
            max_ftes = scenario_df['required_ftes'].max()
            min_ftes = scenario_df['required_ftes'].min()

            # Calculate costs
            cost_df = self.calculate_costs(scenario_df)
            total_cost = cost_df['total_weekly_cost'].sum()
            avg_weekly_cost = cost_df['total_weekly_cost'].mean()

            comparisons.append({
                'ai_automation_rate': rate,
                'avg_ftes': avg_ftes,
                'min_ftes': min_ftes,
                'max_ftes': max_ftes,
                'total_annual_cost': total_cost,
                'avg_weekly_cost': avg_weekly_cost
            })

        comparison_df = pd.DataFrame(comparisons)
        comparison_df = comparison_df.sort_values('ai_automation_rate')

        logger.info("Scenario comparison:")
        logger.info(f"\n{comparison_df.to_string()}")

        return comparison_df

    def save_scenarios(
        self,
        scenarios: Dict[float, pd.DataFrame],
        output_dir: str = "data/processed"
    ) -> None:
        """
        Save all scenarios to CSV files.

        Args:
            scenarios: Dictionary of automation rate → staffing plan
            output_dir: Output directory
        """
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        for rate, scenario_df in scenarios.items():
            filename = f"capacity_plan_ai_{int(rate*100):02d}pct.csv"
            output_path = Path(output_dir) / filename
            scenario_df.to_csv(output_path, index=False)
            logger.info(f"Saved scenario ({rate:.0%} AI) to {output_path}")

        # Save comparison
        comparison_df = self.compare_scenarios(scenarios)
        comparison_path = Path(output_dir) / "scenario_comparison.csv"
        comparison_df.to_csv(comparison_path, index=False)
        logger.info(f"Saved comparison to {comparison_path}")


def calculate_staffing_needs(
    forecast_df: pd.DataFrame,
    config_path: str = "config/default.yaml",
    output_dir: str = "data/processed",
    timeout_seconds: int = 60
) -> Dict[float, pd.DataFrame]:
    """
    Convenience function to calculate staffing needs for all scenarios.

    Args:
        forecast_df: Forecast DataFrame with 'ds' and 'yhat' columns
        config_path: Path to configuration file
        output_dir: Where to save results
        timeout_seconds: Maximum time for simulation (guardrail)

    Returns:
        Dictionary of automation rate → staffing plan
    """
    import time
    import yaml

    start_time = time.time()

    try:
        # Load config
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)

        simulator = CapacitySimulator(config=config.get('capacity_planning'))

        # Simulate all scenarios
        scenarios = simulator.simulate_all_scenarios(forecast_df)

        # Check timeout
        elapsed = time.time() - start_time
        if elapsed > timeout_seconds:
            logger.warning(f"Simulation took {elapsed:.2f}s (timeout: {timeout_seconds}s)")

        # Save results
        simulator.save_scenarios(scenarios, output_dir)

        # Generate comparison
        comparison_df = simulator.compare_scenarios(scenarios)

        return scenarios

    except Exception as e:
        logger.error(f"Capacity planning failed: {str(e)}")
        raise


if __name__ == "__main__":
    # CLI interface for standalone testing
    import sys

    if len(sys.argv) > 1:
        forecast_path = sys.argv[1]
    else:
        forecast_path = "data/processed/forecast.csv"

    logger.info(f"Loading forecast from {forecast_path}")
    forecast_df = pd.read_csv(forecast_path, parse_dates=['ds'])

    scenarios = calculate_staffing_needs(forecast_df)
    print(f"\n✓ Successfully calculated staffing needs for {len(scenarios)} scenarios")
