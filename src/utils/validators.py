"""Data validation utilities for SupportForce."""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
from pydantic import BaseModel, Field, field_validator
from datetime import datetime
from loguru import logger


class TicketRecord(BaseModel):
    """Pydantic model for validating ticket records."""

    timestamp: datetime
    ticket_id: str
    channel: str
    issue_type: str
    resolution_time_minutes: float
    severity: int
    ai_automated: bool

    @field_validator('ticket_id')
    @classmethod
    def validate_ticket_id(cls, v: str) -> str:
        """Validate ticket ID format."""
        if not v.startswith('TKT-') or len(v) != 12:
            raise ValueError(f"Invalid ticket ID format: {v}")
        return v

    @field_validator('channel')
    @classmethod
    def validate_channel(cls, v: str) -> str:
        """Validate channel value."""
        valid_channels = ['email', 'chat', 'phone']
        if v not in valid_channels:
            raise ValueError(f"Channel must be one of {valid_channels}")
        return v

    @field_validator('issue_type')
    @classmethod
    def validate_issue_type(cls, v: str) -> str:
        """Validate issue type."""
        valid_types = ['billing', 'technical', 'account', 'feature_request', 'other']
        if v not in valid_types:
            raise ValueError(f"Issue type must be one of {valid_types}")
        return v

    @field_validator('resolution_time_minutes')
    @classmethod
    def validate_resolution_time(cls, v: float) -> float:
        """Validate resolution time is positive and reasonable."""
        if v < 1 or v > 10080:  # Max 1 week
            raise ValueError("Resolution time must be between 1 and 10080 minutes")
        return v

    @field_validator('severity')
    @classmethod
    def validate_severity(cls, v: int) -> int:
        """Validate severity level."""
        if v < 1 or v > 5:
            raise ValueError("Severity must be between 1 and 5")
        return v


class ForecastRecord(BaseModel):
    """Pydantic model for validating forecast records."""

    ds: datetime = Field(description="Date")
    yhat: float = Field(description="Predicted value", gt=0)
    yhat_lower: float = Field(description="Lower confidence bound", gt=0)
    yhat_upper: float = Field(description="Upper confidence bound", gt=0)

    @field_validator('yhat_upper')
    @classmethod
    def validate_bounds(cls, v: float, info) -> float:
        """Ensure upper bound > yhat > lower bound."""
        if 'yhat' in info.data and 'yhat_lower' in info.data:
            if not (info.data['yhat_lower'] <= info.data['yhat'] <= v):
                raise ValueError("Confidence bounds must satisfy: lower <= yhat <= upper")
        return v


def validate_dataframe(
    df: pd.DataFrame,
    schema_path: str = "data/schemas/ticket_schema.json",
    sample_size: int = 100
) -> Tuple[bool, List[str]]:
    """
    Validate a DataFrame against schema and business rules.

    Args:
        df: DataFrame to validate
        schema_path: Path to JSON schema file
        sample_size: Number of rows to validate in detail

    Returns:
        Tuple of (is_valid, list of error messages)
    """
    errors = []

    # Check if DataFrame is empty
    if df.empty:
        errors.append("DataFrame is empty")
        return False, errors

    # Check required columns
    required_cols = [
        'timestamp', 'ticket_id', 'channel', 'issue_type',
        'resolution_time_minutes', 'severity', 'ai_automated'
    ]
    missing_cols = set(required_cols) - set(df.columns)
    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}")
        return False, errors

    # Check for null values
    null_counts = df[required_cols].isnull().sum()
    if null_counts.any():
        errors.append(f"Null values found: {null_counts[null_counts > 0].to_dict()}")

    # Validate timestamp ordering
    if not df['timestamp'].is_monotonic_increasing:
        errors.append("Timestamps are not in chronological order")

    # Check for duplicate ticket IDs
    duplicates = df['ticket_id'].duplicated().sum()
    if duplicates > 0:
        errors.append(f"Found {duplicates} duplicate ticket IDs")

    # Validate sample using Pydantic
    sample_df = df.sample(min(sample_size, len(df)))
    validation_errors = 0

    for idx, row in sample_df.iterrows():
        try:
            TicketRecord(**row.to_dict())
        except Exception as e:
            validation_errors += 1
            if validation_errors <= 5:  # Only log first 5 errors
                errors.append(f"Row {idx} validation error: {str(e)}")

    if validation_errors > 5:
        errors.append(f"... and {validation_errors - 5} more validation errors")

    # Statistical validation
    try:
        # Check ticket volume is reasonable
        daily_tickets = df.groupby(df['timestamp'].dt.date).size()
        if daily_tickets.max() > 10000:
            errors.append(f"Unrealistic daily ticket volume: {daily_tickets.max()}")

        # Check resolution times
        if df['resolution_time_minutes'].mean() > 480:  # 8 hours
            errors.append("Average resolution time exceeds 8 hours")

        # Check channel distribution
        channel_dist = df['channel'].value_counts(normalize=True)
        if any(channel_dist > 0.90):
            errors.append("Channel distribution is too skewed")

    except Exception as e:
        errors.append(f"Statistical validation error: {str(e)}")

    is_valid = len(errors) == 0
    if is_valid:
        logger.info("✓ DataFrame validation passed")
    else:
        logger.warning(f"✗ DataFrame validation failed with {len(errors)} errors")
        for error in errors[:10]:  # Log first 10 errors
            logger.warning(f"  - {error}")

    return is_valid, errors


def validate_forecast(
    forecast_df: pd.DataFrame,
    historical_df: Optional[pd.DataFrame] = None
) -> Tuple[bool, List[str]]:
    """
    Validate forecast DataFrame.

    Args:
        forecast_df: Forecast DataFrame with ds, yhat, yhat_lower, yhat_upper
        historical_df: Optional historical data for sanity checks

    Returns:
        Tuple of (is_valid, list of error messages)
    """
    errors = []

    # Check required columns
    required_cols = ['ds', 'yhat', 'yhat_lower', 'yhat_upper']
    missing_cols = set(required_cols) - set(forecast_df.columns)
    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}")
        return False, errors

    # Check for null values
    if forecast_df[required_cols].isnull().any().any():
        errors.append("Forecast contains null values")

    # Check for negative predictions
    if (forecast_df['yhat'] < 0).any():
        errors.append("Forecast contains negative predictions")

    # Check confidence intervals
    if (forecast_df['yhat_lower'] > forecast_df['yhat']).any():
        errors.append("Lower bound exceeds prediction")

    if (forecast_df['yhat'] > forecast_df['yhat_upper']).any():
        errors.append("Prediction exceeds upper bound")

    # Sanity check against historical data
    if historical_df is not None:
        try:
            hist_max = historical_df.groupby(historical_df['timestamp'].dt.date).size().max()
            forecast_max = forecast_df['yhat'].max()

            if forecast_max > hist_max * 3:
                errors.append(
                    f"Forecast max ({forecast_max:.0f}) exceeds 3x historical max ({hist_max:.0f})"
                )
        except Exception as e:
            errors.append(f"Historical comparison error: {str(e)}")

    is_valid = len(errors) == 0
    if is_valid:
        logger.info("✓ Forecast validation passed")
    else:
        logger.warning(f"✗ Forecast validation failed with {len(errors)} errors")

    return is_valid, errors


def validate_capacity_plan(capacity_df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """
    Validate capacity planning DataFrame.

    Args:
        capacity_df: DataFrame with capacity planning results

    Returns:
        Tuple of (is_valid, list of error messages)
    """
    errors = []

    required_cols = ['date', 'predicted_tickets', 'required_ftes', 'ai_automation_rate']
    missing_cols = set(required_cols) - set(capacity_df.columns)
    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}")
        return False, errors

    # Check FTE counts are positive integers
    if (capacity_df['required_ftes'] < 0).any():
        errors.append("Negative FTE counts found")

    # Check automation rate is between 0 and 1
    if not capacity_df['ai_automation_rate'].between(0, 1).all():
        errors.append("AI automation rate must be between 0 and 1")

    # Check for unrealistic growth
    fte_change = capacity_df['required_ftes'].pct_change()
    if (fte_change.abs() > 0.5).any():
        errors.append("FTE growth exceeds 50% in single period")

    is_valid = len(errors) == 0
    return is_valid, errors
