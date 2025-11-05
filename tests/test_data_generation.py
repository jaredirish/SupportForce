"""Tests for data generation module."""

import pytest
import pandas as pd
import numpy as np
from src.data_generation.generator import TicketDataGenerator


class TestTicketDataGenerator:
    """Test suite for TicketDataGenerator."""

    @pytest.fixture
    def generator(self):
        """Create a test generator instance."""
        return TicketDataGenerator(random_seed=42)

    def test_initialization(self, generator):
        """Test generator initializes correctly."""
        assert generator.random_seed == 42
        assert generator.baseline_volume > 0

    def test_generate_creates_dataframe(self, generator):
        """Test that generate() returns a DataFrame."""
        df = generator.generate(timeout_seconds=30)
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0

    def test_required_columns_present(self, generator):
        """Test all required columns are present."""
        df = generator.generate(timeout_seconds=30)

        required_cols = [
            'timestamp', 'ticket_id', 'channel', 'issue_type',
            'resolution_time_minutes', 'severity', 'ai_automated'
        ]

        for col in required_cols:
            assert col in df.columns, f"Missing column: {col}"

    def test_no_null_values(self, generator):
        """Test that generated data has no null values."""
        df = generator.generate(timeout_seconds=30)
        assert not df.isnull().any().any(), "Generated data contains null values"

    def test_timestamps_chronological(self, generator):
        """Test that timestamps are in chronological order."""
        df = generator.generate(timeout_seconds=30)
        assert df['timestamp'].is_monotonic_increasing, "Timestamps not chronological"

    def test_ticket_ids_unique(self, generator):
        """Test that all ticket IDs are unique."""
        df = generator.generate(timeout_seconds=30)
        assert not df['ticket_id'].duplicated().any(), "Duplicate ticket IDs found"

    def test_ticket_id_format(self, generator):
        """Test ticket ID format is correct."""
        df = generator.generate(timeout_seconds=30)
        sample = df['ticket_id'].sample(min(100, len(df)))

        for ticket_id in sample:
            assert ticket_id.startswith('TKT-'), f"Invalid ticket ID format: {ticket_id}"
            assert len(ticket_id) == 12, f"Invalid ticket ID length: {ticket_id}"

    def test_channel_values(self, generator):
        """Test channel values are valid."""
        df = generator.generate(timeout_seconds=30)
        valid_channels = {'email', 'chat', 'phone'}
        assert set(df['channel'].unique()).issubset(valid_channels)

    def test_issue_type_values(self, generator):
        """Test issue type values are valid."""
        df = generator.generate(timeout_seconds=30)
        valid_types = {'billing', 'technical', 'account', 'feature_request', 'other'}
        assert set(df['issue_type'].unique()).issubset(valid_types)

    def test_severity_range(self, generator):
        """Test severity values are in valid range."""
        df = generator.generate(timeout_seconds=30)
        assert df['severity'].min() >= 1
        assert df['severity'].max() <= 5

    def test_resolution_time_positive(self, generator):
        """Test resolution times are positive."""
        df = generator.generate(timeout_seconds=30)
        assert (df['resolution_time_minutes'] > 0).all()

    def test_ai_automated_boolean(self, generator):
        """Test ai_automated is boolean."""
        df = generator.generate(timeout_seconds=30)
        assert df['ai_automated'].dtype == bool

    def test_daily_volume_reasonable(self, generator):
        """Test daily ticket volume is within reasonable bounds."""
        df = generator.generate(timeout_seconds=30)
        daily_counts = df.groupby(df['timestamp'].dt.date).size()

        assert daily_counts.min() > 0, "Some days have zero tickets"
        assert daily_counts.max() < 1000, "Daily volume unrealistically high"

    def test_timeout_enforcement(self, generator):
        """Test that timeout is enforced."""
        with pytest.raises(TimeoutError):
            # Set impossibly short timeout
            generator.generate(timeout_seconds=0.001)

    def test_reproducibility(self):
        """Test that same seed produces same results."""
        gen1 = TicketDataGenerator(random_seed=42)
        gen2 = TicketDataGenerator(random_seed=42)

        df1 = gen1.generate(timeout_seconds=30)
        df2 = gen2.generate(timeout_seconds=30)

        assert len(df1) == len(df2)
        assert (df1['ticket_id'] == df2['ticket_id']).all()
