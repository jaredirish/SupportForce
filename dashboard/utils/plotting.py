"""Plotting utilities for dashboard visualizations."""

import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from typing import List, Optional


# Color palette
COLORS = {
    'primary': '#1f77b4',
    'secondary': '#ff7f0e',
    'success': '#2ca02c',
    'danger': '#d62728',
    'warning': '#ff9f40',
    'info': '#9467bd',
    'light': '#f0f2f6',
    'dark': '#333333'
}


def create_theme() -> dict:
    """
    Create consistent Plotly theme.

    Returns:
        Theme configuration dictionary
    """
    return {
        'layout': {
            'font': {'family': 'Arial, sans-serif', 'size': 12},
            'plot_bgcolor': 'white',
            'paper_bgcolor': 'white',
            'hovermode': 'x unified',
            'margin': {'t': 40, 'b': 40, 'l': 60, 'r': 40}
        }
    }


def plot_historical_with_forecast(
    historical_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    title: str = "Historical vs Forecast"
) -> go.Figure:
    """
    Create combined historical and forecast plot.

    Args:
        historical_df: Historical data
        forecast_df: Forecast data
        title: Chart title

    Returns:
        Plotly figure
    """
    fig = go.Figure()

    # Historical data
    hist_daily = historical_df.copy()
    hist_daily['date'] = hist_daily['timestamp'].dt.date
    hist_daily_counts = hist_daily.groupby('date').size().reset_index(name='tickets')
    hist_daily_counts['date'] = pd.to_datetime(hist_daily_counts['date'])

    fig.add_trace(go.Scatter(
        x=hist_daily_counts['date'],
        y=hist_daily_counts['tickets'],
        mode='lines',
        name='Historical',
        line=dict(color=COLORS['primary'], width=2)
    ))

    # Forecast
    fig.add_trace(go.Scatter(
        x=forecast_df['ds'],
        y=forecast_df['yhat'],
        mode='lines',
        name='Forecast',
        line=dict(color=COLORS['secondary'], width=2, dash='dash')
    ))

    # Confidence interval
    fig.add_trace(go.Scatter(
        x=forecast_df['ds'],
        y=forecast_df['yhat_upper'],
        mode='lines',
        line=dict(width=0),
        showlegend=False,
        hoverinfo='skip'
    ))

    fig.add_trace(go.Scatter(
        x=forecast_df['ds'],
        y=forecast_df['yhat_lower'],
        mode='lines',
        fill='tonexty',
        fillcolor=f'rgba(255, 127, 14, 0.2)',
        line=dict(width=0),
        name='95% Confidence',
        hoverinfo='skip'
    ))

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Tickets per Day",
        hovermode='x unified',
        height=500
    )

    return fig


def plot_capacity_scenarios(
    scenarios: dict,
    title: str = "Staffing Requirements by Scenario"
) -> go.Figure:
    """
    Plot multiple capacity scenarios.

    Args:
        scenarios: Dictionary of automation rate → DataFrame
        title: Chart title

    Returns:
        Plotly figure
    """
    fig = go.Figure()

    for rate, scenario_df in sorted(scenarios.items()):
        fig.add_trace(go.Scatter(
            x=scenario_df['date'],
            y=scenario_df['required_ftes'],
            mode='lines',
            name=f'{rate:.0%} AI Automation',
            line=dict(width=2)
        ))

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Required FTEs",
        hovermode='x unified',
        height=500
    )

    return fig


def plot_scenario_comparison(
    comparison_df: pd.DataFrame,
    title: str = "Scenario Cost Comparison"
) -> go.Figure:
    """
    Create bar chart comparing scenarios.

    Args:
        comparison_df: Scenario comparison DataFrame
        title: Chart title

    Returns:
        Plotly figure
    """
    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=[f"{rate:.0%}" for rate in comparison_df['ai_automation_rate']],
        y=comparison_df['avg_ftes'],
        name='Average FTEs',
        marker_color=COLORS['primary']
    ))

    fig.update_layout(
        title=title,
        xaxis_title="AI Automation Rate",
        yaxis_title="Average FTEs",
        height=400
    )

    return fig


def plot_channel_distribution(
    df: pd.DataFrame,
    title: str = "Ticket Channel Distribution"
) -> go.Figure:
    """
    Create pie chart of channel distribution.

    Args:
        df: DataFrame with 'channel' column
        title: Chart title

    Returns:
        Plotly figure
    """
    channel_counts = df['channel'].value_counts()

    fig = go.Figure(data=[go.Pie(
        labels=channel_counts.index,
        values=channel_counts.values,
        hole=0.4,
        marker_colors=[COLORS['primary'], COLORS['secondary'], COLORS['success']]
    )])

    fig.update_layout(
        title=title,
        height=400
    )

    return fig


def plot_time_series_decomposition(
    df: pd.DataFrame,
    title: str = "Ticket Volume Decomposition"
) -> go.Figure:
    """
    Plot time series with trend and seasonality.

    Args:
        df: DataFrame with timestamp and ticket counts
        title: Chart title

    Returns:
        Plotly figure
    """
    # Aggregate to daily
    daily_df = df.copy()
    daily_df['date'] = daily_df['timestamp'].dt.date
    daily_counts = daily_df.groupby('date').size().reset_index(name='tickets')
    daily_counts['date'] = pd.to_datetime(daily_counts['date'])

    # Calculate moving averages for trend
    daily_counts['ma_7'] = daily_counts['tickets'].rolling(window=7, center=True).mean()
    daily_counts['ma_30'] = daily_counts['tickets'].rolling(window=30, center=True).mean()

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=daily_counts['date'],
        y=daily_counts['tickets'],
        mode='lines',
        name='Daily',
        line=dict(color='lightblue', width=1),
        opacity=0.5
    ))

    fig.add_trace(go.Scatter(
        x=daily_counts['date'],
        y=daily_counts['ma_7'],
        mode='lines',
        name='7-Day MA',
        line=dict(color=COLORS['primary'], width=2)
    ))

    fig.add_trace(go.Scatter(
        x=daily_counts['date'],
        y=daily_counts['ma_30'],
        mode='lines',
        name='30-Day MA',
        line=dict(color=COLORS['danger'], width=2, dash='dash')
    ))

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Tickets",
        hovermode='x unified',
        height=500
    )

    return fig


def plot_ai_automation_impact(
    df: pd.DataFrame,
    title: str = "AI Automation Impact Over Time"
) -> go.Figure:
    """
    Plot AI automation rate over time.

    Args:
        df: DataFrame with timestamp and ai_automated
        title: Chart title

    Returns:
        Plotly figure
    """
    # Calculate weekly automation rate
    df_copy = df.copy()
    df_copy['week'] = df_copy['timestamp'].dt.to_period('W')
    weekly_ai_rate = df_copy.groupby('week')['ai_automated'].mean().reset_index()
    weekly_ai_rate['week'] = weekly_ai_rate['week'].dt.to_timestamp()

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=weekly_ai_rate['week'],
        y=weekly_ai_rate['ai_automated'] * 100,
        mode='lines+markers',
        name='AI Automation Rate',
        line=dict(color=COLORS['success'], width=2),
        marker=dict(size=6)
    ))

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="AI Automation Rate (%)",
        hovermode='x unified',
        height=400
    )

    return fig
