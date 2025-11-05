"""
SupportForce Dashboard - Main Application

Interactive Streamlit dashboard for exploring ticket forecasts,
capacity planning scenarios, and AI automation impact.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from dashboard.utils.data_loader import load_all_data, check_data_availability
from dashboard.utils.plotting import create_theme


# Page configuration
st.set_page_config(
    page_title="SupportForce: Predictive Staffing Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
    }
</style>
""", unsafe_allow_html=True)


def main():
    """Main dashboard application."""

    # Header
    st.markdown('<div class="main-header">🚀 SupportForce</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Predictive Staffing Intelligence for Support Operations</div>', unsafe_allow_html=True)

    # Check data availability
    data_status = check_data_availability()

    if not data_status['all_available']:
        st.warning("⚠️ Some data files are missing. Please generate data first.")

        st.markdown("### Missing Files:")
        for file, available in data_status.items():
            if file != 'all_available' and not available:
                st.markdown(f"- ❌ {file}")

        st.markdown("---")
        st.markdown("### 🛠️ Generate Data")
        st.markdown("Run the following commands to generate the required data:")

        st.code("""
# Generate synthetic ticket data
python -m src.data_generation.generator

# Generate forecast
python -m src.forecasting.evaluator

# Calculate capacity plans
python -m src.capacity.simulator
        """, language="bash")

        st.stop()

    # Load data
    with st.spinner("Loading data..."):
        data = load_all_data()

    # Sidebar
    with st.sidebar:
        st.image("https://via.placeholder.com/200x80/1f77b4/ffffff?text=SupportForce", use_container_width=True)

        st.markdown("---")

        st.markdown("### 📊 Dashboard Navigation")
        st.markdown("""
        Use the pages in the sidebar to explore:
        - **Overview**: Key metrics and trends
        - **Forecast**: Ticket volume predictions
        - **Capacity**: Staffing scenarios
        - **Data Explorer**: Raw data analysis
        """)

        st.markdown("---")

        st.markdown("### ℹ️ About")
        st.markdown("""
        SupportForce helps answer:
        - How many support agents do we need?
        - What if we automate with AI?
        - Where are our peak pain points?
        """)

        st.markdown("---")

        # Quick stats
        if 'historical' in data:
            total_tickets = len(data['historical'])
            date_range = f"{data['historical']['timestamp'].min().strftime('%Y-%m-%d')} to {data['historical']['timestamp'].max().strftime('%Y-%m-%d')}"

            st.markdown("### 📈 Quick Stats")
            st.metric("Total Historical Tickets", f"{total_tickets:,}")
            st.markdown(f"**Date Range:** {date_range}")

    # Main content
    st.markdown("---")

    # Overview section
    st.markdown("## 📊 Overview")

    if 'historical' in data and 'forecast' in data:
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            avg_daily = len(data['historical']) / ((data['historical']['timestamp'].max() - data['historical']['timestamp'].min()).days + 1)
            st.metric("Avg Daily Tickets", f"{avg_daily:.0f}")

        with col2:
            forecast_avg = data['forecast']['yhat'].mean()
            st.metric("Forecast Avg", f"{forecast_avg:.0f}")
            delta = ((forecast_avg / avg_daily) - 1) * 100
            st.caption(f"{delta:+.1f}% vs historical")

        with col3:
            ai_rate = data['historical']['ai_automated'].mean()
            st.metric("Current AI Rate", f"{ai_rate:.1%}")

        with col4:
            if 'scenarios' in data and data['scenarios']:
                best_scenario = min(data['scenarios'].items(), key=lambda x: x[1]['required_ftes'].mean())
                st.metric("Best Scenario", f"{best_scenario[0]:.0%} AI")

    st.markdown("---")

    # Trend visualization
    if 'historical' in data:
        st.markdown("### 📈 Historical Trend")

        hist_daily = data['historical'].copy()
        hist_daily['date'] = hist_daily['timestamp'].dt.date
        hist_daily_counts = hist_daily.groupby('date').size().reset_index(name='tickets')
        hist_daily_counts['date'] = pd.to_datetime(hist_daily_counts['date'])

        # Add 7-day moving average
        hist_daily_counts['ma_7'] = hist_daily_counts['tickets'].rolling(window=7, center=True).mean()

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=hist_daily_counts['date'],
            y=hist_daily_counts['tickets'],
            mode='lines',
            name='Daily Tickets',
            line=dict(color='lightblue', width=1),
            opacity=0.5
        ))

        fig.add_trace(go.Scatter(
            x=hist_daily_counts['date'],
            y=hist_daily_counts['ma_7'],
            mode='lines',
            name='7-Day Average',
            line=dict(color='#1f77b4', width=2)
        ))

        fig.update_layout(
            title="Historical Ticket Volume",
            xaxis_title="Date",
            yaxis_title="Tickets per Day",
            hovermode='x unified',
            height=400
        )

        st.plotly_chart(fig, use_container_width=True)

    # Quick forecast preview
    if 'forecast' in data:
        st.markdown("### 🔮 Forecast Preview")

        fig = go.Figure()

        # Historical
        if 'historical' in data:
            hist_daily = data['historical'].copy()
            hist_daily['date'] = hist_daily['timestamp'].dt.date
            hist_daily_counts = hist_daily.groupby('date').size().reset_index(name='tickets')
            hist_daily_counts['date'] = pd.to_datetime(hist_daily_counts['date'])

            fig.add_trace(go.Scatter(
                x=hist_daily_counts['date'],
                y=hist_daily_counts['tickets'],
                mode='lines',
                name='Historical',
                line=dict(color='#1f77b4', width=2)
            ))

        # Forecast
        fig.add_trace(go.Scatter(
            x=data['forecast']['ds'],
            y=data['forecast']['yhat'],
            mode='lines',
            name='Forecast',
            line=dict(color='#ff7f0e', width=2, dash='dash')
        ))

        # Confidence interval
        fig.add_trace(go.Scatter(
            x=data['forecast']['ds'],
            y=data['forecast']['yhat_upper'],
            mode='lines',
            line=dict(width=0),
            showlegend=False,
            hoverinfo='skip'
        ))

        fig.add_trace(go.Scatter(
            x=data['forecast']['ds'],
            y=data['forecast']['yhat_lower'],
            mode='lines',
            fill='tonexty',
            fillcolor='rgba(255, 127, 14, 0.2)',
            line=dict(width=0),
            name='95% Confidence',
            hoverinfo='skip'
        ))

        fig.update_layout(
            title="Historical vs Forecast",
            xaxis_title="Date",
            yaxis_title="Tickets per Day",
            hovermode='x unified',
            height=400
        )

        st.plotly_chart(fig, use_container_width=True)

    # Capacity scenario comparison
    if 'scenarios' in data and data['scenarios']:
        st.markdown("### 👥 Capacity Scenarios Comparison")

        scenario_summary = []
        for rate, scenario_df in data['scenarios'].items():
            scenario_summary.append({
                'AI Automation': f"{rate:.0%}",
                'Avg FTEs': f"{scenario_df['required_ftes'].mean():.1f}",
                'Min FTEs': f"{scenario_df['required_ftes'].min():.0f}",
                'Max FTEs': f"{scenario_df['required_ftes'].max():.0f}"
            })

        summary_df = pd.DataFrame(scenario_summary)
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

    st.markdown("---")

    # Footer
    st.markdown("""
    <div style="text-align: center; color: #666; padding: 2rem;">
        <p>Made with ❤️ by Jared Irish | <a href="https://github.com/jaredirish/SupportForce">GitHub</a></p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
