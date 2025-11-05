# 🚀 Quick Start Guide

## Prerequisites

- Python 3.11 or higher
- pip (Python package manager)
- Git

## Installation (5 minutes)

### 1. Clone and Setup

```bash
# Clone the repository
git clone https://github.com/jaredirish/SupportForce.git
cd SupportForce

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows:
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the Pipeline

```bash
# Generate data, forecast, and launch dashboard (all-in-one)
python run_pipeline.py --launch-dashboard
```

This will:
1. Generate 2 years of synthetic ticket data (~109,000 tickets)
2. Create a 12-month forecast using Prophet
3. Calculate staffing scenarios (5 different AI automation rates)
4. Launch an interactive dashboard at http://localhost:8501

### 3. Explore the Dashboard

Open your browser to `http://localhost:8501` and you'll see:
- Historical ticket trends
- Forecast with confidence intervals
- Capacity planning scenarios
- Cost comparisons

## Alternative: Step-by-Step

If you want more control:

```bash
# Step 1: Generate data
python -m src.data_generation.generator
# Output: data/raw/tickets_raw.csv

# Step 2: Create forecast
python -c "
from src.forecasting.evaluator import forecast_with_fallback
import pandas as pd
df = pd.read_csv('data/raw/tickets_raw.csv', parse_dates=['timestamp'])
forecast, meta = forecast_with_fallback(df)
forecast.to_csv('data/processed/forecast.csv', index=False)
print(f'Forecast generated using {meta[\"method\"]}')
"

# Step 3: Calculate capacity
python -m src.capacity.simulator

# Step 4: Launch dashboard
streamlit run dashboard/app.py
```

## Docker Deployment

Prefer Docker?

```bash
# Build and run with docker-compose
docker-compose up --build

# Access dashboard at http://localhost:8501
```

## Configuration

All settings are in `config/default.yaml`:

```yaml
data_generation:
  ticket_volume:
    baseline: 150  # Change this to match your org's scale

capacity_planning:
  staffing:
    tickets_per_agent_per_week: 40  # Adjust based on your team
```

## Testing

```bash
# Install dev dependencies
pip install -r requirements-dev.txt

# Run tests
pytest tests/ -v

# Check coverage
pytest tests/ --cov=src --cov-report=html
# Open htmlcov/index.html in your browser
```

## Troubleshooting

### "ModuleNotFoundError: No module named 'pandas'"
- Make sure you've activated the virtual environment
- Run `pip install -r requirements.txt`

### "FileNotFoundError: config/default.yaml"
- Make sure you're in the project root directory
- Run `pwd` (or `cd` on Windows) to check

### Prophet installation fails
- You may need system dependencies:
  ```bash
  # macOS
  brew install python@3.11

  # Ubuntu/Debian
  sudo apt-get install python3-dev

  # Then try pip install again
  pip install -r requirements.txt
  ```

### Dashboard shows "Data files missing"
- Run the pipeline first: `python run_pipeline.py`
- Or generate data manually: `python -m src.data_generation.generator`

## Next Steps

1. **Customize the config** - Edit `config/default.yaml` to match your org
2. **Explore the dashboard** - Try different AI automation scenarios
3. **Check the code** - All source is in `src/` with docstrings
4. **Run tests** - Make sure everything works: `pytest tests/ -v`

## Need Help?

- Check the [README](README.md) for detailed documentation
- Review the [Implementation Plan](IMPLEMENTATION_PLAN.md) for architecture details
- Open an issue on GitHub
- Email: jared@example.com

---

**Estimated time to first dashboard:** 5-10 minutes (including dependencies)
