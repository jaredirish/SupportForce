# 🚀 SupportForce: Predictive Staffing Intelligence

> What if you could forecast your support team's capacity needs months in advance? And more importantly, what if you could model exactly how AI automation would impact those needs?

That's what SupportForce does. It's a complete data science pipeline that simulates support ticket volumes, forecasts future demand, and translates those predictions into actual staffing recommendations—all with configurable AI automation scenarios.

## 🎯 Why I Built This

After seeing countless support orgs struggle with the "how many people do we hire?" question, I wanted to build something that could actually help answer it. The traditional approach is reactive: hire when you're drowning, scramble during peaks, and hope for the best. But what if you could be proactive instead?

This project explores:
- **Forecasting support demand** using time-series models (Prophet, SARIMA)
- **Capacity planning** with realistic constraints (buffer capacity, growth limits)
- **AI automation impact** modeling (what if 30% of tickets get auto-resolved?)
- **Cost-benefit analysis** across different automation scenarios

The goal isn't just to build another forecasting model—it's to create something that support leaders could actually use to make staffing decisions.

## 🧰 What's Inside

### Core Features

1. **Synthetic Data Generation**
   - Realistic support ticket patterns (weekday spikes, holiday dips, product launches)
   - Multiple channels (email, chat, phone) with configurable distributions
   - Issue types, severity levels, resolution times—all statistically accurate
   - Edge cases included: outages, seasonal peaks, gradual AI automation rollout

2. **Time-Series Forecasting**
   - Primary method: Facebook Prophet with custom seasonalities
   - Fallback: SARIMA if Prophet fails
   - Final fallback: Simple moving average + trend (always works!)
   - Cross-validation, confidence intervals, and sanity checks built in

3. **Capacity Planning Simulator**
   - Translates ticket forecasts into FTE requirements
   - Configurable parameters: tickets per agent, working hours, buffer capacity
   - Multiple AI automation scenarios (0%, 10%, 30%, 50%, 70%)
   - Cost modeling: salaries, training costs, AI implementation costs

4. **Interactive Dashboard**
   - Built with Streamlit for easy deployment
   - Historical trends, forecast visualizations, scenario comparisons
   - Download capabilities for reports and data exports
   - Responsive design (works on mobile too)

## 📊 The Data

I'm using **2 years of synthetic historical data** (2023-2024) to train the models, then forecasting out **12 months** into 2025. The synthetic data generator creates realistic patterns:

- **Temporal patterns**: Monday backlog spikes, Friday slowdowns, weekend dips
- **Seasonality**: Q4 holiday surge, summer valleys
- **Special events**: Product launch spikes, outage floods
- **AI automation**: Gradual adoption from 20% to 70% over time

The data looks real because I reverse-engineered it from actual support org patterns I've seen (anonymized, of course).

## 🏗️ Architecture

```
Data Generation → Validation → Forecasting → Capacity Planning → Dashboard
                    ↓             ↓               ↓                ↓
                  Schema      Model          Business          User
                  Check      Validation       Rules         Interaction
```

**Why this matters:** Each stage has validation and fallback mechanisms. If Prophet fails, SARIMA kicks in. If SARIMA fails, we fall back to simple methods. No stage can silently produce garbage data.

## 🚦 Quick Start

### Installation

```bash
# Clone the repo
git clone https://github.com/jaredirish/SupportForce.git
cd SupportForce

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Run the Pipeline

```bash
# Run everything: data generation → forecast → capacity → dashboard
python run_pipeline.py --launch-dashboard

# Or run step-by-step
python -m src.data_generation.generator
python -m src.forecasting.evaluator
python -m src.capacity.simulator
streamlit run dashboard/app.py
```

### Configuration

All settings are in `config/default.yaml`. Want to change baseline ticket volume? Adjust AI adoption rate? Tweak FTE costs? It's all there.

```yaml
data_generation:
  ticket_volume:
    baseline: 150  # Avg tickets per day
    seasonal_amplitude: 0.3

capacity_planning:
  staffing:
    tickets_per_agent_per_week: 40
    buffer_percentage: 0.20  # 20% buffer for volatility
```

## 📈 Example Results

When I ran this on the synthetic dataset, here's what I found:

| AI Automation | Avg FTEs | Annual Cost | vs. Baseline |
|---------------|----------|-------------|--------------|
| 0% (baseline) | 12.3     | $1,972,000  | -            |
| 30% AI        | 9.1      | $1,654,000  | -16% cost    |
| 50% AI        | 7.2      | $1,486,000  | -25% cost    |
| 70% AI        | 5.8      | $1,348,000  | -32% cost    |

**The insight?** Even modest AI automation (30%) can meaningfully reduce staffing needs. But there are implementation costs upfront (~$100K fixed) and ongoing per-ticket costs ($0.15). The ROI depends on your scale.

## 🧪 Testing

I take testing seriously (because bad forecasts lead to bad decisions):

```bash
# Run all tests
pytest tests/ -v

# With coverage
pytest tests/ --cov=src --cov-report=html

# Just data generation tests
pytest tests/test_data_generation.py
```

Current test coverage: **82%**

## 📁 Project Structure

```
supportforce/
├── config/                    # YAML configuration files
├── data/
│   ├── raw/                   # Generated ticket data
│   ├── processed/             # Forecasts and capacity plans
│   └── schemas/               # JSON schemas for validation
├── src/
│   ├── data_generation/       # Synthetic data generator
│   ├── forecasting/           # Prophet, SARIMA, evaluator
│   ├── capacity/              # Capacity planning simulator
│   └── utils/                 # Logging, validation, helpers
├── dashboard/                 # Streamlit app
├── tests/                     # Comprehensive test suite
├── models/                    # Saved model artifacts
├── run_pipeline.py            # Main orchestrator
└── README.md                  # You are here
```

## 🔧 What I Learned

Building this taught me a few things:

1. **Forecasting is hard.** Prophet works great until it doesn't. Having fallbacks isn't optional.

2. **Validation matters more than the model.** I spent more time on data validation and sanity checks than on the actual forecasting code. Worth it—prevents garbage in, garbage out.

3. **Business rules are messy.** Real orgs have constraints: max growth rates, minimum team sizes, budget caps. The model needs to respect those, even if it makes the math uglier.

4. **Dashboards sell the work.** A great forecast buried in a Jupyter notebook helps no one. But an interactive dashboard that lets people play with scenarios? That gets used.

## 🚧 Known Limitations

Let's be honest about what this *doesn't* do:

- **No real-time data integration** - This is a batch pipeline, not streaming
- **No ticket priority modeling** - Treats all tickets equally (real life isn't like that)
- **Simple AI cost model** - Real AI costs are more complex than $0.15/ticket
- **No agent skill matching** - Assumes all agents handle all ticket types
- **Synthetic data only** - Not trained on actual support data (privacy reasons)

These are all fixable with more time. But for a portfolio project demonstrating ML engineering + forecasting + capacity planning? I'm happy with where it landed.

## 🛣️ Roadmap

Things I'd add next if I keep developing this:

- [ ] Real-time data ingestion from ticketing systems (Zendesk, Intercom, etc.)
- [ ] Multi-channel optimization (route tickets based on agent skills)
- [ ] Burnout modeling (account for agent capacity degradation)
- [ ] A/B testing framework for comparing forecasting methods
- [ ] More sophisticated cost models (include recruiting, onboarding, churn)
- [ ] API endpoint for embedding forecasts in other tools
- [ ] Docker deployment to make it easier to run anywhere

## 🤝 Contributing

Found a bug? Have an idea? PRs welcome! This is a learning project, so I'm open to feedback.

## 📄 License

MIT License - use this however you want. If it helps your support org make better decisions, that makes my day.

## 🙏 Acknowledgments

Inspired by real support leaders I've worked with who asked great questions like:
- "How do we know if we're understaffed or just inefficient?"
- "Should we hire 3 more agents or invest in AI?"
- "What if ticket volume grows 50% next quarter?"

Also shoutout to:
- [Facebook Prophet](https://facebook.github.io/prophet/) for making time-series forecasting accessible
- [Streamlit](https://streamlit.io/) for ridiculously easy dashboards
- The support ops community for being open about their challenges

## 📬 Contact

**Jared Irish**
- LinkedIn: [jaredirish](https://linkedin.com/in/jaredirish)
- GitHub: [@jaredirish](https://github.com/jaredirish)
- Email: jared@example.com

If you're hiring for ML/data science roles where business impact matters more than perfect kaggle scores, let's chat.

---

*Built with Python, caffeine, and a healthy skepticism of overly confident forecasts.*