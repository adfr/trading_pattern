# CLAUDE.md - AI Assistant Guide for IBKR AI Trading System

## Project Overview

This is an **AI-powered algorithmic trading system** for Interactive Brokers (IBKR). It uses Claude AI to generate, backtest, and deploy trading patterns. The system is designed for rigorous pattern validation with statistical significance before live trading.

**Key Technologies:**
- Python 3.10+
- Claude AI (Anthropic) for pattern generation
- Interactive Brokers TWS/Gateway API via `ib_insync`
- SQLite database via SQLAlchemy
- Click CLI framework with Rich for terminal output

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           IBKR AI Trading System                            │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐  │
│  │   Claude    │───▶│  Strategy   │───▶│  Backtest   │───▶│ Production  │  │
│  │  AI Engine  │    │  Generator  │    │   Engine    │    │   Deploy    │  │
│  └─────────────┘    └─────────────┘    └─────────────┘    └─────────────┘  │
│         │                  │                  │                  │          │
│         ▼                  ▼                  ▼                  ▼          │
│  ┌─────────────────────────────────────────────────────────────────────────┐│
│  │                        Core Infrastructure                              ││
│  │  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐     ││
│  │  │  Config  │ │  Events  │ │ Database │ │  Logger  │ │   Risk   │     ││
│  │  └──────────┘ └──────────┘ └──────────┘ └──────────┘ └──────────┘     ││
│  └─────────────────────────────────────────────────────────────────────────┘│
│         │                                                     │             │
│         ▼                                                     ▼             │
│  ┌─────────────┐                                      ┌─────────────┐      │
│  │  IBKR API   │◀────────────────────────────────────▶│  Execution  │      │
│  │   Client    │                                      │   Engine    │      │
│  └─────────────┘                                      └─────────────┘      │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Code Structure

```
trading_pattern/
├── config/
│   ├── config.yaml           # Main configuration (gitignored)
│   └── config.example.yaml   # Example configuration template
├── src/
│   ├── __init__.py
│   ├── cli.py                # Command-line interface (entry point)
│   ├── core/                 # Core infrastructure
│   │   ├── config.py         # Configuration management (dataclasses)
│   │   ├── events.py         # Event-driven pub/sub system (EventBus)
│   │   ├── database.py       # SQLite via SQLAlchemy (Pattern, Trade, BacktestResult)
│   │   ├── logger.py         # Logging setup
│   │   └── exceptions.py     # Custom exception hierarchy
│   ├── data/                 # Data layer
│   │   ├── ibkr_client.py    # IBKR TWS/Gateway connection (ib_insync)
│   │   ├── market_data.py    # Real-time & historical data management
│   │   └── historical.py     # Historical data retrieval
│   ├── ai/                   # AI integration
│   │   ├── claude_client.py  # Anthropic API client wrapper
│   │   ├── pattern_generator.py  # AI pattern generation logic
│   │   └── prompts.py        # Prompt templates for Claude
│   ├── strategy/             # Strategy layer
│   │   ├── pattern.py        # PatternDefinition, PatternMatcher, PatternMatch
│   │   ├── pattern_manager.py # Singleton pattern manager for persistent patterns
│   │   ├── signal.py         # Signal generation (SignalGenerator, SignalType)
│   │   └── risk.py           # Risk management (position sizing, limits)
│   ├── backtest/             # Backtesting
│   │   ├── engine.py         # BacktestEngine, BacktestResult
│   │   ├── metrics.py        # MetricsCalculator, PerformanceMetrics
│   │   └── optimizer.py      # Walk-forward optimization
│   └── execution/            # Live trading
│       ├── live_trader.py    # LiveTrader main loop
│       ├── order_manager.py  # Order creation and submission
│       └── position_tracker.py # Position tracking and P&L
├── tests/                    # Test suite
│   ├── test_patterns.py      # Pattern matching tests
│   ├── test_backtest.py      # Backtesting tests
│   └── test_execution.py     # Execution tests
├── requirements.txt          # Python dependencies
├── .env.example              # Environment variable template
└── README.md                 # User documentation
```

## Key Components

### 1. CLI (`src/cli.py`)
Entry point for all operations. Commands:
- `generate` - Generate trading patterns using Claude AI
- `backtest` - Backtest patterns against historical data
- `deploy` - Deploy patterns for live trading
- `trade` - Start live/paper trading
- `connect` - Test IBKR connection
- `status` - View system status
- `patterns` - List all patterns
- `view-pattern` - View detailed pattern info
- `performance` - View trading performance
- `positions` - View open positions

### 2. Configuration (`src/core/config.py`)
Uses dataclasses for type-safe configuration:
- `IBKRConfig` - Connection settings (host, port, client_id)
- `AIConfig` - Claude model settings
- `TradingConfig` - Trading parameters (symbols, position sizes)
- `RiskConfig` - Risk management limits
- `BacktestConfig` - Backtest validation criteria
- `PatternConfig` - Pattern generation settings

### 3. Event System (`src/core/events.py`)
Thread-safe pub/sub event bus for loose coupling:
- `EventType` enum defines all events (TICK, BAR, ORDER_*, POSITION_*, etc.)
- `EventBus` manages subscriptions and publishing
- Global singleton via `get_event_bus()`

### 4. Database (`src/core/database.py`)
SQLAlchemy models:
- `Pattern` - AI-generated trading patterns
- `Trade` - Executed trades (paper/live/backtest)
- `BacktestResult` - Backtest performance records
- `MarketData` - Cached market data

### 5. Pattern System (`src/strategy/pattern.py`)
- `PatternDefinition` - Pattern structure with conditions, entry/exit rules
- `PatternMatcher` - Evaluates patterns against market data
- `PatternMatch` - Match results with confidence scores
- Built-in indicator calculations (SMA, EMA, RSI, MACD, BBands, ATR)

### 6. IBKR Client (`src/data/ibkr_client.py`)
Full IBKR integration using `ib_insync`:
- Historical and real-time data
- Order types: Market, Limit, Stop, Bracket
- Position and account management
- Event callbacks for order status

## Development Workflow

### Setup
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Copy configuration
cp config/config.example.yaml config/config.yaml
# Edit config/config.yaml with your settings

# Set API key
export ANTHROPIC_API_KEY=your_key_here
```

### Running Tests
```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_patterns.py

# Run with coverage
pytest --cov=src --cov-report=html

# Run with verbose output
pytest -v
```

### Common Development Tasks
```bash
# Generate a pattern
python -m src.cli generate --symbol QQQ --timeframe 1min

# Backtest all pending patterns
python -m src.cli backtest --all

# Backtest with walk-forward optimization
python -m src.cli backtest --pattern-id <id> --walk-forward

# Test IBKR connection
python -m src.cli connect

# Start paper trading
python -m src.cli trade --mode paper

# View pattern details
python -m src.cli view-pattern --pattern-id <id>
```

## Code Conventions

### Pattern Structure (JSON)
Patterns generated by Claude follow this structure:
```json
{
  "name": "pattern_name_snake_case",
  "pattern_type": "bullish|bearish|neutral",
  "detection": {
    "conditions": [
      {"indicator": "...", "operator": ">", "value": "...", "lookback": 0}
    ],
    "min_conditions_met": 2
  },
  "entry": {"signal": "...", "order_type": "market"},
  "exit": {
    "stop_loss": {"type": "atr|percent", "value": 2.0},
    "take_profit": {"type": "atr|percent", "value": 3.0},
    "time_exit": {"enabled": true, "bars": 60}
  },
  "filters": {...},
  "risk": {...}
}
```

### Indicator References
Valid indicators for pattern conditions:
- Price: `close`, `open`, `high`, `low`, `volume`
- Moving Averages: `sma_20`, `sma_50`, `ema_9`, `ema_21`
- Momentum: `rsi_14`, `macd`, `macd_signal`, `macd_hist`
- Volatility: `bbands_upper`, `bbands_lower`, `bbands_middle`, `atr_14`
- Volume: `volume_sma_20`

### Operators
- Comparison: `>`, `<`, `>=`, `<=`, `==`
- Crossover: `crosses_above`, `crosses_below`

### Backtest Validation Criteria
Patterns must meet these thresholds (configurable in `config.yaml`):
- Minimum 30 trades for statistical significance
- Win rate > 40% (mean-reversion) or > 50% (trend-following)
- Profit factor > 1.5
- Sharpe ratio > 1.0
- Max drawdown < 15%
- t-test p-value < 0.05

### Error Handling
Custom exception hierarchy in `src/core/exceptions.py`:
- `TradingSystemError` - Base exception
- `ConfigurationError` - Config issues
- `IBKRConnectionError` - IBKR connection failures
- `RiskLimitExceeded` - Risk limit breaches
- `BacktestError` - Backtesting failures
- `OrderError` - Order execution errors

## Important Files to Understand

| File | Purpose |
|------|---------|
| `src/cli.py` | All CLI commands and user interaction |
| `src/core/config.py` | Configuration schema and loading |
| `src/ai/prompts.py` | Prompt templates for Claude |
| `src/strategy/pattern.py` | Pattern matching logic |
| `src/backtest/engine.py` | Backtesting simulation |
| `src/execution/live_trader.py` | Live trading loop |
| `config/config.example.yaml` | Configuration reference |

## Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `ANTHROPIC_API_KEY` | Claude API key | Yes |

## Risk Management Rules

The system enforces strict risk limits:
- **Position Sizing**: Kelly criterion with 0.25 fractional Kelly
- **Max Position**: 5% of account per trade
- **Max Exposure**: 30% total account exposure
- **Daily Loss Limit**: 2% maximum daily loss
- **Stop Loss**: ATR-based dynamic stops (2x ATR default)

## Data Flow

1. **Pattern Generation**:
   IBKR Data → Claude AI → Pattern JSON → Database

2. **Backtesting**:
   Pattern + IBKR Historical Data → BacktestEngine → Metrics → Validation

3. **Live Trading**:
   Pattern → SignalGenerator → RiskManager → OrderManager → IBKR

## Testing Guidelines

### Test Structure
```python
@pytest.fixture
def sample_data():
    """Create sample OHLCV data."""
    # Return pandas DataFrame with OHLCV columns

@pytest.fixture
def sample_pattern():
    """Create sample pattern dictionary."""
    # Return pattern following JSON schema

class TestClassName:
    def test_specific_behavior(self, sample_data, sample_pattern):
        # Arrange, Act, Assert pattern
```

### Running Tests
- Tests use pytest fixtures for data setup
- Mock IBKR connections for unit tests
- Use `pytest-asyncio` for async tests

## Common Issues & Solutions

### IBKR Connection Failed
1. Ensure TWS/Gateway is running
2. Enable API: Configure → API → Settings → Enable ActiveX and Socket Clients
3. Verify port matches config (7497 paper, 7496 live)
4. Add 127.0.0.1 to Trusted IPs

### Pattern Generation Fails
1. Check ANTHROPIC_API_KEY is set
2. Ensure IBKR connection for market data
3. Verify sufficient data (min 7 days recommended)

### Backtest Has No Trades
1. Check pattern conditions aren't too restrictive
2. Verify min_conditions_met isn't too high
3. Check filters aren't excluding all signals
4. Ensure warmup period (50 bars) allows enough data

## Git Workflow

- Main branch: `main`
- Feature branches: `feature/<description>`
- Bugfix branches: `bugfix/<description>`
- Commit messages: Use imperative mood, be concise

## Dependencies Summary

**Core:**
- `numpy`, `pandas` - Data manipulation
- `scipy` - Statistical calculations
- `sqlalchemy` - Database ORM

**IBKR:**
- `ib_insync` - IBKR API wrapper

**AI:**
- `anthropic` - Claude API client

**CLI:**
- `click` - Command-line interface
- `rich` - Terminal formatting

**Technical Analysis:**
- `pandas-ta` - Technical indicators

**Testing:**
- `pytest`, `pytest-asyncio`, `pytest-cov`
