"""Backtesting engine."""

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

import numpy as np
import pandas as pd

from ..core.config import Config
from ..core.database import Database
from ..core.events import Event, EventBus, EventType, get_event_bus
from ..core.logger import get_logger
from ..strategy.pattern import PatternDefinition, PatternMatcher
from ..strategy.pattern_manager import get_pattern_manager
from ..strategy.signal import Signal, SignalGenerator, SignalType
from .metrics import MetricsCalculator, PerformanceMetrics

logger = get_logger(__name__)


@dataclass
class BacktestResult:
    """Results from a backtest run."""
    pattern_id: str
    pattern_name: str
    start_date: datetime
    end_date: datetime
    initial_capital: float
    final_capital: float

    # Trades
    trades: list[dict[str, Any]] = field(default_factory=list)

    # Metrics
    metrics: Optional[PerformanceMetrics] = None

    # Validation
    passed: bool = False
    failure_reasons: list[str] = field(default_factory=list)

    # Equity curve
    equity_curve: Optional[np.ndarray] = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for storage."""
        return {
            "pattern_id": self.pattern_id,
            "pattern_name": self.pattern_name,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "initial_capital": self.initial_capital,
            "final_capital": self.final_capital,
            "total_trades": len(self.trades),
            "winning_trades": self.metrics.winning_trades if self.metrics else 0,
            "losing_trades": self.metrics.losing_trades if self.metrics else 0,
            "win_rate": self.metrics.win_rate if self.metrics else 0,
            "profit_factor": self.metrics.profit_factor if self.metrics else 0,
            "sharpe_ratio": self.metrics.sharpe_ratio if self.metrics else 0,
            "sortino_ratio": self.metrics.sortino_ratio if self.metrics else 0,
            "max_drawdown": self.metrics.max_drawdown if self.metrics else 0,
            "total_return": self.metrics.total_return if self.metrics else 0,
            "annualized_return": self.metrics.annualized_return if self.metrics else 0,
            "t_statistic": self.metrics.t_statistic if self.metrics else 0,
            "p_value": self.metrics.p_value if self.metrics else 1,
            "passed": self.passed,
            "failure_reasons": self.failure_reasons,
            "detailed_results": {
                "trades": self.trades,
                "metrics": self.metrics.to_dict() if self.metrics else {},
            }
        }


class BacktestEngine:
    """
    Rigorous backtesting engine for pattern evaluation.

    Simulates trading with realistic constraints and calculates
    comprehensive performance metrics.
    """

    def __init__(
        self,
        config: Config,
        database: Optional[Database] = None,
        event_bus: Optional[EventBus] = None,
    ):
        """
        Initialize backtest engine.

        Args:
            config: Configuration object
            database: Database for storing results (optional)
            event_bus: Event bus (optional)
        """
        self.config = config
        self.database = database
        self.event_bus = event_bus or get_event_bus()
        self.metrics_calculator = MetricsCalculator()

        # Pattern manager for persistent patterns
        self.pattern_manager = get_pattern_manager(database)

        # Simulation parameters (realistic futures-like setup)
        self.initial_capital = 50000  # $50,000 base capital
        self.leverage = 20  # 20x leverage (like futures)
        self.effective_capital = self.initial_capital * self.leverage  # $1,000,000 buying power
        # IBKR commission: Fixed $1.10 per trade (not percentage-based)
        self.commission_fixed = 1.10  # $1.10 per trade for IBKR
        self.slippage = 0.0001  # 0.01% slippage (1 cent per $100, realistic for liquid stocks)

    def run(
        self,
        pattern: dict[str, Any],
        data: pd.DataFrame,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
    ) -> BacktestResult:
        """
        Run backtest for a pattern.

        Args:
            pattern: Pattern dictionary
            data: OHLCV DataFrame
            start_date: Backtest start date (optional)
            end_date: Backtest end date (optional)

        Returns:
            BacktestResult object
        """
        # Filter data by date range
        # Handle timezone-aware comparisons
        if start_date:
            # If data.index is timezone-aware, make start_date timezone-aware too
            if hasattr(data.index, 'tz') and data.index.tz is not None:
                if start_date.tzinfo is None:
                    import pytz
                    start_date = pytz.timezone('US/Eastern').localize(start_date)
            data = data[data.index >= start_date]
        if end_date:
            # If data.index is timezone-aware, make end_date timezone-aware too
            if hasattr(data.index, 'tz') and data.index.tz is not None:
                if end_date.tzinfo is None:
                    import pytz
                    end_date = pytz.timezone('US/Eastern').localize(end_date)
            data = data[data.index <= end_date]

        if data.empty:
            return self._create_empty_result(pattern)

        # CRITICAL: Clear existing patterns from singleton PatternManager
        # to ensure we only test the current pattern
        pattern_id = pattern.get("id")
        for existing_id in list(self.pattern_manager.pattern_matcher._patterns.keys()):
            if existing_id != pattern_id:
                self.pattern_manager.remove_pattern(existing_id)

        # Extract the pattern definition from the database row
        # Database returns {id, name, definition: {...}, ...} but we need the definition dict
        pattern_to_add = pattern.get("definition", pattern)
        if not pattern_to_add.get("id"):
            # If definition doesn't have ID, copy it from the database row
            pattern_to_add["id"] = pattern["id"]

        # Add pattern to manager (keeps it in memory after backtest)
        pattern_def = self.pattern_manager.add_pattern(pattern_to_add)
        signal_generator = SignalGenerator(self.pattern_manager.pattern_matcher)

        # Publish start event
        self.event_bus.publish(Event(
            type=EventType.BACKTEST_START,
            data={"pattern_id": pattern.get("id"), "bars": len(data)},
            source="BacktestEngine"
        ))

        # Run simulation
        result = self._simulate(
            pattern=pattern_def,
            data=data,
            signal_generator=signal_generator,
        )

        result.pattern_id = pattern.get("id", "")
        result.pattern_name = pattern.get("name", "")
        result.start_date = data.index[0] if hasattr(data.index[0], "isoformat") else datetime.now()
        result.end_date = data.index[-1] if hasattr(data.index[-1], "isoformat") else datetime.now()

        # Calculate metrics
        result.metrics = self.metrics_calculator.calculate(
            trades=result.trades,
            equity_curve=result.equity_curve,
            initial_capital=self.initial_capital,
        )

        # Validate against criteria
        result.passed, result.failure_reasons = self.metrics_calculator.validate_against_criteria(
            result.metrics,
            {
                "min_trades": self.config.backtest.min_trades,
                "min_win_rate": self.config.backtest.min_win_rate,
                "min_profit_factor": self.config.backtest.min_profit_factor,
                "min_sharpe_ratio": self.config.backtest.min_sharpe_ratio,
                "max_drawdown": self.config.backtest.max_drawdown,
            }
        )

        # Store result in database
        if self.database:
            self.database.save_backtest_result(result.to_dict())

        # Publish complete event
        self.event_bus.publish(Event(
            type=EventType.BACKTEST_COMPLETE,
            data={
                "pattern_id": result.pattern_id,
                "passed": result.passed,
                "total_trades": len(result.trades),
            },
            source="BacktestEngine"
        ))

        return result

    def _simulate(
        self,
        pattern: PatternDefinition,
        data: pd.DataFrame,
        signal_generator: SignalGenerator,
    ) -> BacktestResult:
        """Run the trading simulation."""
        result = BacktestResult(
            pattern_id="",
            pattern_name="",
            start_date=datetime.now(),
            end_date=datetime.now(),
            initial_capital=self.initial_capital,
            final_capital=self.initial_capital,
        )

        # State tracking
        capital = self.initial_capital
        position: Optional[dict] = None
        equity_values = [capital]
        self._trade_count = []  # Track trade count for logging
        self._cumulative_pnl = 0  # Track cumulative P&L

        logger.info(f"=== BACKTEST START: {pattern.name} | Capital: ${self.initial_capital:,.0f} | Leverage: {self.leverage}x | Buying Power: ${self.effective_capital:,.0f} ===")

        # Iterate through data
        for i in range(50, len(data)):  # Start after warmup period
            current_data = data.iloc[:i+1]
            current_bar = data.iloc[i]
            current_time = data.index[i]

            # Check exit conditions if in position
            if position:
                exit_signal, exit_price = self._check_exit(
                    position=position,
                    current_bar=current_bar,
                    current_bar_idx=i,
                    pattern=pattern,
                )

                if exit_signal:
                    # Execute exit at the actual trigger price (SL or PT level)
                    pnl = self._execute_exit(
                        position=position,
                        exit_price=exit_price,
                        exit_time=current_time,
                        exit_reason=exit_signal,
                    )
                    capital += pnl
                    result.trades.append(position)
                    position = None

            # Check for new entry signals if flat
            # CRITICAL: We check patterns based on completed bars up to i (inclusive),
            # then enter on OPEN of bar i+1 (next bar) to avoid look-ahead bias
            if position is None:
                signals = signal_generator.generate_signals(
                    symbol=pattern.metadata.get("symbol", ""),
                    df=current_data,
                    current_position="flat",
                )

                for signal in signals:
                    if signal.is_entry and signal.confidence >= self.config.patterns.min_confidence:
                        # Execute entry at OPEN of NEXT bar (i+1)
                        # Signal was detected based on completed bar i
                        # Need to wait for next iteration to get the actual entry
                        # Store signal for next bar
                        if i + 1 < len(data):
                            next_bar = data.iloc[i + 1]
                            next_time = data.index[i + 1]
                            entry_price = next_bar["open"]
                            position = self._execute_entry(
                                signal=signal,
                                entry_price=entry_price,
                                entry_time=next_time,
                                entry_bar_idx=i + 1,
                                capital=capital,
                            )
                            self._trade_count.append(1)  # Track trade count
                        break  # Only one position at a time

            # Update equity curve
            if position:
                # Mark to market using current bar's close
                current_close = current_bar["close"]
                unrealized_pnl = self._calculate_unrealized_pnl(position, current_close)
                equity_values.append(capital + unrealized_pnl)
            else:
                equity_values.append(capital)

        # Close any open position at end
        if position:
            final_price = data["close"].iloc[-1]
            pnl = self._execute_exit(
                position=position,
                exit_price=final_price,
                exit_time=data.index[-1],
                exit_reason="end_of_backtest",
            )
            capital += pnl
            result.trades.append(position)

        result.final_capital = capital
        result.equity_curve = np.array(equity_values)

        logger.info(f"=== BACKTEST END: {len(result.trades)} trades | Final P&L: ${self._cumulative_pnl:+.2f} ===")

        return result

    def _execute_entry(
        self,
        signal: Signal,
        entry_price: float,
        entry_time: Any,
        entry_bar_idx: int,
        capital: float,
    ) -> dict[str, Any]:
        """Execute an entry trade."""
        # Apply slippage
        if signal.signal_type == SignalType.LONG_ENTRY:
            adjusted_price = entry_price * (1 + self.slippage)
            direction = "long"
        else:
            adjusted_price = entry_price * (1 - self.slippage)
            direction = "short"

        # Adjust SL and TP based on the slippage-adjusted entry price
        # Maintain the same distances from the new entry price
        if signal.stop_loss is not None:
            sl_distance = abs(entry_price - signal.stop_loss)
            if direction == "long":
                adjusted_stop_loss = adjusted_price - sl_distance
            else:
                adjusted_stop_loss = adjusted_price + sl_distance
        else:
            adjusted_stop_loss = None

        if signal.take_profit is not None:
            tp_distance = abs(signal.take_profit - entry_price)
            if direction == "long":
                adjusted_take_profit = adjusted_price + tp_distance
            else:
                adjusted_take_profit = adjusted_price - tp_distance
        else:
            adjusted_take_profit = None

        # Position size: use full leveraged capital per trade
        # With $10,000 base and 50x leverage = $500,000 buying power
        size = int(self.effective_capital / entry_price)

        # Apply commission (fixed $1.10 per trade for IBKR)
        commission = self.commission_fixed

        # Log trade entry
        if adjusted_stop_loss and adjusted_take_profit:
            trade_num = len(getattr(self, '_trade_count', [])) + 1
            logger.info(f"[ENTRY #{trade_num}] ${adjusted_price:.2f} | SL=${adjusted_stop_loss:.2f} | TP=${adjusted_take_profit:.2f}")

        return {
            "id": str(uuid.uuid4()),
            "direction": direction,
            "entry_price": adjusted_price,
            "entry_time": entry_time,
            "entry_bar_idx": entry_bar_idx,
            "size": size,
            "stop_loss": adjusted_stop_loss,
            "take_profit": adjusted_take_profit,
            "commission_entry": commission,
            "pattern_id": signal.pattern_match.pattern_id if signal.pattern_match else None,
            "confidence": signal.confidence,
        }

    def _execute_exit(
        self,
        position: dict[str, Any],
        exit_price: float,
        exit_time: Any,
        exit_reason: str,
    ) -> float:
        """Execute an exit trade and return P&L."""
        direction = position["direction"]
        entry_price = position["entry_price"]
        size = position["size"]

        # Apply slippage
        if direction == "long":
            adjusted_exit = exit_price * (1 - self.slippage)
            pnl = (adjusted_exit - entry_price) * size
        else:
            adjusted_exit = exit_price * (1 + self.slippage)
            pnl = (entry_price - adjusted_exit) * size

        # Apply commission (fixed $1.10 per trade for IBKR)
        commission = self.commission_fixed
        pnl -= commission + position.get("commission_entry", 0)

        # Update cumulative P&L
        self._cumulative_pnl += pnl
        trade_num = len(self._trade_count)

        # Log trade exit
        logger.info(f"[CLOSE #{trade_num}] ${adjusted_exit:.2f} | {exit_reason} | P&L=${pnl:+.2f} | Total=${self._cumulative_pnl:+.2f}")

        # Update position
        position["exit_price"] = adjusted_exit
        position["exit_time"] = exit_time
        position["exit_reason"] = exit_reason
        position["pnl"] = pnl
        position["pnl_percent"] = pnl / (entry_price * size)
        position["commission_total"] = commission + position.get("commission_entry", 0)

        # Calculate duration
        if hasattr(position.get("entry_time"), "timestamp") and hasattr(exit_time, "timestamp"):
            duration = (exit_time - position["entry_time"]).total_seconds() / 60
            position["duration_minutes"] = duration

        return pnl

    def _check_exit(
        self,
        position: dict[str, Any],
        current_bar: pd.Series,
        current_bar_idx: int,
        pattern: PatternDefinition,
    ) -> tuple[Optional[str], float]:
        """
        Check if exit conditions are met using OHLC heuristic.

        OHLC heuristic for intrabar price path:
        - Bullish bar (close > open): Open → Low → High → Close
        - Bearish bar (close < open): Open → High → Low → Close

        Returns:
            Tuple of (exit_reason, exit_price) or (None, close_price)
        """
        direction = position["direction"]
        stop_loss = position.get("stop_loss")
        take_profit = position.get("take_profit")
        entry_bar_idx = position.get("entry_bar_idx", 0)

        bar_open = current_bar["open"]
        bar_high = current_bar["high"]
        bar_low = current_bar["low"]
        bar_close = current_bar["close"]

        # Determine if SL or PT was hit
        sl_hit = False
        pt_hit = False

        if direction == "long":
            if stop_loss and bar_low <= stop_loss:
                sl_hit = True
            if take_profit and bar_high >= take_profit:
                pt_hit = True
        else:  # short
            if stop_loss and bar_high >= stop_loss:
                sl_hit = True
            if take_profit and bar_low <= take_profit:
                pt_hit = True

        # If both hit on same bar, use OHLC heuristic to determine order
        if sl_hit and pt_hit:
            is_bullish = bar_close > bar_open

            if direction == "long":
                # Bullish bar: Low hit first → SL checked first
                # Bearish bar: High hit first → PT checked first
                if is_bullish:
                    # Price went to low first, so SL triggers
                    return "stop_loss", stop_loss
                else:
                    # Price went to high first, so PT triggers
                    return "take_profit", take_profit
            else:  # short
                # Bullish bar: Low hit first → PT checked first (for short)
                # Bearish bar: High hit first → SL checked first (for short)
                if is_bullish:
                    # Price went to low first, so PT triggers (short profits on down)
                    return "take_profit", take_profit
                else:
                    # Price went to high first, so SL triggers (short stops on up)
                    return "stop_loss", stop_loss

        # Only one hit (or neither)
        if sl_hit:
            return "stop_loss", stop_loss
        if pt_hit:
            return "take_profit", take_profit

        # Check time-based exit
        time_exit = pattern.exit.get("time_exit", {})
        if time_exit.get("enabled", False):
            max_bars = time_exit.get("bars", 60)
            if current_bar_idx - entry_bar_idx >= max_bars:
                return "time_exit", bar_close

        return None, bar_close

    def _calculate_unrealized_pnl(
        self,
        position: dict[str, Any],
        current_price: float,
    ) -> float:
        """Calculate unrealized P&L for open position."""
        direction = position["direction"]
        entry_price = position["entry_price"]
        size = position["size"]

        if direction == "long":
            return (current_price - entry_price) * size
        else:
            return (entry_price - current_price) * size

    def _create_empty_result(self, pattern: dict) -> BacktestResult:
        """Create an empty result for when there's no data."""
        return BacktestResult(
            pattern_id=pattern.get("id", ""),
            pattern_name=pattern.get("name", ""),
            start_date=datetime.now(),
            end_date=datetime.now(),
            initial_capital=self.initial_capital,
            final_capital=self.initial_capital,
            passed=False,
            failure_reasons=["No data available for backtest"],
        )

    def run_multiple(
        self,
        patterns: list[dict[str, Any]],
        data: pd.DataFrame,
    ) -> list[BacktestResult]:
        """Run backtests for multiple patterns."""
        results = []
        for pattern in patterns:
            try:
                result = self.run(pattern, data)
                results.append(result)
            except Exception as e:
                logger.error(f"Backtest failed for {pattern.get('name', 'unknown')}: {e}")

        return results
