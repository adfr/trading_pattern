"""Pattern matching and detection."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

from ..core.logger import get_logger

logger = get_logger(__name__)


@dataclass
class PatternDefinition:
    """Definition of a trading pattern."""
    id: str
    name: str
    pattern_type: str  # bullish, bearish, neutral
    conditions: list[dict[str, Any]]
    min_conditions_met: int
    entry: dict[str, Any]
    exit: dict[str, Any]
    filters: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PatternDefinition":
        """Create PatternDefinition from dictionary."""
        detection = data.get("detection", {})
        return cls(
            id=data.get("id", ""),
            name=data.get("name", ""),
            pattern_type=data.get("pattern_type", "neutral"),
            conditions=detection.get("conditions", []),
            min_conditions_met=detection.get("min_conditions_met", 1),
            entry=data.get("entry", {}),
            exit=data.get("exit", {}),
            filters=data.get("filters", {}),
            metadata={
                "description": data.get("description", ""),
                "rationale": data.get("rationale", ""),
                "symbol": data.get("symbol", ""),
                "timeframe": data.get("timeframe", ""),
                "created_at": data.get("created_at", ""),
            }
        )


@dataclass
class PatternMatch:
    """Result of pattern matching."""
    pattern_id: str
    pattern_name: str
    pattern_type: str
    timestamp: datetime
    confidence: float
    conditions_met: int
    total_conditions: int
    bar_index: int
    price: float
    indicators: dict[str, float] = field(default_factory=dict)


class PatternMatcher:
    """
    Matches patterns against market data.

    Evaluates pattern conditions and generates matches with confidence scores.
    """

    def __init__(self):
        """Initialize pattern matcher."""
        self._patterns: dict[str, PatternDefinition] = {}
        self._indicator_cache: dict[str, np.ndarray] = {}

        # Indicator calculators
        self._indicator_funcs: dict[str, Callable] = {
            "sma": self._calc_sma,
            "ema": self._calc_ema,
            "rsi": self._calc_rsi,
            "macd": self._calc_macd,
            "macd_signal": self._calc_macd_signal,
            "macd_hist": self._calc_macd_hist,
            "bbands_upper": self._calc_bbands_upper,
            "bbands_lower": self._calc_bbands_lower,
            "bbands_middle": self._calc_bbands_middle,
            "atr": self._calc_atr,
            "volume_sma": self._calc_volume_sma,
            "high": lambda df, p: df["high"].values,
            "low": lambda df, p: df["low"].values,
            "close": lambda df, p: df["close"].values,
            "open": lambda df, p: df["open"].values,
            "volume": lambda df, p: df["volume"].values,
            "price": lambda df, p: df["close"].values,  # Alias for close
            "current_price": lambda df, p: df["close"].values,  # Alias for close
            # Custom indicators
            "avg_volume": self._calc_volume_sma,  # Alias for volume_sma
            "volume_ratio": self._calc_volume_ratio,
            "bar_range_pct": self._calc_bar_range_pct,
            "price_position_in_range": self._calc_price_position_in_range,
            "atr_ratio": self._calc_atr_ratio,
            "period_low": self._calc_period_low,
            "period_high": self._calc_period_high,
            "inverted_fvg_present": self._calc_inverted_fvg_present,
            "fvg_inverted": self._calc_inverted_fvg_present,  # Alias
            "distance_from_period_mean": self._calc_distance_from_period_mean,
            "atr_normalized_range": self._calc_atr_normalized_range,
            "price_distance_from_range_midpoint": self._calc_price_distance_from_range_midpoint,
            # Advanced indicators for VWAP and ORB strategies
            "vwap": self._calc_vwap,
            "vwap_deviation": self._calc_vwap_deviation,
            "opening_range_high": self._calc_opening_range_high,
            "opening_range_low": self._calc_opening_range_low,
            "opening_range_mid": self._calc_opening_range_mid,
            "distance_from_vwap_pct": self._calc_distance_from_vwap_pct,
            # Regime indicators
            "adx": self._calc_adx,
            "plus_di": self._calc_plus_di,
            "minus_di": self._calc_minus_di,
            "trend_strength": self._calc_adx,  # Alias
        }

    def add_pattern(self, pattern: PatternDefinition) -> None:
        """Add a pattern to the matcher."""
        self._patterns[pattern.id] = pattern
        logger.info(f"Added pattern: {pattern.name} ({pattern.id})")

    def remove_pattern(self, pattern_id: str) -> None:
        """Remove a pattern from the matcher."""
        if pattern_id in self._patterns:
            del self._patterns[pattern_id]
            logger.info(f"Removed pattern: {pattern_id}")

    def load_pattern_from_dict(self, data: dict[str, Any]) -> PatternDefinition:
        """Load pattern from dictionary and add to matcher."""
        # Handle patterns from database where definition is nested
        if "definition" in data and isinstance(data["definition"], dict):
            # Merge definition into top level for from_dict
            pattern_data = {**data["definition"], **{k: v for k, v in data.items() if k != "definition"}}
        else:
            pattern_data = data

        pattern = PatternDefinition.from_dict(pattern_data)
        self.add_pattern(pattern)
        return pattern

    def find_matches(
        self,
        df: pd.DataFrame,
        pattern_ids: Optional[list[str]] = None,
        min_confidence: float = 0.5,
    ) -> list[PatternMatch]:
        """
        Find pattern matches in data.

        Args:
            df: DataFrame with OHLCV data
            pattern_ids: Specific patterns to check (None = all)
            min_confidence: Minimum confidence threshold

        Returns:
            List of pattern matches
        """
        if df.empty:
            return []

        matches = []
        patterns_to_check = pattern_ids or list(self._patterns.keys())

        # Clear indicator cache for new data
        self._indicator_cache.clear()

        for pattern_id in patterns_to_check:
            if pattern_id not in self._patterns:
                continue

            pattern = self._patterns[pattern_id]

            # Check each bar
            for i in range(max(50, len(df) // 10), len(df)):
                match = self._check_pattern_at_bar(df, pattern, i)
                if match and match.confidence >= min_confidence:
                    matches.append(match)

        # Sort by timestamp
        matches.sort(key=lambda m: m.timestamp)

        return matches

    def check_current(
        self,
        df: pd.DataFrame,
        pattern_ids: Optional[list[str]] = None,
        min_confidence: float = 0.5,
    ) -> list[PatternMatch]:
        """
        Check for pattern matches at the current bar only.

        Args:
            df: DataFrame with OHLCV data
            pattern_ids: Specific patterns to check (None = all)
            min_confidence: Minimum confidence threshold

        Returns:
            List of matches at current bar
        """
        if df.empty:
            return []

        matches = []
        patterns_to_check = pattern_ids or list(self._patterns.keys())

        # Clear cache
        self._indicator_cache.clear()

        # Check only the last bar
        bar_idx = len(df) - 1

        for pattern_id in patterns_to_check:
            if pattern_id not in self._patterns:
                continue

            pattern = self._patterns[pattern_id]
            match = self._check_pattern_at_bar(df, pattern, bar_idx)

            if match and match.confidence >= min_confidence:
                matches.append(match)

        return matches

    def _check_pattern_at_bar(
        self,
        df: pd.DataFrame,
        pattern: PatternDefinition,
        bar_idx: int,
    ) -> Optional[PatternMatch]:
        """Check if pattern matches at specific bar."""
        conditions_met = 0
        indicators_used = {}
        failed_conditions = []

        # Log sample check at bar 100 (disabled for clean logs)
        log_sample = False  # (bar_idx == 100 or bar_idx == 500 or bar_idx == 1000)

        logger.debug(f"Checking pattern '{pattern.name}' at bar {bar_idx}")

        for i, condition in enumerate(pattern.conditions):
            try:
                result = self._evaluate_condition(df, condition, bar_idx, log_sample=log_sample)
                if result:
                    conditions_met += 1
                    logger.debug(f"  ✓ Condition {i+1}/{len(pattern.conditions)} PASSED: {condition}")
                    if log_sample:
                        logger.info(f"  Sample: ✓ Condition {i+1} PASSED: {condition}")
                else:
                    failed_conditions.append((i+1, condition))
                    logger.debug(f"  ✗ Condition {i+1}/{len(pattern.conditions)} FAILED: {condition}")
                    if log_sample:
                        logger.info(f"  Sample: ✗ Condition {i+1} FAILED: {condition}")
            except Exception as e:
                logger.debug(f"  ✗ Condition {i+1}/{len(pattern.conditions)} ERROR: {e}")
                if log_sample:
                    logger.info(f"  Sample: ✗ Condition {i+1} ERROR: {e}")
                failed_conditions.append((i+1, condition))
                continue

        if log_sample:
            logger.info(f"Sample: Pattern '{pattern.name}': {conditions_met}/{len(pattern.conditions)} conditions met (need {pattern.min_conditions_met})")

        logger.debug(f"Pattern '{pattern.name}': {conditions_met}/{len(pattern.conditions)} conditions met (need {pattern.min_conditions_met})")

        # Check if enough conditions are met
        if conditions_met < pattern.min_conditions_met:
            if failed_conditions:
                logger.debug(f"Pattern '{pattern.name}' REJECTED: Not enough conditions met")
            return None

        # Apply filters
        if not self._check_filters(df, pattern.filters, bar_idx):
            return None

        # Calculate confidence
        total_conditions = len(pattern.conditions)
        confidence = conditions_met / total_conditions if total_conditions > 0 else 0

        return PatternMatch(
            pattern_id=pattern.id,
            pattern_name=pattern.name,
            pattern_type=pattern.pattern_type,
            timestamp=df.index[bar_idx] if isinstance(df.index[bar_idx], datetime) else datetime.now(),
            confidence=confidence,
            conditions_met=conditions_met,
            total_conditions=total_conditions,
            bar_index=bar_idx,
            price=df["close"].iloc[bar_idx],
            indicators=indicators_used,
        )

    def _evaluate_condition(
        self,
        df: pd.DataFrame,
        condition: dict[str, Any],
        bar_idx: int,
        log_sample: bool = False,
    ) -> bool:
        """Evaluate a single condition."""
        indicator = condition.get("indicator", "")
        operator = condition.get("operator", "")
        value = condition.get("value")
        lookback = condition.get("lookback", 0)

        # For non-crossover operators, check the current completed bar
        # bar_idx is the current bar that has just completed
        # Entry will be at NEXT bar's open, so this is not look-ahead bias
        # For crossovers, this is handled separately below
        evaluation_bar = bar_idx - lookback

        # Get indicator value from the evaluation bar
        left_value = self._get_indicator_value(df, indicator, evaluation_bar)

        if left_value is None or np.isnan(left_value):
            msg = f"    Indicator '{indicator}' returned None/NaN at bar {bar_idx - lookback}"
            logger.debug(msg)
            if log_sample:
                logger.info(f"  Sample: {msg}")
            return False

        # Get comparison value from the same evaluation bar
        if isinstance(value, str):
            # Handle special string values
            if value.lower() in ["true", "yes", "1"]:
                right_value = 1.0
            elif value.lower() in ["false", "no", "0"]:
                right_value = 0.0
            else:
                # Try to parse computed expressions
                right_value = self._parse_computed_value(df, value, evaluation_bar)
                if right_value is None:
                    # Fall back to treating it as an indicator
                    right_value = self._get_indicator_value(df, value, evaluation_bar)
                    if right_value is None or np.isnan(right_value):
                        logger.debug(f"    Comparison indicator '{value}' returned None/NaN at bar {evaluation_bar}")
                        return False
        else:
            right_value = float(value)

        # Evaluate operator
        result = False
        value_str = f"{value}" if not isinstance(value, str) else f"{value}={right_value:.4f}"

        if operator == ">":
            result = left_value > right_value
        elif operator == "<":
            result = left_value < right_value
        elif operator == ">=":
            result = left_value >= right_value
        elif operator == "<=":
            result = left_value <= right_value
        elif operator == "==":
            result = abs(left_value - right_value) < 0.0001
        elif operator == "crosses_above":
            # For crossover detection, check if cross happened AT the current bar
            # We check if crossover occurred from bar_idx-1 (previous) to bar_idx (current)
            # Entry will be at NEXT bar's open, so no look-ahead bias
            curr_left = self._get_indicator_value(df, indicator, bar_idx)
            curr_right = self._get_indicator_value(df, value, bar_idx) if isinstance(value, str) else right_value
            # Get previous bar values
            prev_left = self._get_indicator_value(df, indicator, bar_idx - 1)
            prev_right = self._get_indicator_value(df, value, bar_idx - 1) if isinstance(value, str) else right_value

            if curr_left is None or curr_right is None or prev_left is None or prev_right is None:
                logger.debug(f"    Cannot check crosses_above: values unavailable at bars {bar_idx-1} or {bar_idx}")
                return False

            result = prev_left <= prev_right and curr_left > curr_right
            logger.debug(f"    {indicator}[{bar_idx-1}]={prev_left:.4f} -> [{bar_idx}]={curr_left:.4f} crosses_above {value}[{bar_idx-1}]={prev_right:.4f} -> [{bar_idx}]={curr_right:.4f}? {result}")
            return result
        elif operator == "crosses_below":
            # For crossover detection, check if cross happened AT the current bar
            # We check if crossover occurred from bar_idx-1 (previous) to bar_idx (current)
            # Entry will be at NEXT bar's open, so no look-ahead bias
            curr_left = self._get_indicator_value(df, indicator, bar_idx)
            curr_right = self._get_indicator_value(df, value, bar_idx) if isinstance(value, str) else right_value
            # Get previous bar values
            prev_left = self._get_indicator_value(df, indicator, bar_idx - 1)
            prev_right = self._get_indicator_value(df, value, bar_idx - 1) if isinstance(value, str) else right_value

            if curr_left is None or curr_right is None or prev_left is None or prev_right is None:
                logger.debug(f"    Cannot check crosses_below: values unavailable at bars {bar_idx-1} or {bar_idx}")
                return False

            result = prev_left >= prev_right and curr_left < curr_right
            logger.debug(f"    {indicator}[{bar_idx-1}]={prev_left:.4f} -> [{bar_idx}]={curr_left:.4f} crosses_below {value}[{bar_idx-1}]={prev_right:.4f} -> [{bar_idx}]={curr_right:.4f}? {result}")
            return result

        msg = f"    {indicator}={left_value:.4f} {operator} {value_str}? {result}"
        logger.debug(msg)
        if log_sample:
            logger.info(f"  Sample: {msg}")
        return result

    def _parse_computed_value(
        self,
        df: pd.DataFrame,
        expression: str,
        bar_idx: int,
    ) -> Optional[float]:
        """
        Parse and evaluate computed value expressions.

        Handles patterns like:
        - 'period_high_minus_0.5_percent' -> period_high * 0.995
        - 'avg_volume_times_2.0' -> avg_volume * 2.0
        - 'period_low + (0.15 * atr)' -> direct evaluation
        """
        import re

        # Pattern: indicator_times_N.N or indicator_times_N
        match = re.match(r'^(.+)_times_(\d+\.?\d*)$', expression)
        if match:
            indicator_name = match.group(1)
            multiplier = float(match.group(2))
            base_value = self._get_indicator_value(df, indicator_name, bar_idx)
            if base_value is not None and not np.isnan(base_value):
                return base_value * multiplier

        # Pattern: indicator_minus_N.N_percent or indicator_plus_N.N_percent
        match = re.match(r'^(.+)_(minus|plus)_(\d+\.?\d*)_percent$', expression)
        if match:
            indicator_name = match.group(1)
            operation = match.group(2)
            percent = float(match.group(3))
            base_value = self._get_indicator_value(df, indicator_name, bar_idx)
            if base_value is not None and not np.isnan(base_value):
                if operation == "minus":
                    return base_value * (1 - percent / 100)
                else:  # plus
                    return base_value * (1 + percent / 100)

        # Try to evaluate simple mathematical expressions using safe eval
        # Only allow basic operations with known indicators
        try:
            # Replace indicator names with their values
            expr_copy = expression
            # Find all potential indicator names (alphanumeric + underscores)
            indicators_in_expr = re.findall(r'[a-zA-Z_][a-zA-Z0-9_]*(?:_\d+)?', expression)

            replacements = {}
            for indicator in indicators_in_expr:
                value = self._get_indicator_value(df, indicator, bar_idx)
                if value is not None and not np.isnan(value):
                    replacements[indicator] = value
                else:
                    # If any indicator is None/NaN, can't evaluate
                    return None

            # Replace indicators with their values in the expression
            for indicator, value in replacements.items():
                expr_copy = expr_copy.replace(indicator, str(value))

            # Safely evaluate the expression (only allows basic math)
            # Use a restricted namespace for safety
            safe_dict = {"__builtins__": {}}
            result = eval(expr_copy, safe_dict)
            return float(result)
        except Exception:
            # If parsing fails, return None
            return None

    def _get_indicator_value(
        self,
        df: pd.DataFrame,
        indicator: str,
        bar_idx: int,
    ) -> Optional[float]:
        """Get indicator value at bar index."""
        if bar_idx < 0 or bar_idx >= len(df):
            return None

        # Check cache first
        cache_key = f"{indicator}_{len(df)}"
        if cache_key in self._indicator_cache:
            values = self._indicator_cache[cache_key]
            if bar_idx < len(values):
                return values[bar_idx]

        # Check if full indicator name exists (handles multi-word indicators)
        if indicator in self._indicator_funcs:
            # Extract period from condition lookback if needed, default to 14
            period = 14
            parts = indicator.split("_")
            if len(parts) > 1 and parts[-1].isdigit():
                period = int(parts[-1])

            values = self._indicator_funcs[indicator](df, period)
            self._indicator_cache[cache_key] = values
            if bar_idx < len(values):
                return values[bar_idx]

        # Parse indicator name and period for parameterized indicators (e.g., sma_20, rsi_14)
        parts = indicator.split("_")
        if len(parts) >= 2:
            # Try to extract period from end
            period = 14
            base_name = parts[0].lower()

            if parts[-1].isdigit():
                period = int(parts[-1])
                # For multi-part base names (e.g., volume_ratio_20 -> volume_ratio)
                if len(parts) > 2:
                    base_name = "_".join(parts[:-1])
            else:
                # No period specified, use full name
                base_name = indicator

            if base_name in self._indicator_funcs:
                values = self._indicator_funcs[base_name](df, period)
                self._indicator_cache[cache_key] = values
                if bar_idx < len(values):
                    return values[bar_idx]

        # Try direct column access
        if indicator in df.columns:
            return df[indicator].iloc[bar_idx]

        return None

    def _check_filters(
        self,
        df: pd.DataFrame,
        filters: dict[str, Any],
        bar_idx: int,
    ) -> bool:
        """Check if filters pass."""
        if not filters:
            return True

        # Volume filter
        if "volume_min" in filters:
            vol = df["volume"].iloc[bar_idx]
            vol_min_value = filters["volume_min"]

            # Handle computed expressions (e.g., "1.3 * avg_volume")
            if isinstance(vol_min_value, str):
                # Try to parse as computed expression
                parsed_value = self._parse_computed_value(df, vol_min_value, bar_idx)
                if parsed_value is not None:
                    vol_min = parsed_value
                else:
                    # Try simple float conversion
                    try:
                        vol_min = float(vol_min_value)
                    except ValueError:
                        logger.debug(f"Could not parse volume_min filter: {vol_min_value}")
                        return True  # Don't fail filter if can't parse
            else:
                vol_min = vol_min_value

            if vol < vol_min:
                return False

        # Volatility filter
        if "volatility_range" in filters:
            atr = self._calc_atr(df, 14)
            if bar_idx < len(atr):
                current_atr = atr[bar_idx]
                vol_range = filters["volatility_range"]
                # Convert string values to float
                vol_min = float(vol_range.get("min", 0)) if isinstance(vol_range.get("min"), str) else vol_range.get("min", 0)
                vol_max = float(vol_range.get("max", float("inf"))) if isinstance(vol_range.get("max"), str) else vol_range.get("max", float("inf"))
                if current_atr < vol_min:
                    return False
                if current_atr > vol_max:
                    return False

        # Time filter
        if "time_of_day" in filters:
            time_filter = filters["time_of_day"]
            if hasattr(df.index[bar_idx], "time"):
                bar_time = df.index[bar_idx].time()
                start_time = datetime.strptime(time_filter.get("start", "00:00"), "%H:%M").time()
                end_time = datetime.strptime(time_filter.get("end", "23:59"), "%H:%M").time()
                if not (start_time <= bar_time <= end_time):
                    return False

        return True

    # Indicator calculations
    def _calc_sma(self, df: pd.DataFrame, period: int) -> np.ndarray:
        """Calculate Simple Moving Average."""
        return df["close"].rolling(period).mean().values

    def _calc_ema(self, df: pd.DataFrame, period: int) -> np.ndarray:
        """Calculate Exponential Moving Average."""
        return df["close"].ewm(span=period, adjust=False).mean().values

    def _calc_rsi(self, df: pd.DataFrame, period: int = 14) -> np.ndarray:
        """Calculate Relative Strength Index."""
        delta = df["close"].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        return (100 - (100 / (1 + rs))).values

    def _calc_macd(self, df: pd.DataFrame, period: int = 12) -> np.ndarray:
        """Calculate MACD line."""
        ema12 = df["close"].ewm(span=12, adjust=False).mean()
        ema26 = df["close"].ewm(span=26, adjust=False).mean()
        return (ema12 - ema26).values

    def _calc_macd_signal(self, df: pd.DataFrame, period: int = 9) -> np.ndarray:
        """Calculate MACD signal line."""
        macd = self._calc_macd(df, 12)
        return pd.Series(macd).ewm(span=9, adjust=False).mean().values

    def _calc_macd_hist(self, df: pd.DataFrame, period: int = 9) -> np.ndarray:
        """Calculate MACD histogram."""
        macd = self._calc_macd(df, 12)
        signal = self._calc_macd_signal(df, 9)
        return macd - signal

    def _calc_bbands_upper(self, df: pd.DataFrame, period: int = 20) -> np.ndarray:
        """Calculate Bollinger Bands upper."""
        sma = df["close"].rolling(period).mean()
        std = df["close"].rolling(period).std()
        return (sma + 2 * std).values

    def _calc_bbands_lower(self, df: pd.DataFrame, period: int = 20) -> np.ndarray:
        """Calculate Bollinger Bands lower."""
        sma = df["close"].rolling(period).mean()
        std = df["close"].rolling(period).std()
        return (sma - 2 * std).values

    def _calc_bbands_middle(self, df: pd.DataFrame, period: int = 20) -> np.ndarray:
        """Calculate Bollinger Bands middle."""
        return df["close"].rolling(period).mean().values

    def _calc_atr(self, df: pd.DataFrame, period: int = 14) -> np.ndarray:
        """Calculate Average True Range."""
        high_low = df["high"] - df["low"]
        high_close = abs(df["high"] - df["close"].shift(1))
        low_close = abs(df["low"] - df["close"].shift(1))
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        return tr.rolling(period).mean().values

    def _calc_volume_sma(self, df: pd.DataFrame, period: int = 20) -> np.ndarray:
        """Calculate Volume SMA."""
        return df["volume"].rolling(period).mean().values

    def _calc_volume_ratio(self, df: pd.DataFrame, period: int = 20) -> np.ndarray:
        """Calculate volume ratio: current volume / average volume."""
        avg_volume = df["volume"].rolling(period).mean()
        ratio = df["volume"] / avg_volume
        return ratio.values

    def _calc_bar_range_pct(self, df: pd.DataFrame, period: int = 1) -> np.ndarray:
        """Calculate bar range as percentage of close price."""
        bar_range = df["high"] - df["low"]
        range_pct = (bar_range / df["close"]) * 100
        return range_pct.values

    def _calc_price_position_in_range(self, df: pd.DataFrame, period: int = 20) -> np.ndarray:
        """Calculate where price is positioned in the period range (0-1)."""
        period_high = df["high"].rolling(period).max()
        period_low = df["low"].rolling(period).min()
        price_range = period_high - period_low

        # Avoid division by zero
        position = np.where(
            price_range > 0,
            (df["close"] - period_low) / price_range,
            0.5
        )
        return position

    def _calc_atr_ratio(self, df: pd.DataFrame, period: int = 14) -> np.ndarray:
        """Calculate ATR ratio: current ATR / average ATR."""
        atr = self._calc_atr(df, period)
        avg_atr = pd.Series(atr).rolling(period).mean()
        ratio = atr / avg_atr
        return ratio.values

    def _calc_period_low(self, df: pd.DataFrame, period: int = 20) -> np.ndarray:
        """Calculate period low."""
        return df["low"].rolling(period).min().values

    def _calc_period_high(self, df: pd.DataFrame, period: int = 20) -> np.ndarray:
        """Calculate period high."""
        return df["high"].rolling(period).max().values

    def _calc_inverted_fvg_present(self, df: pd.DataFrame, lookback: int = 5) -> np.ndarray:
        """
        Detect inverted Fair Value Gaps (bullish FVG).

        An inverted/bullish FVG occurs when:
        - bar[i-2].low > bar[i].high
        This creates a gap where bar[i-1] didn't fill the space.

        Returns 1.0 if FVG present in lookback period, 0.0 otherwise.
        """
        result = np.zeros(len(df))

        for i in range(2, len(df)):
            # Check if there's a bullish FVG at this bar
            if i >= 2:
                # Bullish FVG: previous low is above current high (gap up)
                if df["low"].iloc[i-2] > df["high"].iloc[i]:
                    # Mark this bar and next 'lookback' bars as having FVG
                    end_idx = min(i + lookback, len(df))
                    result[i:end_idx] = 1.0

        return result

    def _calc_distance_from_period_mean(self, df: pd.DataFrame, period: int = 20) -> np.ndarray:
        """
        Calculate distance from period mean as percentage.

        Returns: (current_price - period_mean) / period_mean
        Negative values mean price is below mean.
        """
        period_mean = df["close"].rolling(period).mean()
        distance = (df["close"] - period_mean) / period_mean
        return distance.values

    def _calc_atr_normalized_range(self, df: pd.DataFrame, atr_period: int = 14) -> np.ndarray:
        """
        Calculate current bar range normalized by ATR.

        Returns: (high - low) / ATR
        Shows if current bar range is larger/smaller than typical volatility.
        """
        bar_range = df["high"] - df["low"]
        atr = self._calc_atr(df, atr_period)

        # Avoid division by zero
        normalized = np.where(
            atr > 0,
            bar_range / atr,
            0
        )
        return normalized

    def _calc_price_distance_from_range_midpoint(self, df: pd.DataFrame, period: int = 20) -> np.ndarray:
        """
        Calculate price distance from range midpoint as percentage.

        Returns: (price - midpoint) / range_size
        - Positive: price above midpoint
        - Negative: price below midpoint
        - Range: approximately -0.5 to +0.5
        """
        period_high = df["high"].rolling(period).max()
        period_low = df["low"].rolling(period).min()
        midpoint = (period_high + period_low) / 2
        range_size = period_high - period_low

        # Avoid division by zero
        distance = np.where(
            range_size > 0,
            (df["close"] - midpoint) / range_size,
            0
        )
        return distance

    def _calc_vwap(self, df: pd.DataFrame, period: int = 1) -> np.ndarray:
        """
        Calculate VWAP (Volume Weighted Average Price).

        Resets daily for intraday trading.
        """
        # Calculate typical price
        typical_price = (df["high"] + df["low"] + df["close"]) / 3

        # Check if we have a DatetimeIndex with dates
        if hasattr(df.index, 'date'):
            # Group by date for daily reset
            result = np.zeros(len(df))
            dates = df.index.date
            unique_dates = np.unique(dates)

            for date in unique_dates:
                mask = dates == date
                indices = np.where(mask)[0]

                tp = typical_price.iloc[indices].values
                vol = df["volume"].iloc[indices].values

                # Cumulative VWAP for the day
                cum_tp_vol = np.cumsum(tp * vol)
                cum_vol = np.cumsum(vol)

                # Avoid division by zero
                daily_vwap = np.where(cum_vol > 0, cum_tp_vol / cum_vol, tp)
                result[indices] = daily_vwap

            return result
        else:
            # No date info, calculate rolling VWAP
            cum_tp_vol = (typical_price * df["volume"]).cumsum()
            cum_vol = df["volume"].cumsum()
            return (cum_tp_vol / cum_vol).values

    def _calc_vwap_deviation(self, df: pd.DataFrame, period: int = 1) -> np.ndarray:
        """
        Calculate standard deviation bands around VWAP.

        Returns the standard deviation of price from VWAP.
        """
        vwap = self._calc_vwap(df, period)
        typical_price = (df["high"] + df["low"] + df["close"]) / 3

        # Calculate deviation from VWAP
        deviation = typical_price - vwap

        # Rolling std of deviations (20 periods)
        std = pd.Series(deviation).rolling(20).std().values
        return std

    def _calc_distance_from_vwap_pct(self, df: pd.DataFrame, period: int = 1) -> np.ndarray:
        """
        Calculate percentage distance of close from VWAP.

        Returns: (close - vwap) / vwap * 100
        Positive = above VWAP, Negative = below VWAP
        """
        vwap = self._calc_vwap(df, period)
        distance_pct = np.where(
            vwap > 0,
            (df["close"].values - vwap) / vwap * 100,
            0
        )
        return distance_pct

    def _calc_opening_range_high(self, df: pd.DataFrame, period: int = 2) -> np.ndarray:
        """
        Calculate Opening Range High.

        period: number of bars to use for opening range (default 2 = first 30 min on 15-min bars)
        """
        result = np.full(len(df), np.nan)

        if not hasattr(df.index, 'date'):
            return result

        dates = df.index.date
        unique_dates = np.unique(dates)

        for date in unique_dates:
            mask = dates == date
            indices = np.where(mask)[0]

            if len(indices) >= period:
                # Opening range high is the high of the first 'period' bars
                or_high = df["high"].iloc[indices[:period]].max()
                # Apply to all bars after the opening range
                result[indices[period:]] = or_high

        return result

    def _calc_opening_range_low(self, df: pd.DataFrame, period: int = 2) -> np.ndarray:
        """
        Calculate Opening Range Low.

        period: number of bars to use for opening range (default 2 = first 30 min on 15-min bars)
        """
        result = np.full(len(df), np.nan)

        if not hasattr(df.index, 'date'):
            return result

        dates = df.index.date
        unique_dates = np.unique(dates)

        for date in unique_dates:
            mask = dates == date
            indices = np.where(mask)[0]

            if len(indices) >= period:
                # Opening range low is the low of the first 'period' bars
                or_low = df["low"].iloc[indices[:period]].min()
                # Apply to all bars after the opening range
                result[indices[period:]] = or_low

        return result

    def _calc_opening_range_mid(self, df: pd.DataFrame, period: int = 2) -> np.ndarray:
        """
        Calculate Opening Range Midpoint.
        """
        or_high = self._calc_opening_range_high(df, period)
        or_low = self._calc_opening_range_low(df, period)
        return (or_high + or_low) / 2

    def _calc_adx(self, df: pd.DataFrame, period: int = 14) -> np.ndarray:
        """
        Calculate Average Directional Index (ADX).

        ADX measures trend strength regardless of direction:
        - ADX < 20: Weak/no trend (ranging market) - favor mean reversion
        - ADX 20-25: Trend emerging
        - ADX 25-50: Strong trend - favor breakout/momentum
        - ADX > 50: Very strong trend (rare, possible exhaustion)
        """
        high = df["high"]
        low = df["low"]
        close = df["close"]

        # Calculate +DM and -DM
        plus_dm = high.diff()
        minus_dm = -low.diff()

        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)

        # Calculate True Range
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        # Smooth with Wilder's method (EMA with alpha = 1/period)
        atr = tr.ewm(alpha=1/period, adjust=False).mean()
        plus_di = 100 * (plus_dm.ewm(alpha=1/period, adjust=False).mean() / atr)
        minus_di = 100 * (minus_dm.ewm(alpha=1/period, adjust=False).mean() / atr)

        # Calculate DX
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
        dx = dx.fillna(0)

        # Calculate ADX (smoothed DX)
        adx = dx.ewm(alpha=1/period, adjust=False).mean()

        return adx.values

    def _calc_plus_di(self, df: pd.DataFrame, period: int = 14) -> np.ndarray:
        """
        Calculate +DI (Plus Directional Indicator).

        +DI measures upward trend strength.
        +DI > -DI suggests uptrend.
        """
        high = df["high"]
        low = df["low"]
        close = df["close"]

        plus_dm = high.diff()
        minus_dm = -low.diff()

        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)

        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        atr = tr.ewm(alpha=1/period, adjust=False).mean()
        plus_di = 100 * (plus_dm.ewm(alpha=1/period, adjust=False).mean() / atr)

        return plus_di.values

    def _calc_minus_di(self, df: pd.DataFrame, period: int = 14) -> np.ndarray:
        """
        Calculate -DI (Minus Directional Indicator).

        -DI measures downward trend strength.
        -DI > +DI suggests downtrend.
        """
        high = df["high"]
        low = df["low"]
        close = df["close"]

        plus_dm = high.diff()
        minus_dm = -low.diff()

        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)

        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        atr = tr.ewm(alpha=1/period, adjust=False).mean()
        minus_di = 100 * (minus_dm.ewm(alpha=1/period, adjust=False).mean() / atr)

        return minus_di.values
