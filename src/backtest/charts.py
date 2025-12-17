"""Backtest charting and visualization."""

from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from ..core.logger import get_logger

logger = get_logger(__name__)


class BacktestCharts:
    """Generate charts for backtest results showing entries and exits on price bars."""

    def __init__(self, output_dir: str = "output/charts"):
        """
        Initialize chart generator.

        Args:
            output_dir: Directory to save chart images
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Chart style settings
        plt.style.use("seaborn-v0_8-darkgrid")
        self.colors = {
            "price": "#2E86AB",
            "long_entry": "#28A745",
            "long_exit_win": "#28A745",
            "long_exit_loss": "#DC3545",
            "short_entry": "#DC3545",
            "short_exit_win": "#28A745",
            "short_exit_loss": "#DC3545",
            "stop_loss": "#FF6B6B",
            "take_profit": "#4ECDC4",
            "equity": "#6C5CE7",
        }

    def generate_trade_chart(
        self,
        data: pd.DataFrame,
        trades: list[dict[str, Any]],
        pattern_name: str,
        pattern_id: str,
        save: bool = True,
    ) -> Optional[str]:
        """
        Generate a chart showing price bars with entry/exit points.

        Args:
            data: OHLCV DataFrame with DatetimeIndex
            trades: List of trade dictionaries from backtest
            pattern_name: Name of the pattern for chart title
            pattern_id: Pattern ID for filename
            save: Whether to save the chart to disk

        Returns:
            Path to saved chart file, or None if not saved
        """
        if trades is None or len(trades) == 0:
            logger.warning("No trades to chart")
            return None

        # Create figure with subplots
        fig, axes = plt.subplots(
            2, 1,
            figsize=(16, 10),
            height_ratios=[3, 1],
            sharex=True,
            gridspec_kw={"hspace": 0.05}
        )

        ax_price = axes[0]
        ax_equity = axes[1]

        # Use all available data for the chart
        chart_data = data.copy()

        # Plot candlestick-style bars
        self._plot_price_bars(ax_price, chart_data)

        # Plot entry and exit markers
        self._plot_trade_markers(ax_price, chart_data, trades, data)

        # Plot equity curve on second axis
        self._plot_equity_curve(ax_equity, chart_data, trades, data)

        # Formatting
        ax_price.set_title(
            f"{pattern_name}\n{len(trades)} trades | {len(chart_data)} bars | "
            f"{chart_data.index[0].strftime('%Y-%m-%d')} to {chart_data.index[-1].strftime('%Y-%m-%d')}",
            fontsize=14,
            fontweight="bold"
        )
        ax_price.set_ylabel("Price ($)", fontsize=11)
        ax_price.legend(loc="upper left", fontsize=9)

        ax_equity.set_ylabel("Cumulative P&L ($)", fontsize=11)
        ax_equity.set_xlabel("Date", fontsize=11)
        ax_equity.axhline(y=0, color="gray", linestyle="--", alpha=0.5)

        # Format x-axis dates
        ax_equity.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d %H:%M"))
        ax_equity.xaxis.set_major_locator(mdates.AutoDateLocator())
        plt.setp(ax_equity.xaxis.get_majorticklabels(), rotation=45, ha="right")

        plt.tight_layout()

        # Save chart
        if save:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            # Use pattern name (sanitized) for filename instead of ID
            safe_name = "".join(c if c.isalnum() or c in "_-" else "_" for c in pattern_name)
            filename = f"{safe_name}_{timestamp}.png"
            filepath = self.output_dir / filename
            fig.savefig(filepath, dpi=150, bbox_inches="tight", facecolor="white")
            plt.close(fig)
            logger.info(f"Chart saved: {filepath}")
            return str(filepath)

        plt.show()
        plt.close(fig)
        return None

    def _plot_price_bars(self, ax: plt.Axes, data: pd.DataFrame) -> None:
        """Plot OHLC bars as true candlesticks with body and wicks."""
        from matplotlib.patches import Rectangle
        from matplotlib.collections import PatchCollection, LineCollection

        # Convert timestamps to matplotlib date numbers for plotting
        dates = mdates.date2num(data.index.to_pydatetime())

        # Calculate bar width based on data frequency
        if len(dates) > 1:
            avg_delta = (dates[-1] - dates[0]) / len(dates)
            body_width = avg_delta * 0.95  # Very thick bars (95% of available space)
        else:
            body_width = 0.0005  # Default for single bar

        # Prepare candlestick components
        up_bodies = []
        down_bodies = []
        up_wicks = []
        down_wicks = []

        for i, (idx, row) in enumerate(data.iterrows()):
            date = dates[i]
            o, h, l, c = row["open"], row["high"], row["low"], row["close"]

            # Wick (high-low line)
            wick = [(date, l), (date, h)]

            # Body rectangle
            body_bottom = min(o, c)
            body_height = abs(c - o)
            # Ensure minimum body height for doji candles
            if body_height < (h - l) * 0.01:
                body_height = (h - l) * 0.02
                body_bottom = (o + c) / 2 - body_height / 2

            body = Rectangle(
                (date - body_width / 2, body_bottom),
                body_width,
                body_height,
            )

            if c >= o:  # Bullish (up) candle
                up_bodies.append(body)
                up_wicks.append(wick)
            else:  # Bearish (down) candle
                down_bodies.append(body)
                down_wicks.append(wick)

        # Plot up candles (green/hollow or filled)
        if up_wicks:
            up_wick_collection = LineCollection(
                up_wicks, colors="#28A745", linewidths=3, zorder=1
            )
            ax.add_collection(up_wick_collection)

        if up_bodies:
            up_body_collection = PatchCollection(
                up_bodies, facecolors="#28A745", edgecolors="#1E7B34",
                linewidths=1.5, zorder=2
            )
            ax.add_collection(up_body_collection)

        # Plot down candles (red)
        if down_wicks:
            down_wick_collection = LineCollection(
                down_wicks, colors="#DC3545", linewidths=3, zorder=1
            )
            ax.add_collection(down_wick_collection)

        if down_bodies:
            down_body_collection = PatchCollection(
                down_bodies, facecolors="#DC3545", edgecolors="#A71D2A",
                linewidths=1.5, zorder=2
            )
            ax.add_collection(down_body_collection)

        # Set axis limits
        ax.set_xlim(dates[0] - body_width * 2, dates[-1] + body_width * 2)
        price_range = data["high"].max() - data["low"].min()
        ax.set_ylim(
            data["low"].min() - price_range * 0.05,
            data["high"].max() + price_range * 0.05
        )

    def _plot_trade_markers(
        self,
        ax: plt.Axes,
        chart_data: pd.DataFrame,
        trades: list[dict[str, Any]],
        full_data: pd.DataFrame,
    ) -> None:
        """Plot entry and exit markers on the price chart."""
        entry_plotted = {"long": False, "short": False}
        exit_plotted = {"win": False, "loss": False}

        for trade in trades:
            entry_time = trade.get("entry_time")
            exit_time = trade.get("exit_time")
            direction = trade.get("direction", "long")
            entry_price = trade.get("entry_price")
            exit_price = trade.get("exit_price")
            pnl = trade.get("pnl", 0)
            stop_loss = trade.get("stop_loss")
            take_profit = trade.get("take_profit")

            # Convert times to matplotlib date numbers
            entry_date = mdates.date2num(entry_time) if entry_time is not None else None
            exit_date = mdates.date2num(exit_time) if exit_time is not None else None

            # Check if entry is in chart range
            if entry_time is not None and entry_time in chart_data.index:
                # Entry marker
                if direction == "long":
                    marker = "^"
                    color = self.colors["long_entry"]
                    label = "Long Entry" if not entry_plotted["long"] else "_nolegend_"
                    entry_plotted["long"] = True
                else:
                    marker = "v"
                    color = self.colors["short_entry"]
                    label = "Short Entry" if not entry_plotted["short"] else "_nolegend_"
                    entry_plotted["short"] = True

                ax.scatter(
                    entry_date, entry_price,
                    marker=marker, s=150, color=color,
                    edgecolors="black", linewidths=1,
                    zorder=5, label=label
                )

                # Draw stop loss and take profit lines
                if stop_loss and exit_date:
                    ax.hlines(
                        y=stop_loss,
                        xmin=entry_date, xmax=exit_date,
                        colors=self.colors["stop_loss"],
                        linestyles="--", alpha=0.6, linewidth=1
                    )
                if take_profit and exit_date:
                    ax.hlines(
                        y=take_profit,
                        xmin=entry_date, xmax=exit_date,
                        colors=self.colors["take_profit"],
                        linestyles="--", alpha=0.6, linewidth=1
                    )

            # Check if exit is in chart range
            if exit_time is not None and exit_time in chart_data.index:
                # Exit marker
                is_win = pnl > 0
                if is_win:
                    marker = "o"
                    color = self.colors["long_exit_win"]
                    label = "Exit (Win)" if not exit_plotted["win"] else "_nolegend_"
                    exit_plotted["win"] = True
                else:
                    marker = "x"
                    color = self.colors["long_exit_loss"]
                    label = "Exit (Loss)" if not exit_plotted["loss"] else "_nolegend_"
                    exit_plotted["loss"] = True

                ax.scatter(
                    exit_date, exit_price,
                    marker=marker, s=150, color=color,
                    edgecolors="black" if is_win else None,
                    linewidths=2 if not is_win else 1,
                    zorder=5, label=label
                )

                # Draw trade connection line
                if entry_time is not None and entry_time in chart_data.index:
                    line_color = self.colors["long_exit_win"] if is_win else self.colors["long_exit_loss"]
                    ax.plot(
                        [entry_date, exit_date],
                        [entry_price, exit_price],
                        color=line_color, alpha=0.4, linestyle="-", linewidth=1.5
                    )

    def _plot_equity_curve(
        self,
        ax: plt.Axes,
        chart_data: pd.DataFrame,
        trades: list[dict[str, Any]],
        full_data: pd.DataFrame,
    ) -> None:
        """Plot cumulative P&L over the chart period."""
        # Build cumulative P&L series
        pnl_data = []
        cumulative_pnl = 0

        for trade in sorted(trades, key=lambda t: t.get("exit_time", t.get("entry_time"))):
            exit_time = trade.get("exit_time")
            pnl = trade.get("pnl", 0)

            if exit_time is not None and exit_time in chart_data.index:
                cumulative_pnl += pnl
                exit_date = mdates.date2num(exit_time)
                pnl_data.append({"time": exit_date, "pnl": cumulative_pnl})

        if not pnl_data:
            return

        times = [p["time"] for p in pnl_data]
        pnls = [p["pnl"] for p in pnl_data]

        # Fill forward to create step chart
        ax.fill_between(
            times, 0, pnls,
            step="post",
            alpha=0.3,
            color=self.colors["equity"]
        )
        ax.step(
            times, pnls,
            where="post",
            color=self.colors["equity"],
            linewidth=2,
            label=f"Cumulative P&L: ${cumulative_pnl:+,.2f}"
        )
        ax.legend(loc="upper left", fontsize=9)

    def generate_summary_chart(
        self,
        results: list[dict[str, Any]],
        save: bool = True,
    ) -> Optional[str]:
        """
        Generate a summary chart comparing multiple backtest results.

        Args:
            results: List of backtest result dictionaries
            save: Whether to save the chart

        Returns:
            Path to saved chart file, or None
        """
        if not results:
            return None

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # Extract metrics
        names = [r.get("pattern_name", "Unknown")[:20] for r in results]
        total_pnl = [r.get("metrics", {}).get("total_return", 0) * 100000 for r in results]
        win_rates = [r.get("metrics", {}).get("win_rate", 0) * 100 for r in results]
        sharpe_ratios = [r.get("metrics", {}).get("sharpe_ratio", 0) for r in results]
        trade_counts = [r.get("total_trades", 0) for r in results]

        colors = ["#28A745" if p >= 0 else "#DC3545" for p in total_pnl]

        # P&L bar chart
        axes[0, 0].barh(names, total_pnl, color=colors)
        axes[0, 0].set_xlabel("Total P&L ($)")
        axes[0, 0].set_title("Profit/Loss by Pattern")
        axes[0, 0].axvline(x=0, color="gray", linestyle="--", alpha=0.5)

        # Win rate bar chart
        axes[0, 1].barh(names, win_rates, color="#2E86AB")
        axes[0, 1].set_xlabel("Win Rate (%)")
        axes[0, 1].set_title("Win Rate by Pattern")
        axes[0, 1].axvline(x=50, color="gray", linestyle="--", alpha=0.5)

        # Sharpe ratio bar chart
        sharpe_colors = ["#28A745" if s >= 1 else "#FFC107" if s >= 0 else "#DC3545" for s in sharpe_ratios]
        axes[1, 0].barh(names, sharpe_ratios, color=sharpe_colors)
        axes[1, 0].set_xlabel("Sharpe Ratio")
        axes[1, 0].set_title("Sharpe Ratio by Pattern")
        axes[1, 0].axvline(x=1, color="gray", linestyle="--", alpha=0.5)

        # Trade count bar chart
        axes[1, 1].barh(names, trade_counts, color="#6C5CE7")
        axes[1, 1].set_xlabel("Number of Trades")
        axes[1, 1].set_title("Trade Count by Pattern")

        plt.tight_layout()

        if save:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"backtest_summary_{timestamp}.png"
            filepath = self.output_dir / filename
            fig.savefig(filepath, dpi=150, bbox_inches="tight", facecolor="white")
            plt.close(fig)
            logger.info(f"Summary chart saved: {filepath}")
            return str(filepath)

        plt.show()
        plt.close(fig)
        return None
