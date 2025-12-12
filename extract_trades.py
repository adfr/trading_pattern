import sqlite3
import json

conn = sqlite3.connect("data/trading.db")
cursor = conn.cursor()

# Get a recent backtest with trades
cursor.execute("""
    SELECT detailed_results 
    FROM backtest_results 
    WHERE total_trades > 0 
    ORDER BY created_at DESC 
    LIMIT 1
""")

result = cursor.fetchone()
if result:
    data = json.loads(result[0])
    trades = data.get('trades', [])
    
    if trades:
        print(f"Found {len(trades)} trades. First 3 trades:")
        for i, trade in enumerate(trades[:3]):
            print(f"\nTrade {i+1}:")
            print(f"  Entry: {trade['entry_price']:.4f}")
            print(f"  Stop Loss: {trade['stop_loss']:.4f}")
            print(f"  Take Profit: {trade['take_profit']:.4f}")
            
            sl_dist = abs(trade['entry_price'] - trade['stop_loss'])
            tp_dist = abs(trade['take_profit'] - trade['entry_price'])
            
            print(f"  SL Distance: {sl_dist:.4f}")
            print(f"  TP Distance: {tp_dist:.4f}")
            print(f"  TP/SL Ratio: {tp_dist/sl_dist:.2f}x (should be 1.5x)")
            print(f"  Exit Reason: {trade.get('exit_reason', 'unknown')}")
            print(f"  P&L: ${trade.get('pnl', 0):.2f}")

conn.close()
