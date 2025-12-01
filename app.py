import streamlit as st
import yfinance as yf
import pandas as pd
import pandas_ta as ta
import numpy as np

# --- PAGE CONFIG ---
st.set_page_config(page_title="9/15 EMA Algo Dashboard", layout="wide")
st.title("9/15 EMA Strategy Backtester")
st.markdown("Strategy: **9/15 Cross + 30° Angle + Strict Candle Patterns**")

# --- SIDEBAR INPUTS ---
st.sidebar.header("Strategy Settings")
TICKER = st.sidebar.text_input("Ticker Symbol", value="BTC-USD")
TIMEFRAME = st.sidebar.selectbox("Timeframe", ["15m", "5m", "1h", "1d"], index=0)
PERIOD = st.sidebar.text_input("Data Period", value="59d", help="Max 59d for 15m interval")
INITIAL_CAPITAL = st.sidebar.number_input("Initial Capital ($)", value=100000)

# The "Angle" Sensitivity
SLOPE_THRESHOLD = st.sidebar.number_input(
    "Slope Threshold", 
    value=0.00025, 
    step=0.00005, 
    format="%.5f",
    help="Higher = Stricter Angle. Lower = More Trades."
)

EMA_FAST = 9
EMA_SLOW = 15

# --- FUNCTION: FETCH & CLEAN DATA ---
@st.cache_data(ttl=60) 
def get_data(ticker, period, interval):
    try:
        # Added auto_adjust=False to fix the FutureWarning and ensure data consistency
        df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=False)
        
        # FIX: Remove unfinished live candle
        if not df.empty:
            df = df.iloc[:-1]
            
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel(1)
        return df
    except Exception as e:
        st.error(f"Error fetching data: {e}")
        return pd.DataFrame()

# --- MAIN APP LOGIC ---
if st.sidebar.button("Run Backtest"):
    with st.spinner(f"Downloading {TICKER} data..."):
        df = get_data(TICKER, PERIOD, TIMEFRAME)
    
    if df.empty:
        st.warning("No data found. Please check the Ticker symbol.")
    else:
        # --- 1. INDICATORS ---
        df['EMA_9'] = ta.ema(df['Close'], length=EMA_FAST)
        df['EMA_15'] = ta.ema(df['Close'], length=EMA_SLOW)
        df['Slope'] = (df['EMA_9'] - df['EMA_9'].shift(1)) / df['EMA_9'].shift(1)

        # --- 2. CANDLE PATTERNS ---
        df['Body'] = abs(df['Close'] - df['Open'])
        df['Range'] = df['High'] - df['Low']
        df['Upper_Wick'] = df['High'] - df[['Open', 'Close']].max(axis=1)
        df['Lower_Wick'] = df[['Open', 'Close']].min(axis=1) - df['Low']
        df['Green'] = df['Close'] > df['Open']
        df['Red'] = df['Close'] < df['Open']

        # BULLISH
        pat_bull_1 = (df['Body'] > 0.75 * df['Range']) & df['Green'] # Marubozu
        pat_bull_2 = (df['Lower_Wick'] > 2 * df['Body']) & (df['Upper_Wick'] < df['Body']) & df['Green'] # Hammer
        pat_bull_3 = (df['Body'] > 0.5 * df['Range']) & df['Green'] # Strong
        df['Valid_Buy_Candle'] = pat_bull_1 | pat_bull_2 | pat_bull_3

        # BEARISH
        pat_bear_1 = (df['Body'] > 0.75 * df['Range']) & df['Red'] # Marubozu
        pat_bear_2 = (df['Upper_Wick'] > 2 * df['Body']) & (df['Lower_Wick'] < df['Body']) & df['Red'] # Shooting Star
        pat_bear_3 = (df['Body'] > 0.5 * df['Range']) & df['Red'] # Strong
        df['Valid_Sell_Candle'] = pat_bear_1 | pat_bear_2 | pat_bear_3

        # --- 3. BACKTEST SIMULATION ---
        trades = []
        equity_curve = [INITIAL_CAPITAL]
        position = 0          
        entry_price = 0.0
        entry_time = None

        dates = df.index
        closes = df['Close'].values
        ema9 = df['EMA_9'].values
        ema15 = df['EMA_15'].values
        slopes = df['Slope'].values
        valid_buy = df['Valid_Buy_Candle'].values
        valid_sell = df['Valid_Sell_Candle'].values

        for i in range(20, len(df)):
            current_price = closes[i]
            current_time = dates[i]
            
            # Signals
            cross_up = (ema9[i-1] <= ema15[i-1]) and (ema9[i] > ema15[i])
            cross_down = (ema9[i-1] >= ema15[i-1]) and (ema9[i] < ema15[i])
            angle_up = slopes[i] > SLOPE_THRESHOLD 
            angle_down = slopes[i] < -SLOPE_THRESHOLD
            close_above = current_price > max(ema9[i], ema15[i])
            close_below = current_price < min(ema9[i], ema15[i])

            buy_signal = cross_up and angle_up and valid_buy[i] and close_above
            sell_signal = cross_down and angle_down and valid_sell[i] and close_below

            # Logic
            if position == 1 and sell_signal:
                pnl = (current_price - entry_price) / entry_price * equity_curve[-1]
                equity_curve.append(equity_curve[-1] + pnl)
                trades.append({'Type': 'Long', 'Entry': entry_price, 'Exit': current_price, 'PnL': pnl, 'Date': current_time})
                position = 0 
            elif position == -1 and buy_signal:
                pnl = (entry_price - current_price) / entry_price * equity_curve[-1]
                equity_curve.append(equity_curve[-1] + pnl)
                trades.append({'Type': 'Short', 'Entry': entry_price, 'Exit': current_price, 'PnL': pnl, 'Date': current_time})
                position = 0 
            elif position == 0 and buy_signal:
                position = 1
                entry_price = current_price
                entry_time = current_time
            elif position == 0 and sell_signal:
                position = -1
                entry_price = current_price
                entry_time = current_time

        # Close final
        if position != 0:
            pnl = (closes[-1] - entry_price) / entry_price * equity_curve[-1] if position == 1 else (entry_price - closes[-1]) / entry_price * equity_curve[-1]
            equity_curve.append(equity_curve[-1] + pnl)
            trades.append({'Type': 'Open', 'Entry': entry_price, 'Exit': closes[-1], 'PnL': pnl, 'Date': dates[-1]})

        # --- 4. REPORT GENERATION ---
        if not trades:
            st.warning("No trades generated with these settings. Try lowering the Slope Threshold.")
        else:
            trades_df = pd.DataFrame(trades)
            trades_df['Date'] = pd.to_datetime(trades_df['Date'])
            daily_pnl = trades_df.set_index('Date')['PnL'].resample('D').sum().fillna(0)
            
            # Metrics
            total_trades = len(trades_df)
            total_profit = trades_df['PnL'].sum()
            total_days = (dates[-1] - dates[0]).days
            trading_days = len(daily_pnl[daily_pnl != 0])
            win_days = daily_pnl[daily_pnl > 0]
            loss_days = daily_pnl[daily_pnl < 0]
            win_rate = (len(win_days) / trading_days * 100) if trading_days > 0 else 0
            
            # Streaks
            def max_streak(s):
                return (s.groupby((s != s.shift()).cumsum()).cumcount() + 1).max() if not s.empty else 0
            max_win_streak = max_streak(daily_pnl > 0)
            max_loss_streak = max_streak(daily_pnl < 0)

            # Ratios
            daily_returns = daily_pnl / INITIAL_CAPITAL
            sharpe = (daily_returns.mean() / daily_returns.std()) * np.sqrt(365) if daily_returns.std() != 0 else 0
            cumulative = daily_pnl.cumsum() + INITIAL_CAPITAL
            drawdown = cumulative - cumulative.cummax()
            max_dd = drawdown.min()
            max_dd_pct = (drawdown / cumulative.cummax()).min() * 100

            # --- DISPLAY DASHBOARD ---
            
            # Top Metrics
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Net Profit", f"${total_profit:,.2f}")
            c2.metric("Total ROI", f"{(total_profit/INITIAL_CAPITAL*100):.2f}%")
            c3.metric("Win Rate (Days)", f"{win_rate:.2f}%")
            c4.metric("Max Drawdown", f"{max_dd_pct:.2f}%")

            # Equity Curve Chart
            st.subheader("Equity Growth Curve")
            chart_data = pd.DataFrame(equity_curve, columns=["Equity"])
            st.line_chart(chart_data)

            # Detailed Report Table
            st.subheader("Detailed Performance Report")
            
            # FIX: Convert ALL numbers to Strings (f"{...}") to avoid PyArrow/Streamlit mix-type error
            report = {
                "Capital Required": f"${INITIAL_CAPITAL:,.2f}",
                "Total Trading Days": f"{total_days}",
                "Win Days": f"{len(win_days)}",
                "Loss Days": f"{len(loss_days)}",
                "Max Winning Streak": f"{max_win_streak}",
                "Max Losing Streak": f"{max_loss_streak}",
                "Sharpe Ratio": f"{sharpe:.4f}",
                "Max Profit (Day)": f"${daily_pnl.max():,.2f}",
                "Max Loss (Day)": f"${daily_pnl.min():,.2f}",
                "Total Trades": f"{total_trades}"
            }
            # orient='index' creates a table where Keys are the Index, and Values are in one column
            st.table(pd.DataFrame.from_dict(report, orient='index', columns=['Value']))

            # Trade Log
            st.subheader("Trade Log")
            st.dataframe(trades_df.style.format({"Entry": "{:.2f}", "Exit": "{:.2f}", "PnL": "{:.2f}"}))

else:
    st.info("Click 'Run Backtest' in the sidebar to start.")