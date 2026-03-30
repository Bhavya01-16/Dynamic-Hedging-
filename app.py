import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import norm

# ----------------- PAGE CONFIG -----------------
st.set_page_config(page_title="Delta Hedging Simulator", page_icon="📈", layout="wide")

# ----------------- BLACK-SCHOLES FUNCTIONS -----------------
def bs_d1(S, K, T, r, sigma):
    """Calculate d1 in Black-Scholes."""
    # Add a tiny amount to T to prevent divide by zero at expiration
    T = max(T, 1e-10)
    return (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))

def bs_call_price(S, K, T, r, sigma):
    """Calculate Black-Scholes Call Option Price."""
    T = max(T, 1e-10)
    d1 = bs_d1(S, K, T, r, sigma)
    d2 = d1 - sigma * np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

def bs_call_delta(S, K, T, r, sigma):
    """Calculate Black-Scholes Call Option Delta."""
    T = max(T, 1e-10)
    d1 = bs_d1(S, K, T, r, sigma)
    return norm.cdf(d1)

# ----------------- SIMULATION ENGINE -----------------
def run_simulation(S0, K, T_days, r, sigma, n_options, steps_per_day):
    """
    Simulates stock path and tracks hedged vs unhedged PnL.
    T_days: Days to expiry
    n_options: Number of option contracts (1 contract = 100 shares)
    """
    dt = 1 / 365 / steps_per_day
    total_steps = T_days * steps_per_day
    
    # 1. Simulate Stock Price (Geometric Brownian Motion)
    np.random.seed(np.random.randint(0, 10000))
    Z = np.random.standard_normal(total_steps)
    S = np.zeros(total_steps + 1)
    S[0] = S0
    for t in range(1, total_steps + 1):
        # S_t = S_{t-1} * exp((r - 0.5*sigma^2)dt + sigma*sqrt(dt)*Z)
        S[t] = S[t-1] * np.exp((r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z[t-1])

    # Time remaining arrays
    time_array = np.linspace(T_days/365, 0, total_steps + 1)
    
    # Trackers
    call_prices = np.zeros(total_steps + 1)
    deltas = np.zeros(total_steps + 1)
    cash = np.zeros(total_steps + 1)
    stocks_held = np.zeros(total_steps + 1)
    
    # Options multiplier
    multiplier = 100 * n_options
    
    # Initial State (t=0)
    call_prices[0] = bs_call_price(S[0], K, time_array[0], r, sigma)
    deltas[0] = bs_call_delta(S[0], K, time_array[0], r, sigma)
    
    # Hedging rule: Sell delta * multiplier shares
    stocks_held[0] = -deltas[0] * multiplier
    
    # We receive cash from selling the shares short
    cash[0] = -stocks_held[0] * S[0] 
    
    unhedged_pnl = np.zeros(total_steps + 1)
    hedged_pnl = np.zeros(total_steps + 1)
    
    # Base portfolio values
    initial_unhedged_val = call_prices[0] * multiplier
    initial_hedged_val = initial_unhedged_val + (stocks_held[0] * S[0]) + cash[0]
    
    # Loop through time
    for t in range(1, total_steps + 1):
        # Current option price and delta
        call_prices[t] = bs_call_price(S[t], K, time_array[t], r, sigma)
        deltas[t] = bs_call_delta(S[t], K, time_array[t], r, sigma)
        
        # Calculate Unhedged PnL
        current_unhedged_val = call_prices[t] * multiplier
        unhedged_pnl[t] = current_unhedged_val - initial_unhedged_val
        
        # Calculate Target stock position (Rebalancing)
        target_stocks = -deltas[t] * multiplier
        
        # How many shares do we need to buy/sell?
        shares_bought = target_stocks - stocks_held[t-1]
        
        # Update Stocks Held
        stocks_held[t] = target_stocks
        
        # Update Cash (Add interest from prev period, subtract cost of buying/selling new shares)
        cash[t] = cash[t-1] * np.exp(r * dt) - (shares_bought * S[t])
        
        # Calculate Hedged Portfolio Value
        current_hedged_val = current_unhedged_val + (stocks_held[t] * S[t]) + cash[t]
        hedged_pnl[t] = current_hedged_val - initial_hedged_val

    # Create dataframe for plotting
    days = np.linspace(0, T_days, total_steps + 1)
    df = pd.DataFrame({
        'Day': days,
        'Stock Price': S,
        'Option Price': call_prices,
        'Delta': deltas,
        'Short Stock Pos': stocks_held,
        'Cash': cash,
        'Unhedged PnL': unhedged_pnl,
        'Hedged PnL': hedged_pnl
    })
    
    return df

# ----------------- UI DESIGN -----------------
st.title("Dynamic Delta Hedging Simulator")
st.markdown("""
<style>
    .big-font { font-size: 20px !important; font-weight: bold; }
    .highlight { background-color: #f0f2f6; padding: 15px; border-radius: 10px; margin-bottom: 20px;}
</style>
""", unsafe_allow_html=True)

st.sidebar.header("🔧 Simulation Parameters")
    
S0 = st.sidebar.number_input("Initial Stock Price ($)", value=100.0, step=1.0)
K = st.sidebar.number_input("Strike Price ($)", value=100.0, step=1.0)
T_days = st.sidebar.slider("Days to Expiry", min_value=1, max_value=365, value=30)
sigma = st.sidebar.slider("Volatility (σ)", min_value=0.1, max_value=1.0, value=0.2, step=0.05)
r = st.sidebar.number_input("Risk-Free Rate (r)", value=0.05, step=0.01)
n_options = st.sidebar.number_input("Number of Options Contracts (1 = 100 shares)", value=1, min_value=1)
steps_per_day = st.sidebar.slider("Rebalances per Day", min_value=1, max_value=10, value=1)

run_btn = st.sidebar.button("🚀 Run Simulation", use_container_width=True, type="primary")

st.markdown("""
This application simulates a random stock path using Geometric Brownian Motion, prices an option using Black-Scholes, and demonstrates how continuously hedging the position (Dynamic Delta Hedging) neutralizes directional risk to create a smooth PnL curve.
""")

if run_btn:
    with st.spinner("Simulating Random Walk and Black-Scholes Delta..."):
        df = run_simulation(S0, K, T_days, r, sigma, n_options, steps_per_day)
        
        # --- Layout ---
        st.subheader(f"📊 Results: {T_days} Day Simulation")
        
        # Metric Cards
        fin_unhedged = df['Unhedged PnL'].iloc[-1]
        fin_hedged = df['Hedged PnL'].iloc[-1]
        
        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("Final Stock Price", f"${df['Stock Price'].iloc[-1]:.2f}", f"{(df['Stock Price'].iloc[-1] - S0):.2f}")
        mc2.metric("Final Unhedged PnL", f"${fin_unhedged:.2f}")
        mc3.metric("Final Hedged PnL", f"${fin_hedged:.2f}")
        
        # --- Plotting ---
        # 1. Price Path
        fig_price = go.Figure()
        fig_price.add_trace(go.Scatter(x=df['Day'], y=df['Stock Price'], mode='lines', name='Stock Price', line=dict(color='blue')))
        fig_price.add_hline(y=K, line_dash="dash", line_color="red", annotation_text="Strike Price (K)")
        fig_price.update_layout(title="Simulated Stock Price (Random Walk)", xaxis_title="Days", yaxis_title="Price ($)", template="plotly_white", height=300)
        st.plotly_chart(fig_price, use_container_width=True)
        
        st.markdown("---")
        
        # 2. PnL Comparison
        st.markdown("### The Magic: Volatile vs Smooth PnL")
        st.markdown("Notice how the Unhedged PnL wildly swings with the stock price, while the Hedged PnL stays remarkably flat (close to zero).")
        
        fig_pnl = go.Figure()
        fig_pnl.add_trace(go.Scatter(x=df['Day'], y=df['Unhedged PnL'], mode='lines', name='Unhedged PnL', line=dict(color='red', width=2)))
        fig_pnl.add_trace(go.Scatter(x=df['Day'], y=df['Hedged PnL'], mode='lines', name='Hedged PnL', line=dict(color='green', width=3)))
        fig_pnl.update_layout(title="Unhedged vs Hedged PnL Over Time", xaxis_title="Days", yaxis_title="PnL ($)", template="plotly_white", hovermode="x unified")
        st.plotly_chart(fig_pnl, use_container_width=True)
        
        st.markdown("---")
        
        # 3. Greeks & Portfolio Stats
        col_g1, col_g2 = st.columns(2)
        
        with col_g1:
            fig_delta = go.Figure()
            fig_delta.add_trace(go.Scatter(x=df['Day'], y=df['Delta'], mode='lines', name='Option Delta', fill='tozeroy'))
            fig_delta.update_layout(title="Option Delta Evolution", xaxis_title="Days", yaxis_title="Delta", template="plotly_white", height=300)
            st.plotly_chart(fig_delta, use_container_width=True)
            
        with col_g2:
            fig_port = go.Figure()
            fig_port.add_trace(go.Scatter(x=df['Day'], y=df['Short Stock Pos'], mode='lines', name='Shares Shorted', line=dict(color='orange')))
            fig_port.update_layout(title="Hedging Rebalancing (Shares Shorted)", xaxis_title="Days", yaxis_title="Number of Shares", template="plotly_white", height=300)
            st.plotly_chart(fig_port, use_container_width=True)
            
        st.success("🏁 **Interpretation:** The green Hedged PnL curve demonstrates how actively adjusting our short stock position (based on changing Delta) successfully neutralizes the large directional risks seen in the red curve!")

else:
    st.info("👈 Click **Run Simulation** in the sidebar to visualize the magic of Delta Hedging.")
