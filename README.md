<img src=".github/readme-cover.svg" width="100%" alt="Quant — Inspect the model behind the signal." />

[Visual tour](#tour)　·　[Quick Start](#guide-1)　·　[Architecture](#guide-2)　·　[Disclaimer](#guide-3)

# Quant AI Engine

Trace a result from input features through seven base models to the final consensus. Check the out-of-sample results and assumptions before interpreting any score. This is an analysis tool, not investment advice.

> **Check the split**  
> Look at which observations the model trained on and which it evaluated later. Keep historical results separate from expectations for future performance.

<sub>I built this project with substantial help from AI tools, from early design through code and revisions.</sub>

---

<a name="tour"></a>

## Read an analysis

<a href=".github/walkthrough.jpg"><img src=".github/walkthrough.jpg" width="100%" alt="Quant dashboard showing the ticker controls, price chart and conviction score." /></a>

<sub>Streamlit screenshot with a synthetic DEMO price series. All displayed values are illustrative.</sub>

1. Select a ticker, date range and interval in the sidebar.
2. Run the analysis and compare the chart with the score.
3. Inspect the backtest assumptions and drawdown before interpreting the results.

## 🌟 Overview

The Black-Box Quant AI Engine moves beyond simple technical analysis. It ingests raw market data, engineers high-precision financial features (including Garman-Klass volatility and Z-score normalized indicators), and passes them through a stacked ensemble of **7 distinct machine learning algorithms**. 

The models vote, a meta-learner calculates the final probability, and the system outputs a single, definitive **BUY**, **SELL**, or **HOLD** signal—complete with Kelly Criterion-based position sizing and an out-of-sample equity curve.

<a name="guide-1"></a>

## 🚀 Quick Start (Zero-Config)

You **only** need Streamlit installed. The application automatically detects, installs, and imports all other complex dependencies (XGBoost, LightGBM, CatBoost, etc.) at runtime.

```bash
# 1. Install Streamlit (the only manual requirement)
pip install streamlit

# 2. Run the application
streamlit run app.py
```

*(Note: First run may take 10-20 seconds as it auto-installs the ML libraries via pip.)*

---

<a name="guide-2"></a>

## 🧠 Black-Box Architecture

The engine avoids relying on a single model, which is prone to overfitting in financial markets. Instead, it uses a **Two-Layer Stacking Ensemble**.

### Layer 1: Base Learners (7 Models)
All base models are heavily regularized (`max_depth=2`, `learning_rate=0.01`) to prevent curve-fitting:
1. **XGBoost** (Gradient Boosting)
2. **LightGBM** (Leaf-wise Gradient Boosting)
3. **CatBoost** (Ordered Boosting)
4. **Random Forest** (Bagging)
5. **Extra Trees** (Extremely Randomized Trees)
6. **Scikit-Learn Gradient Boosting**
7. **Logistic Regression** (Linear baseline)

### Layer 2: Meta-Learner
A regularized **Logistic Regression** model takes the prediction probabilities from all 7 base models as inputs and learns how to best weigh their opinions to generate the final Master Probability.

### Signal Logic
* `Master Probability ≥ 0.55` → **BUY** 🚀
* `Master Probability ≤ 0.45` → **SELL** 🔻
* Between 0.45 and 0.55 → **HOLD** ⚖️

---

## 🧮 Core Features

### 1. High-Precision Feature Pipeline
The app doesn't just feed raw prices to ML models. It calculates advanced mathematical features:
* **Garman-Klass Volatility**: More precise than standard historical volatility by incorporating intra-day high/low ranges.
* **Z-Score Normalization**: RSI, MACD, and Volume are normalized against their 50-day rolling mean/std to provide mean-reversion context rather than raw oscillating values.
* **ATR-Based Asymmetric Targets**: The ML target variable isn't just "up or down." It defines a bullish signal only if the asset moves up by `1.2x ATR` *without* violating a downside `1.2x ATR` stop.

### 2. Kelly Criterion Position Sizer
Replaces arbitrary share sizing with quantitative risk management:
* Calculates Win Probability based on Out-of-Sample (OOS) accuracy.
* Applies the **Half-Kelly Fraction** to prevent ruin.
* Cross-references with user-defined max risk % and ATR-based stop distance to output exact share allocation, target price, and stop loss.

### 3. Out-of-Sample (OOS) Backtesting
* The data is strictly split 80/20 (Chronological, no look-ahead bias).
* Models are trained on the past 80% and evaluated on the most recent 20%.
* Plots the Strategy Equity Curve vs. a Buy & Hold benchmark.

### 4. Precision Charting & Financials
* Interactive Plotly candlestick charts with 20/50 SMA overlays and colored volume bars.
* Direct API pulls for Income Statements, Balance Sheets, and Cash Flow statements.

---

## 📖 Usage Guide

1. **Select an Asset**: Choose from the preset list (NVDA, AAPL, TSLA, etc.) or type any valid Yahoo Finance ticker (e.g., `BTC-USD`, `RELIANCE.NS`).
2. **Configure Risk**: Set your total Portfolio Capital and Maximum Risk per Trade (%) in the sidebar.
3. **Read the Signal**: The giant dashboard banner is your single consensus AI decision.
4. **Size the Trade**: Go to the 🧮 *Position Sizer* tab. Enter your desired Reward/Risk ratio to see exactly how many shares to buy and where to set your stop/target.
5. **Validate**: Check the 📈 *Backtest Performance* tab to ensure the model is currently performing well out-of-sample on this specific asset.

---

## 🎨 UI Theme
The application features a custom "Balanced Monochromatic" dark theme engineered for high-visibility in low-light trading environments. Text is forced to pure crisp white (`#FFFFFF`) against medium slate grey (`#1E293B`), with vivid emerald/rose accents for instant signal recognition.

---

<a name="guide-3"></a>

## ⚠️ Disclaimer

**This software is for educational and quantitative research purposes only.** 
It does not constitute financial advice, solicitation, or recommendation to buy or sell any securities. Machine learning models in finance are prone to overfitting and regime changes. Always paper-trade before risking real capital. Past model accuracy (OOS) does not guarantee future performance.

---

## 🆓 Free alternative to paid tools

Quant AI Engine is free to use for education and research. It replaces paid market-analytics subscriptions with a transparent local dashboard:

| Paid tool | What people pay for | Free alternative in Quant AI Engine |
| :--- | :--- | :--- |
| **TradingView Pro / Premium** | Paid plans for indicators, alerts and layouts | Free ML signals, Kelly position sizing, OOS backtests and candlestick charts |
| **Bloomberg Terminal** | Expensive subscription for financial analytics | Free 7-model stacked ensemble and financial statements from public data |
| **Tickeron** | Paid AI trading signals | Free local BUY / SELL / HOLD probabilities with published model logic |
| **Danelfin** | Paid AI stock analytics | Free explainable ML dashboard with no account and no subscription |
| **Simply Wall St Premium** | Paid visual company analytics | Free charts, risk sizing and equity-curve backtests |
| **Zacks Premium** | Paid stock ranks and research | Free out-of-sample evaluation and no vendor lock-in |

> **Disclaimer:** Educational and quantitative research only. This is not financial advice.
