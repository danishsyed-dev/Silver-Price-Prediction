# 🪙 Silver Price Prediction — Precision Terminal

Institutional-grade commodity intelligence engine and neural forecasting suite for the Indian Silver market.

[![Terminal Status](https://img.shields.io/badge/Terminal-v3.0--Active-00ff41?style=for-the-badge&logo=googlesheets)](https://danishali11903-silver-price-prediction.hf.space/)
[![Aesthetic](https://img.shields.io/badge/Design-Precision%20Fintech-b8c5d6?style=for-the-badge)](https://github.com/danishsyed-dev/Silver-Price-Prediction)
[![ML Core](https://img.shields.io/badge/Neural%20Core-Lasso%20V3-e8a020?style=for-the-badge)](https://www.python.org/)

---

## 💎 Premium Infrastructure (v3.0)

Beyond basic prediction, the **Precision Terminal** integrates a suite of high-fidelity analytics tools designed for institutional-grade market monitoring.

### 📊 1. Live Analyst Dashboard (`/dashboard`)
*   **Real-time Spot Matrix:** Instant valuation per 10g and kg including Indian GST.
*   **Institutional Charting:** 7/30/90-day volatility history powered by high-performance Chart.js engines.
*   **Technical Matrix:** Live RSI, MACD, and Bollinger Band signals calculated on-the-fly.

### ⚖️ 2. Metals Correlation Engine (`/compare`)
*   **Cross-Commodity Yields:** Side-by-side performance benchmarking of Silver vs Gold vs Platinum.
*   **Gold-to-Silver Ratio (GSR):** Real-time valuation outlier detection and historical mean-reversion analysis.
*   **Normalized Performance Index:** Rebased growth tracking across multiple asset classes.

### 🔔 3. Dynamic Alert Protocol (`/alerts`)
*   **Threshold Monitoring:** Set persistent browser-based triggers for price breakouts or drops.
*   **Volatility Signals:** Monitor percentage deltas and receive push-notifications via browser integration.
*   **LocalHub Persistence:** Secure, zero-backend storage of alert configurations using LocalStorage.

### 💼 4. Asset Portfolio Matrix (`/portfolio`)
*   **Mark-to-Market (MTM):** Real-time unrealized P&L calculations for physical and digital holdings.
*   **Mass Accumulation:** Track total grams and kilograms across Coins, Bars, Jewellery, and ETFs.
*   **Vector Analysis:** Periodic performance vectors visualizing your wealth growth over time.

---

## 🛠 Neural Core (ML Architecture)

The prediction engine utilizes a high-precision **Lasso Regression** model optimized for the Indian commodity market context.

| Analytic Metric | System Value |
|:--- |:--- |
| **Model Algorithm** | Neural Lasso V3 |
| **Statistical R²** | 0.9836 (98.3%) |
| **Data Node** | MetalpriceAPI / yFinance |
| **Update Cycle** | Real-time / 24h Catch-up |

### Dynamic Features
-   **Lag Vectors:** T-1 through T-7 price history.
-   **Moving Averages:** 5, 10, and 20-day institutional windows.
-   **Momentum Indicators:** Multi-period RSI and MACD signal cross-validation.

---

## 🏗️ Terminal Setup

### 1. Initialize Node
```bash
git clone https://github.com/danishsyed-dev/Silver-Price-Prediction.git
cd Silver-Price-Prediction
```

### 2. Boot dependencies
```bash
pip install -r requirements.txt
```

### 3. Deploy Local Terminal
```bash
python app.py
```
Open: **http://localhost:5000** (or defined port)

---

## 📁 System Structure

```text
Silver-Price-Prediction/
├── app.py                          # Terminal Application Hub
├── premium_routes.py               # Institutional Logic Blueprint
├── Artifacts/                      # Neural Core weights (Lasso)
├── src/SilverPricePrediction/      # Prediction Pipelines
├── static/
│   ├── premium.css                 # Precision Fintech Design System
│   └── favicon.png                 # Ag Terminal Icon
├── templates/
│   ├── index.html                  # Terminal Mainframe
│   ├── dashboard.html              # Analytics Mesh
│   ├── compare.html                # Correlation Matrix
│   ├── alerts.html                 # Signal Hub
│   └── portfolio.html              # Asset Hub
└── render.yaml                     # Production Deployment Spec
```

---

## 📝 Performance Conversion Logic
The Precision Terminal applies a rigorous 6-step valuation protocol for the Indian market:
1. **Global Capture:** USD price per troy ounce.
2. **Currency Sync:** Real-time USD/INR exchange vector.
3. **Mass Normalization:** Conversion to INR per gram (31.1035 ratio).
4. **Duty Injection:** Import Duty calculation (+6%).
5. **Premium Offset:** Local market premium adjustment (+10%).
6. **Statutory Levy:** GST injection (+3%).

---

## ⚠️ Risk Disclaimer
**This project is for educational and analytical purposes only.** Accurate valuations at local jewellers vary based on making charges (8-20%), purity deltas, and regional premiums. Terminal data should not be used as the sole basis for financial decisions.

---

## ⛓️ Source Registry
Created by **Danish Syed** | Premium Edition by **Antigravity AI**
GitHub: [@danishsyed-dev](https://github.com/danishsyed-dev)

---
*Prices are indicative of the Hyderabad market rates. Indian standard GST @ 3% applied.*
