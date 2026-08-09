"""
Silver Price Prediction — PREMIUM ROUTES
==========================================
Drop this file into the friend's project root.
Then add to app.py:

    from premium_routes import register_premium_routes
    register_premium_routes(app)

All existing routes remain unchanged.
"""

from flask import Blueprint, render_template, jsonify, request
import json, math
from datetime import datetime, timedelta
import random   # Remove in production; use real data sources

premium_bp = Blueprint('premium', __name__)


def register_premium_routes(app):
    """Call this once after creating your Flask app."""
    app.register_blueprint(premium_bp)


# ─── DASHBOARD PAGE ───────────────────────────────────────────────
@premium_bp.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')


# ─── COMPARE PAGE ─────────────────────────────────────────────────
@premium_bp.route('/compare')
def compare():
    return render_template('compare.html')


# ─── ALERTS PAGE ──────────────────────────────────────────────────
@premium_bp.route('/alerts')
def alerts():
    return render_template('alerts.html')


# ─── PORTFOLIO PAGE ───────────────────────────────────────────────
@premium_bp.route('/portfolio')
def portfolio():
    return render_template('portfolio.html')


# ─── API: HISTORICAL PRICES ───────────────────────────────────────
@premium_bp.route('/api/history')
def api_history():
    """
    Returns historical silver price data for charting.

    Query params:
      days  (int)  — number of days to return (default 30, max 365)
      unit  (str)  — 'per10g' (default) or 'perkg'

    Integration tip:
      Replace the mock generation below with a query to your
      raw_data.csv / real database for authentic historical data.
    """
    try:
        days = min(int(request.args.get('days', 30)), 365)
        unit = request.args.get('unit', 'per10g')
    except (ValueError, TypeError):
        days = 30
        unit = 'per10g'

    # ── TODO: Replace with real data from Artifacts/raw_data.csv ──
    # Example using CSV:
    #   import pandas as pd
    #   df = pd.read_csv('Artifacts/raw_data.csv')
    #   df['date'] = pd.to_datetime(df['date'])
    #   df = df.tail(days)
    #   prices = (df['close'] * exchange_rate / 31.1035 * 10 * 1.03).round(0).tolist()
    #   labels = df['date'].dt.strftime('%d %b').tolist()

    base = 3650
    prices, labels = [], []
    for i in range(days):
        d = datetime.today() - timedelta(days=days - 1 - i)
        base += random.randint(-30, 40)
        val = base if unit == 'per10g' else base * 100
        prices.append(round(val, 0))
        labels.append(d.strftime('%d %b'))

    return jsonify({
        'success': True,
        'days': days,
        'unit': unit,
        'labels': labels,
        'prices': prices,
        'min': min(prices),
        'max': max(prices),
        'avg': round(sum(prices) / len(prices), 0),
    })


# ─── API: MULTI-DAY FORECAST ──────────────────────────────────────
@premium_bp.route('/api/forecast')
def api_forecast():
    """
    Returns a N-day price forecast using the existing ML model.

    Extend your existing PredictionPipeline to run multiple
    forward-pass iterations, each time using the previous
    prediction as the next input.

    Integration tip (pseudo-code):
      from src.SilverPricePrediction.pipelines.Prediction_Pipeline import PredictPipeline
      pipeline = PredictPipeline()
      predictions = []
      features = current_features.copy()
      for day in range(7):
          pred = pipeline.predict(features)
          predictions.append(pred)
          features = roll_forward(features, pred)   # shift lag features
    """
    days = int(request.args.get('days', 7))

    # ── Mock multi-day forecast (replace with real model calls) ──
    base = 3670
    forecast = []
    for i in range(days):
        d = datetime.today() + timedelta(days=i + 1)
        base += random.randint(-20, 35)
        forecast.append({
            'date':  d.strftime('%d %b'),
            'price': round(base, 0),
            'lower': round(base * 0.98, 0),   # confidence interval low
            'upper': round(base * 1.02, 0),   # confidence interval high
        })

    return jsonify({
        'success': True,
        'days_ahead': days,
        'forecast': forecast,
        'model': 'Lasso Regression (extended)',
        'confidence': '95%'
    })


# ─── API: TECHNICAL INDICATORS ────────────────────────────────────
@premium_bp.route('/api/indicators')
def api_indicators():
    """
    Returns technical indicators computed from historical price data.

    Integration tip:
      Use pandas-ta or ta-lib on your raw_data.csv to compute
      real RSI, MACD, Bollinger Bands, etc.
    """
    # ── Mock indicators (replace with real computation) ──
    rsi = round(40 + random.random() * 30, 1)
    macd = round(random.random() * 4 - 2, 3)
    ma5  = round(3600 + random.random() * 100, 0)
    ma20 = round(3550 + random.random() * 100, 0)
    ma50 = round(3500 + random.random() * 100, 0)
    bb_upper = round(3800 + random.random() * 100, 0)
    bb_lower = round(3400 + random.random() * 100, 0)

    return jsonify({
        'success': True,
        'rsi': {'value': rsi, 'signal': 'overbought' if rsi > 70 else 'oversold' if rsi < 30 else 'neutral'},
        'macd': {'value': macd, 'signal': 'bullish' if macd > 0 else 'bearish'},
        'moving_averages': {'ma5': ma5, 'ma20': ma20, 'ma50': ma50},
        'bollinger_bands': {'upper': bb_upper, 'lower': bb_lower, 'mid': round((bb_upper + bb_lower) / 2, 0)},
        'trend': 'up' if macd > 0 and rsi < 70 else 'down',
        'updated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    })


# ─── API: COMPARE METALS ──────────────────────────────────────────
@premium_bp.route('/api/compare')
def api_compare():
    """
    Returns current prices for Silver, Gold, and Platinum (INR).
    Pulls silver from your existing live price endpoint internals.
    Gold & Platinum require additional MetalpriceAPI plan or free alternative.

    Free alternatives:
      - metals-api.com
      - goldapi.io (gold only, free tier)
      - GoodReturns.in scraper (for reference price)
    """
    silver = round(3650 + random.randint(-50, 50), 0)
    gold   = round(72400 + random.randint(-500, 500), 0)
    plat   = round(29800 + random.randint(-300, 300), 0)

    return jsonify({
        'success': True,
        'currency': 'INR',
        'per_10_grams': {'silver': silver, 'gold': gold, 'platinum': plat},
        'gst_included': True,
        'gst_rate': '3%',
        'gold_silver_ratio': round(gold / silver, 2),
        'updated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    })
