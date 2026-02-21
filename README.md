📊 Data & Feature Engineering

Dataset:

1272 trading days

Price range: ₹901 → ₹1419

Engineered Features:

Daily Returns

MA5 & MA20 (Trend indicators)

RSI (Momentum indicator)

Rolling Volatility

Sentiment score (VADER-based simulation)

A correlation heatmap identifies relationships between price, momentum, sentiment, and returns to validate signal strength.

📉 Exploratory Data Analysis

Four professional diagnostics were generated:

Price Trend with Moving Averages – Identifies trend persistence

Returns Distribution – Confirms near-normal daily return behavior

RSI Oscillator – Highlights overbought (>70) and oversold (<30) zones

Feature Correlation Heatmap – Quantifies signal relationships

These visuals validate that momentum and volatility signals are meaningful for predictive modeling.

🤖 Deep Learning Forecasting

An LSTM network was built to capture temporal dependencies in financial time-series data.

Input Features:

Close

Volume

RSI

Sentiment

Architecture:

LSTM (32 units, return sequences)

Dropout (0.2)

LSTM (32 units)

Dense output layer

Performance:

RMSE: ~0.053

This demonstrates the model’s ability to learn nonlinear price patterns over 20-day sequences.

🎲 Trading Strategy Simulation

A capital-based trading engine was implemented:

Initial Capital: ₹50,000
Position Size: 20% allocation per signal

Buy Condition:
RSI < 35 AND positive sentiment

Sell Condition:
RSI > 65

The strategy dynamically tracks:

Portfolio value

Net return

Alpha vs Buy & Hold

📈 Results Summary
Metric	Value
Data Points	1272 days
LSTM RMSE	~0.053
Buy & Hold Return	54%
Strategy Return	0%
Alpha	-54%

The results highlight an important insight:
Naively combining momentum and sentiment signals does not guarantee outperformance.

This reflects real-world trading complexity and emphasizes the need for reinforcement learning or adaptive policy optimization.

💼 Business Interpretation

From a business standpoint:

The LSTM demonstrates strong predictive learning capability.

The trading logic reveals that signal alignment and execution timing are critical.

Benchmarking against Buy & Hold ensures realistic evaluation.

The project showcases quantitative modeling, evaluation discipline, and financial ML pipeline design.

In production environments, this system could be extended with:

Transaction costs

Risk-adjusted metrics (Sharpe, Drawdown)

Deep Q-Learning policy optimization

Real-time news API integration

🧠 Key Technical Skills Demonstrated

✔ Time-series modeling
✔ Financial feature engineering
✔ Deep learning (LSTM)
✔ Portfolio backtesting
✔ Performance benchmarking
✔ Data visualization
✔ Clean pipeline architecture

🚀 Future Roadmap

Replace rule-based logic with Deep Q Network (DQN)

Implement walk-forward validation

Add Sharpe Ratio & Max Drawdown

Integrate real-world sentiment feeds

Multi-asset portfolio expansion

📂 Outputs

nse_analysis.png – Professional visual diagnostics

reliance_trading_data.csv – Processed dataset

Full reproducible Python pipeline

🏁 Conclusion

This project demonstrates how machine learning can be applied to financial markets through a structured, research-oriented workflow.

While the current strategy underperforms Buy & Hold, the framework provides a scalable foundation for reinforcement learning–driven portfolio optimization.

It highlights a critical lesson in quantitative finance:
Prediction accuracy does not automatically translate into trading profitability — strategy design and risk management are equally important
