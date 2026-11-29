# Stock Price Prediction Using LSTM

## 1. Introduction

Long Short-Term Memory (LSTM) is a type of Recurrent Neural Network (RNN) that can learn patterns from sequential data. In this project, LSTM is used to predict Apple stock prices based on historical closing prices. The purpose is to demonstrate how deep learning can be applied to a real-world time series problem.

## 2. Case Description

Stock prices change over time because of market conditions, company performance, and other factors. This project uses the closing prices from the previous 60 trading days to predict the closing price of the next trading day. The model uses 32 LSTM units and one dense output neuron. It is trained for 10 epochs using the Adam optimizer and Mean Squared Error (MSE) as the loss function.

## 3. Data Description

The dataset is obtained from [Yahoo Finance](https://finance.yahoo.com/quote/AAPL/history/) using the yfinance library. The requested period is January 1, 2018 to January 1, 2025 (end date excluded).

| Attribute | Description |
| --- | --- |
| Date | Trading date |
| Open | Opening price |
| High | Highest daily price |
| Low | Lowest daily price |
| Close | Closing price |
| Volume | Number of shares traded |

Only the Close attribute is used as the model input. The data is divided chronologically into 80% training and 20% testing. MinMaxScaler is fitted on the training data only, and the data is arranged into sequences of 60 trading days.

## 4. Performance Analysis

The model is evaluated using Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE). Both metrics are calculated in USD after converting the predictions back to their original scale. Lower values indicate smaller prediction errors.

- MAE measures the average absolute difference between actual and predicted prices.
- RMSE gives more weight to larger prediction errors.
- The training loss graph shows how the training error changes across epochs.
- The prediction graph compares actual and predicted closing prices on the test data.

A baseline that predicts the previous day's closing price is also used for comparison.

| Model | MAE (USD) | RMSE (USD) |
| --- | --- | --- |
| LSTM | 5.5639 | 6.8183 |
| Previous price baseline | 2.0002 | 2.7015 |

Based on the Google Colab test results, the LSTM model has an average absolute prediction error of about $5.56. The previous price baseline performs better because it has lower MAE and RMSE values. The prediction graph shows that LSTM follows the general stock price trend, but its predictions are smoother and often lag behind sudden price changes. This is especially noticeable during the price increase near the end of 2024. The model could be improved by testing different sequence lengths and model settings using a separate validation set. The results are from one Colab run and are rounded to four decimal places.

This is a one-step-ahead prediction using observed historical prices, not a multi-day forecast. Stock prices are affected by external factors such as news and economic conditions, which are not included in this model.

## 5. Coding

The complete implementation is available in [LSTM_Stock_Prediction.ipynb](LSTM_Stock_Prediction.ipynb).

To run the project, open [Google Colab](https://colab.research.google.com/), upload the notebook, and select Runtime > Run all. The dataset is downloaded automatically. The code requires an internet connection and uses TensorFlow, NumPy, pandas, Matplotlib, scikit-learn, and yfinance.

### Complete implementation

```python
!pip -q install yfinance

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense

tf.keras.utils.set_random_seed(42)
data = yf.download("AAPL", start="2018-01-01", end="2025-01-01", auto_adjust=False, progress=False)
if data.empty:
    raise RuntimeError("Download failed. Please rerun this cell later.")
close = data["Close"].dropna()
prices = close.to_numpy().reshape(-1, 1)
print(data.head())
plt.figure(figsize=(10,4))
plt.plot(close.index, prices)
plt.title("Apple Historical Closing Price")
plt.ylabel("USD")
plt.show()

split = int(len(prices) * 0.8)
scaler = MinMaxScaler()
scaler.fit(prices[:split])
scaled = scaler.transform(prices)

X, y = [], []
for i in range(60, len(scaled)):
    X.append(scaled[i-60:i])
    y.append(scaled[i, 0])
X, y = np.array(X), np.array(y)
X_train, X_test = X[:split-60], X[split-60:]
y_train, y_test = y[:split-60], y[split-60:]
print(X_train.shape, X_test.shape)

model = Sequential([Input(shape=(60, 1)), LSTM(32), Dense(1)])
model.compile(optimizer="adam", loss="mse")
model.summary()
history = model.fit(X_train, y_train, epochs=10, batch_size=32, shuffle=False, verbose=1)
plt.plot(history.history["loss"])
plt.title("Training Loss")
plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.show()

predicted = scaler.inverse_transform(model.predict(X_test, verbose=0)).ravel()
actual = prices[split:, 0]
baseline = prices[split-1:-1, 0]
for name, values in [("LSTM", predicted), ("Previous price baseline", baseline)]:
    print(name, "MAE:", mean_absolute_error(actual, values))
    print(name, "RMSE:", np.sqrt(mean_squared_error(actual, values)))
plt.figure(figsize=(12,5))
plt.plot(close.index[split:], actual, label="Actual price")
plt.plot(close.index[split:], predicted, label="LSTM prediction")
plt.xlabel("Date")
plt.ylabel("Price (USD)")
plt.legend()
plt.show()
```