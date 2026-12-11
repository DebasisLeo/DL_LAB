import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, LSTM, GRU, Dense, Bidirectional


# For reproducibility
np.random.seed(42)

# Number of observations
n = 1000

# Create dates
dates = pd.date_range(
    start="2025-01-07",
    periods=n,
    freq="D"
)

# Day number
day = np.arange(n)

# Long-term seasonal pattern
# Approximately one yearly cycle
seasonal = 8 * np.sin(2 * np.pi * day / 365)

# Short-term temperature variation
short_term = 2 * np.sin(2 * np.pi * day / 30)

# Small increasing trend
trend = 0.002 * day

# Random noise
noise = np.random.normal(
    loc=0,
    scale=1.2,
    size=n
)

# Average temperature
base_temperature = 25

# Final temperature
temperature = (
    base_temperature
    + seasonal
    + short_term
    + trend
    + noise
)

# Create DataFrame
df = pd.DataFrame({
    "date": dates,
    "day": day + 1,
    "temperature": np.round(temperature, 2)
})

# Save CSV
df.to_csv("daily_temperature.csv",index=False)

# print("Dataset created successfully!")
# print(df.head(10))
# print("\nShape:", df.shape)
# plt.plot(df["day"], df["temperature"])
# plt.xlabel("Day")
# plt.ylabel("Temperature")
# plt.title("Daily Temperature")
# plt.show()


# 1. Load the temperature dataset

df = pd.read_csv("daily_temperature.csv")

print(df.head())
print("Dataset shape:", df.shape)



# 2. Select temperature column

temp = df["temperature"].values.reshape(-1, 1)



# 3. Scale the temperature values

scaler = MinMaxScaler()

temp_scaled = scaler.fit_transform(temp)


# 4. Create sequences

sequence_length = 5

X = []
y = []

for i in range(len(temp_scaled) - sequence_length):

    X.append(temp_scaled[i:i + sequence_length])

    y.append(temp_scaled[i + sequence_length])


X = np.array(X)
y = np.array(y)

print("X shape before splitting:", X.shape)
print("y shape:", y.shape)


# 5. Train-test split
# shuffle=False is important for time-series data

split = int(len(X) * 0.8)

X_train = X[:split]
X_test = X[split:]

y_train = y[:split]
y_test = y[split:]

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)


#simple RNN
simple_rnn_model = Sequential([
    SimpleRNN(
        8,
        input_shape=(sequence_length, 1)
    ),
    Dense(1)
])

simple_rnn_model.compile(
    optimizer="adam",
    loss="mse"
)

print("\nTraining Simple RNN...")

simple_rnn_model.fit(
    X_train,
    y_train,
    epochs=20,
    verbose=1
)



#LSTM

lstm_model = Sequential([
    LSTM(
        8,
        input_shape=(sequence_length, 1)
    ),
    Dense(1)
])

lstm_model.compile(
    optimizer="adam",
    loss="mse"
)

print("\nTraining LSTM...")

lstm_model.fit(
    X_train,
    y_train,
    epochs=20,
    verbose=1
)


#GRU
gru_model = Sequential([
    GRU(
        8,
        input_shape=(sequence_length, 1)
    ),
    Dense(1)
])

gru_model.compile(
    optimizer="adam",
    loss="mse"
)

print("\nTraining GRU...")

gru_model.fit(
    X_train,
    y_train,
    epochs=20,
    verbose=1
)


#evaluate
simple_rnn_loss = simple_rnn_model.evaluate(
    X_test,
    y_test,
    verbose=0
)

lstm_loss = lstm_model.evaluate(
    X_test,
    y_test,
    verbose=0
)

gru_loss = gru_model.evaluate(
    X_test,
    y_test,
    verbose=0
)

bidirectional_rnn_loss = bidirectional_rnn_model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print("Simple RNN MSE:", simple_rnn_loss)

print("LSTM MSE:", lstm_loss)

print("GRU MSE:", gru_loss)

print("Bidirectional RNN MSE:", bidirectional_rnn_loss)

