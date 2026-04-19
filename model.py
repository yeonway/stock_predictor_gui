# model.py
from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping

@dataclass
class TrainedModel:
    model: any
    scaler_X: MinMaxScaler
    scaler_y: MinMaxScaler
    window: int
    n_features: int

def make_sequences(X: np.ndarray, y: np.ndarray, window: int):
    Xs, ys = [], []
    for i in range(window, len(X)):
        Xs.append(X[i-window:i])
        ys.append(y[i])
    return np.asarray(Xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)

def build_lstm(window: int, n_features: int) -> Sequential:
    model = Sequential([
        Input(shape=(window, n_features)),
        LSTM(64, return_sequences=True),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(16, activation="relu"),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse")
    return model

def train_model(X_train_2d: np.ndarray, y_train_1d: np.ndarray, window: int, epochs: int = 30, batch_size: int = 32, verbose: int = 0) -> TrainedModel:
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()

    X_train_scaled = scaler_X.fit_transform(X_train_2d)
    y_train_scaled = scaler_y.fit_transform(y_train_1d.reshape(-1, 1)).reshape(-1)

    X_seq, y_seq = make_sequences(X_train_scaled, y_train_scaled, window=window)

    model = build_lstm(window=window, n_features=X_train_scaled.shape[1])
    cb = EarlyStopping(monitor="loss", patience=5, restore_best_weights=True)
    model.fit(X_seq, y_seq, epochs=epochs, batch_size=batch_size, verbose=verbose, callbacks=[cb])

    return TrainedModel(model=model, scaler_X=scaler_X, scaler_y=scaler_y, window=window, n_features=X_train_scaled.shape[1])

def predict_next_close(trained: TrainedModel, latest_window_2d: np.ndarray) -> float:
    X_scaled = trained.scaler_X.transform(latest_window_2d)
    X_seq = X_scaled.reshape(1, trained.window, trained.n_features)
    pred_scaled = trained.model.predict(X_seq, verbose=0).reshape(-1, 1)
    pred = trained.scaler_y.inverse_transform(pred_scaled)[0, 0]
    return float(pred)

def predict_series(trained: TrainedModel, X_2d: np.ndarray, window: int) -> np.ndarray:
    X_scaled = trained.scaler_X.transform(X_2d)
    preds = [np.nan] * window
    for i in range(window, len(X_scaled)):
        X_seq = X_scaled[i-window:i].reshape(1, window, trained.n_features)
        p_scaled = trained.model.predict(X_seq, verbose=0).reshape(-1, 1)
        p = trained.scaler_y.inverse_transform(p_scaled)[0, 0]
        preds.append(float(p))
    return np.asarray(preds, dtype=np.float64)
