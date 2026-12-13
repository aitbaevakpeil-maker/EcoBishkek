
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)


# Линейная экстраполяция
def linear_extrapolation(series, horizon):

    x = np.arange(len(series))
    y = series.to_numpy()

    coefficients = np.polyfit(x, y, 1)

    future_x = np.arange(
        len(series),
        len(series) + horizon
    )

    predictions = np.polyval(
        coefficients,
        future_x
    )

    return predictions


# Полиномиальная экстраполяция
def polynomial_extrapolation(
    series,
    horizon,
    degree
):

    x = np.arange(len(series))
    y = series.to_numpy()

    coefficients = np.polyfit(
        x,
        y,
        degree
    )

    future_x = np.arange(
        len(series),
        len(series) + horizon
    )

    predictions = np.polyval(
        coefficients,
        future_x
    )

    return predictions


# Экспоненциальная экстраполяция
def exponential_extrapolation(series, horizon):

    x = np.arange(len(series))
    y = series.to_numpy()

    if (y <= 0).any():
        raise ValueError(
            "Экспоненциальная модель требует "
            "положительных значений"
        )

    # Логарифмирование
    log_y = np.log(y)

    b, log_a = np.polyfit(
        x,
        log_y,
        1
    )

    future_x = np.arange(
        len(series),
        len(series) + horizon
    )

    predictions = np.exp(
        log_a + b * future_x
    )

    return predictions


# Оценка точности экстраполяции
def evaluate_extrapolation(actual, predicted):

    mse = mean_squared_error(
        actual,
        predicted
    )

    return {
        "MAE": mean_absolute_error(
            actual,
            predicted
        ),
        "MSE": mse,
        "RMSE": np.sqrt(mse)
    }


# Формирование будущих дат
def create_future_dates(series, horizon):

    return pd.date_range(
        start=series.index[-1] + pd.Timedelta(days=1),
        periods=horizon,
        freq="D"
    )
