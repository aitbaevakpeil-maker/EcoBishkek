
import pandas as pd
import numpy as np

from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf
from sklearn.linear_model import LinearRegression


# Формирование временного ряда
def prepare_time_series(df, indicator, frequency):

    series = (
        df.set_index("time")[indicator]
        .sort_index()
        .resample(frequency)
        .mean()
    )

    return series


# Скользящее среднее
def moving_average(series, window):

    return series.rolling(
        window=window
    ).mean()


# Экспоненциальное сглаживание
def exponential_smoothing(series, alpha):

    return series.ewm(
        alpha=alpha,
        adjust=False
    ).mean()


# Линейный тренд
def calculate_trend(series):

    x = np.arange(len(series)).reshape(-1, 1)
    y = series.values

    model = LinearRegression()

    model.fit(x, y)

    trend = pd.Series(
        model.predict(x),
        index=series.index
    )

    return trend, model.coef_[0]


# Декомпозиция временного ряда
def decompose_series(series, period, model_type):

    return seasonal_decompose(
        series,
        model=model_type,
        period=period,
        extrapolate_trend="freq"
    )


# Автокорреляция
def calculate_autocorrelation(series, max_lags):

    values = acf(
        series,
        nlags=max_lags,
        fft=True
    )

    return pd.DataFrame({
        "Лаг": range(len(values)),
        "Автокорреляция": values
    })
