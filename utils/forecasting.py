
import numpy as np
import pandas as pd
import warnings

from statsmodels.tsa.arima.model import ARIMA

from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)


# Формирование среднесуточного ряда
def prepare_forecast_data(df, indicator):

    series = (
        df.set_index("time")[indicator]
        .sort_index()
        .resample("D")
        .mean()
        .asfreq("D")
    )

    return series


# Наивный прогноз
def naive_forecast(series, horizon):

    return np.full(
        horizon,
        series.iloc[-1]
    )


# Модель ARIMA
def arima_forecast(series, horizon, order):

    model = ARIMA(
        series,
        order=order
    ).fit()

    forecast = model.get_forecast(
        steps=horizon
    )

    predicted = forecast.predicted_mean

    confidence = forecast.conf_int(
        alpha=0.05
    )

    return predicted, confidence


# Универсальная функция прогнозирования
def make_forecast(
    series,
    horizon,
    method,
    order
):

    confidence = None

    with warnings.catch_warnings():

        warnings.simplefilter(
            "error",
            ConvergenceWarning
        )

        if method == "Наивный прогноз":

            prediction = naive_forecast(
                series,
                horizon
            )

        elif method == "ARIMA":

            prediction, confidence = arima_forecast(
                series,
                horizon,
                order
            )

        else:

            raise ValueError("Неизвестный метод")

    prediction = np.asarray(
        prediction,
        dtype=float
    )

    if not np.isfinite(prediction).all():

        raise ValueError(
            "Модель вернула некорректные значения"
        )

    # Исключение отрицательных концентраций
    prediction = np.maximum(prediction, 0)

    if confidence is not None:

        confidence = confidence.clip(lower=0)

    return prediction, confidence


# Оценка точности прогноза
def evaluate_forecast(actual, predicted):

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


# Сравнение моделей на трёх интервалах
def compare_models(
    series,
    horizon,
    methods,
    order
):

    results = []
    errors = {}

    for method in methods:

        actual_all = []
        predicted_all = []

        try:

            for fold in range(3, 0, -1):

                split = len(series) - fold * horizon

                train = series.iloc[:split]

                test = series.iloc[
                    split:split + horizon
                ]

                predicted, _ = make_forecast(
                    train,
                    horizon,
                    method,
                    order
                )

                actual_all.extend(test.values)

                predicted_all.extend(predicted)

            metrics = evaluate_forecast(
                actual_all,
                predicted_all
            )

            results.append({
                "Метод": method,
                **metrics
            })

        except Exception as e:

            errors[method] = str(e)

    return pd.DataFrame(results), errors


# Формирование будущих дат
def future_dates(series, horizon):

    return pd.date_range(
        start=series.index[-1] + pd.Timedelta(days=1),
        periods=horizon,
        freq="D"
    )
