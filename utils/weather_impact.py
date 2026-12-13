
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# Загрязняющие вещества
POLLUTION_FEATURES = [
    "pm2_5",
    "pm10",
    "carbon_monoxide",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "ozone"
]


# Погодные показатели
WEATHER_FEATURES = [
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "precipitation",
    "cloud_cover",
    "wind_speed_10m"
]


# Целевые показатели
WEATHER_TARGETS = [
    "temperature_2m",
    "cloud_cover",
    "precipitation"
]


# Подготовка почасовых данных
def prepare_hourly_data(df):

    columns = (
        ["time"]
        + POLLUTION_FEATURES
        + WEATHER_FEATURES
    )

    data = df[columns].copy()

    data["time"] = pd.to_datetime(
        data["time"]
    )

    if data["time"].duplicated().any():

        raise ValueError(
            "В датасете обнаружены повторяющиеся даты."
        )

    data = data.sort_values("time")

    data = data.set_index("time")

    # Восстановление регулярной почасовой шкалы
    data = data.asfreq("h")

    for column in data.columns:

        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    data = data.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return data


# Корреляционная матрица
def calculate_weather_correlation(
    data,
    method="pearson"
):

    columns = (
        POLLUTION_FEATURES
        + WEATHER_FEATURES
    )

    matrix = data[columns].corr(
        method=method
    )

    return matrix.loc[
        POLLUTION_FEATURES,
        WEATHER_FEATURES
    ]


# Лаговый корреляционный анализ
def calculate_lag_correlation(
    data,
    pollutant,
    weather,
    lags,
    method="pearson",
    use_change=False
):

    results = []

    for lag in lags:

        # Будущее значение погодного показателя
        future_weather = data[weather].shift(
            -lag
        )

        # Изменение погоды относительно текущего часа
        if use_change:

            future_weather = (
                future_weather - data[weather]
            )

        paired = pd.DataFrame({
            "pollution": data[pollutant],
            "weather": future_weather
        }).dropna()

        correlation = np.nan

        if (
            len(paired) >= 3
            and paired["pollution"].nunique() > 1
            and paired["weather"].nunique() > 1
        ):

            correlation = paired["pollution"].corr(
                paired["weather"],
                method=method
            )

        results.append({
            "Лаг (часы)": lag,
            "Корреляция": correlation,
            "Количество наблюдений": len(paired)
        })

    return pd.DataFrame(results)


# Расчёт метрик
def calculate_metrics(
    actual,
    predicted,
    model_name
):

    mse = mean_squared_error(
        actual,
        predicted
    )

    return {
        "Модель": model_name,

        "MAE": mean_absolute_error(
            actual,
            predicted
        ),

        "MSE": mse,

        "RMSE": np.sqrt(mse),

        "R²": (
            r2_score(actual, predicted)
            if actual.nunique() > 1
            else np.nan
        )
    }


# Ограничение прогнозов физическими границами
def limit_predictions(
    predictions,
    target
):

    if target == "cloud_cover":

        predictions = np.clip(
            predictions,
            0,
            100
        )

    elif target == "precipitation":

        predictions = np.maximum(
            predictions,
            0
        )

    return predictions


# Обучение и сравнение моделей
def train_weather_models(
    data,
    pollution_features,
    target,
    horizon=24,
    train_ratio=0.8
):

    if not pollution_features:

        raise ValueError(
            "Выберите хотя бы один загрязнитель."
        )

    if horizon < 1:

        raise ValueError(
            "Горизонт должен быть не меньше часа."
        )

    if len(data) < 100:

        raise ValueError(
            "Недостаточно данных для анализа."
        )

    model_data = data.copy()

    # Календарные признаки
    hour = model_data.index.hour

    day = model_data.index.dayofyear

    model_data["hour_sin"] = np.sin(
        2 * np.pi * hour / 24
    )

    model_data["hour_cos"] = np.cos(
        2 * np.pi * hour / 24
    )

    model_data["year_sin"] = np.sin(
        2 * np.pi * day / 365.25
    )

    model_data["year_cos"] = np.cos(
        2 * np.pi * day / 365.25
    )

    calendar_features = [
        "hour_sin",
        "hour_cos",
        "year_sin",
        "year_cos"
    ]

    # Модель без загрязнения
    baseline_features = (
        WEATHER_FEATURES
        + calendar_features
    )

    # Модель с загрязнением
    combined_features = (
        baseline_features
        + pollution_features
    )

    # Целевая переменная — будущая погода
    model_data["target_future"] = (
        model_data[target].shift(-horizon)
    )

    model_data["target_time"] = (
        model_data.index
        + pd.to_timedelta(horizon, unit="h")
    )

    # Граница обучающей и тестовой выборки
    split_index = int(
        len(model_data) * train_ratio
    )

    split_time = model_data.index[
        split_index
    ]

    # Все модели проверяются на одинаковых данных
    model_data = model_data.dropna(
        subset=combined_features
        + ["target_future"]
    )

    # Исключение пересечения прогнозов
    # обучения с тестовым периодом
    train = model_data[
        model_data["target_time"] < split_time
    ]

    test = model_data[
        model_data.index >= split_time
    ]

    if len(train) < 50 or len(test) < 10:

        raise ValueError(
            "Недостаточно данных для обучения "
            "или тестирования."
        )

    y_train = train["target_future"]

    y_test = test["target_future"]

    # Модель 1 — наивный прогноз
    naive_predictions = limit_predictions(
        test[target].to_numpy(),
        target
    )

    # Модель 2 — только загрязнение
    pollution_model = LinearRegression()

    pollution_model.fit(
        train[pollution_features],
        y_train
    )

    pollution_predictions = limit_predictions(
        pollution_model.predict(
            test[pollution_features]
        ),
        target
    )

    # Модель 3 — погода без загрязнения
    baseline_model = LinearRegression()

    baseline_model.fit(
        train[baseline_features],
        y_train
    )

    baseline_predictions = limit_predictions(
        baseline_model.predict(
            test[baseline_features]
        ),
        target
    )

    # Модель 4 — погода и загрязнение
    combined_model = LinearRegression()

    combined_model.fit(
        train[combined_features],
        y_train
    )

    combined_predictions = limit_predictions(
        combined_model.predict(
            test[combined_features]
        ),
        target
    )

    # Сравнение метрик
    metrics = pd.DataFrame([

        calculate_metrics(
            y_test,
            naive_predictions,
            "Наивный прогноз"
        ),

        calculate_metrics(
            y_test,
            pollution_predictions,
            "Только загрязнение"
        ),

        calculate_metrics(
            y_test,
            baseline_predictions,
            "Без загрязнения"
        ),

        calculate_metrics(
            y_test,
            combined_predictions,
            "С загрязнением"
        )

    ])

    # Таблица предсказаний
    results = pd.DataFrame({

        "Дата прогноза": test[
            "target_time"
        ].to_numpy(),

        "Фактическое значение": y_test.to_numpy(),

        "Наивный прогноз": naive_predictions,

        "Только загрязнение": pollution_predictions,

        "Без загрязнения": baseline_predictions,

        "С загрязнением": combined_predictions

    })

    # Коэффициенты загрязнителей
    all_coefficients = pd.Series(
        combined_model.coef_,
        index=combined_features
    )

    coefficients = pd.DataFrame({

        "Показатель": pollution_features,

        "Коэффициент": all_coefficients[
            pollution_features
        ].to_numpy()

    })

    return (
        metrics,
        results,
        coefficients,
        train,
        test
    )
