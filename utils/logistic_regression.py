import numpy as np
import pandas as pd

from utils.classification import (
    TARGETS,
    WEATHER,
    create_models,
    evaluate_models
)


# ==========================================
# ПОДГОТОВКА ДАННЫХ
# ==========================================

def prepare_classification_data(
    df,
    target_indicator="us_aqi",
    pollution_threshold=100,
    aggregation="max",
    horizon=1
):

    # Проверка параметров
    if target_indicator not in TARGETS:

        raise ValueError(
            "Некорректная целевая переменная."
        )

    if aggregation not in ["mean", "max"]:

        raise ValueError(
            "Некорректный способ агрегации."
        )

    if horizon not in [1, 3, 7]:

        raise ValueError(
            "Некорректный горизонт прогнозирования."
        )

    if (
        not np.isfinite(pollution_threshold)
        or pollution_threshold < 0
    ):

        raise ValueError(
            "Некорректный порог загрязнения."
        )

    hourly = df.copy()

    hourly["time"] = pd.to_datetime(
        hourly["time"]
    )

    hourly = (
        hourly.set_index("time")
        .sort_index()
    )

    # Проверка временных интервалов
    if (
        hourly.empty
        or hourly.index.hasnans
        or hourly.index.has_duplicates
        or not hourly.index.equals(
            hourly.index.floor("h")
        )
    ):

        raise ValueError(
            "Некорректные почасовые наблюдения."
        )

    columns = TARGETS + WEATHER + [
        "wind_direction_10m"
    ]

    hourly = (
        hourly[columns]
        .apply(
            pd.to_numeric,
            errors="coerce"
        )
        .replace(
            [np.inf, -np.inf],
            np.nan
        )
    )

    # Направление ветра как циклический признак
    radians = np.deg2rad(
        hourly["wind_direction_10m"]
    )

    hourly["wind_sin"] = np.sin(radians)

    hourly["wind_cos"] = np.cos(radians)

    # ==========================================
    # ПРЕОБРАЗОВАНИЕ В СУТОЧНЫЕ ДАННЫЕ
    # ==========================================

    rules = {

        key: "mean"

        for key in TARGETS + WEATHER + [
            "wind_sin",
            "wind_cos"
        ]

    }

    rules.update({

        "us_aqi": "max",

        "european_aqi": "max",

        "precipitation": "sum"

    })

    # Агрегация выбранного Target
    rules[target_indicator] = aggregation

    daily = (
        hourly.resample("D")
        .agg(rules)
    )

    # Проверка полноты каждого дня
    full_days = (

        hourly.resample("D")
        .size()
        .eq(24)

        &

        hourly[columns]
        .resample("D")
        .count()
        .eq(24)
        .all(axis=1)

    )

    # Неполные дни не используются
    daily.loc[~full_days, :] = np.nan

    # Календарный признак
    daily["month"] = daily.index.month

    # Значение целевого показателя сегодня
    daily["current_target"] = daily[
        target_indicator
    ]

    # Будущее значение целевого показателя
    daily["next_value"] = daily[
        "current_target"
    ].shift(-horizon)

    # Дата прогнозируемого события
    daily["target_date"] = (

        daily.index

        + pd.Timedelta(
            days=horizon
        )

    )

    daily["target_threshold"] = float(
        pollution_threshold
    )

    # Совместимость со старой проверкой AQI
    if target_indicator == "us_aqi":

        daily["next_aqi"] = daily[
            "next_value"
        ]

    daily = daily.reset_index()

    # Последний полный день для нового прогноза
    latest = (
        daily.dropna(
            subset=list(rules)
        )
        .tail(1)
        .copy()
    )

    # Исключаем строки,
    # для которых будущее значение неизвестно
    data = daily.dropna(

        subset=[
            "current_target",
            "next_value"
        ]

    ).copy()

    # ==========================================
    # ФОРМИРОВАНИЕ TARGET
    # ==========================================

    data["target"] = (

        data["next_value"]
        > pollution_threshold

    ).astype(int)

    return data, latest


# ==========================================
# ЛОГИСТИЧЕСКАЯ РЕГРЕССИЯ
# ==========================================

def train_logistic_regression(
    data,
    features,
    test_size,
    c_value,
    balanced,
    threshold=0.5,
    auto_threshold=True
):

    model = create_models(

        k=5,

        max_depth=5,

        n_estimators=100,

        balanced=balanced,

        c_value=c_value

    )["Logistic Regression"]

    return evaluate_models(

        data,

        features,

        {
            "Logistic Regression": model
        },

        test_size=test_size,

        threshold=threshold,

        auto_threshold=auto_threshold

    )