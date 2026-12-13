
import pandas as pd
import numpy as np

from sklearn.cluster import (
    KMeans,
    AgglomerativeClustering
)

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score


# Формирование среднесуточных данных
def prepare_clustering_data(df):

    daily = (
        df.set_index("time")
        .sort_index()
        .resample("D")
        .agg({
            "pm2_5": "mean",
            "pm10": "mean",
            "us_aqi": "mean",
            "carbon_monoxide": "mean",
            "nitrogen_dioxide": "mean",
            "sulphur_dioxide": "mean",
            "ozone": "mean",
            "temperature_2m": "mean",
            "relative_humidity_2m": "mean",
            "surface_pressure": "mean",
            "cloud_cover": "mean",
            "precipitation": "sum",
            "wind_speed_10m": "mean"
        })
        .reset_index()
    )

    return daily


# Создание модели
def create_model(method, k):

    if method == "K-Means":

        return KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

    elif method == "Иерархическая":

        return AgglomerativeClustering(
            n_clusters=k,
            linkage="ward"
        )

    else:

        raise ValueError("Неизвестный метод")


# Кластеризация
def train_clustering(data, features, k, method):

    data = data.replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna(
        subset=features
    ).copy()

    if len(data) <= k:

        raise ValueError(
            "Недостаточно наблюдений"
        )

    # Стандартизация признаков
    scaler = StandardScaler()

    X = scaler.fit_transform(
        data[features]
    )

    if len(np.unique(X, axis=0)) < k:

        raise ValueError(
            "Недостаточно различных наблюдений"
        )

    # Создание и обучение модели
    model = create_model(method, k)

    labels = model.fit_predict(X)

    if len(np.unique(labels)) < 2:

        raise ValueError(
            "Не удалось сформировать кластеры"
        )

    # Добавление номеров кластеров
    data["cluster"] = labels

    # Центры кластеров в исходных единицах
    centers = (
        data.groupby("cluster")[features]
        .mean()
        .reset_index()
    )

    # Коэффициент силуэта
    silhouette = silhouette_score(
        X,
        labels
    )

    # Сравнение количества кластеров
    evaluation = []

    max_k = min(
        8,
        len(data) - 1,
        len(np.unique(X, axis=0))
    )

    for number in range(2, max_k + 1):

        candidate = create_model(
            method,
            number
        )

        candidate_labels = candidate.fit_predict(X)

        if not (
            2 <= len(np.unique(candidate_labels))
            < len(X)
        ):
            continue

        result = {
            "Количество кластеров": number,

            "Silhouette": silhouette_score(
                X,
                candidate_labels
            )
        }

        # Метод локтя только для K-Means
        if method == "K-Means":

            result["Inertia"] = (
                candidate.inertia_
            )

        evaluation.append(result)

    evaluation_df = pd.DataFrame(
        evaluation
    )

    return (
        data,
        centers,
        silhouette,
        evaluation_df
    )
