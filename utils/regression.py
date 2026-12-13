
import numpy as np

from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def train_regression(df, features, target, test_size):

    # Подготовка данных
    data = (
        df[["time"] + features + [target]]
        .dropna()
        .sort_values("time")
        .reset_index(drop=True)
    )

    # Разделение в хронологическом порядке
    split = int(len(data) * (1 - test_size))

    train = data.iloc[:split]
    test = data.iloc[split:]

    if len(train) <= len(features) or len(test) < 2:
        raise ValueError("Недостаточно данных для обучения")

    X_train = train[features]
    y_train = train[target]

    X_test = test[features]
    y_test = test[target]

    # Создание и обучение модели
    model = LinearRegression()

    model.fit(X_train, y_train)

    # Предсказание на тестовой выборке
    predictions = model.predict(X_test)

    # Оценка качества модели
    metrics = {
        "MAE": mean_absolute_error(
            y_test, predictions
        ),
        "MSE": mean_squared_error(
            y_test, predictions
        ),
        "RMSE": np.sqrt(
            mean_squared_error(y_test, predictions)
        ),
        "R2": r2_score(y_test, predictions)
    }

    # Базовая модель для сравнения
    baseline = np.full(
        len(y_test), y_train.mean()
    )

    metrics["Baseline_MAE"] = mean_absolute_error(
        y_test, baseline
    )

    # Результаты предсказания
    results = test[["time"]].copy()

    results["Наблюдаемое значение"] = y_test.values
    results["Предсказанное значение"] = predictions

    results["Остаток"] = (
        y_test.values - predictions
    )

    return model, metrics, results, train, test
