import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)


# ==========================================
# ДОСТУПНЫЕ ПОКАЗАТЕЛИ
# ==========================================

TARGETS = [
    "us_aqi",
    "european_aqi",
    "pm2_5",
    "pm10",
    "carbon_monoxide",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "ozone"
]

WEATHER = [
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "precipitation",
    "cloud_cover",
    "wind_speed_10m"
]

FEATURES = TARGETS + WEATHER + [
    "wind_sin",
    "wind_cos",
    "month"
]


# ==========================================
# СОЗДАНИЕ МОДЕЛЕЙ
# ==========================================

def create_models(
    k,
    max_depth,
    n_estimators,
    balanced,
    c_value=1.0
):

    weights = "balanced" if balanced else None

    return {

        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", KNeighborsClassifier(
                n_neighbors=k
            ))
        ]),

        "Decision Tree": DecisionTreeClassifier(
            max_depth=max_depth,
            class_weight=weights,
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            class_weight=weights,
            random_state=42,
            n_jobs=-1
        ),

        "Logistic Regression": Pipeline([

            ("scaler", StandardScaler()),

            ("classifier", LogisticRegression(
                C=c_value,
                class_weight=weights,
                max_iter=2000,
                random_state=42
            ))

        ])
    }


# ==========================================
# МЕТРИКИ КАЧЕСТВА
# ==========================================

def calculate_metrics(y_true, y_pred, scores):

    two_classes = len(np.unique(y_true)) == 2

    return {

        "Accuracy": accuracy_score(
            y_true, y_pred
        ),

        "Precision": precision_score(
            y_true, y_pred,
            zero_division=0
        ),

        "Recall": recall_score(
            y_true, y_pred,
            zero_division=0
        ),

        "F1-score": f1_score(
            y_true, y_pred,
            zero_division=0
        ),

        "ROC-AUC": (
            roc_auc_score(y_true, scores)
            if two_classes
            else np.nan
        ),

        "AP": (
            average_precision_score(y_true, scores)
            if two_classes
            else np.nan
        )
    }


# ==========================================
# ПОДБОР ПОРОГА КЛАССИФИКАЦИИ
# ==========================================

def select_threshold(
    y_true,
    scores,
    default=0.5
):

    if len(np.unique(y_true)) < 2:

        return float(default)

    candidates = np.round(
        np.arange(0.05, 1.0, 0.05),
        2
    )

    return float(
        max(
            candidates,

            key=lambda t: (
                f1_score(
                    y_true,
                    np.asarray(scores) >= t,
                    zero_division=0
                ),

                -abs(t - 0.5),

                t
            )
        )
    )


# ==========================================
# БАЗОВЫЕ МОДЕЛИ
# ==========================================

def baseline_predictions(sample):

    return {

        "Всегда класс 0": np.zeros(
            len(sample),
            dtype=int
        ),

        "Как сегодня": (
            sample["current_target"]
            > sample["target_threshold"]
        ).astype(int).to_numpy()

    }


def baseline_metrics(sample):

    return [

        {
            "Модель": name,

            "Порог": np.nan,

            **calculate_metrics(
                sample["target"],
                pred,
                pred
            )
        }

        for name, pred in
        baseline_predictions(sample).items()

    ]


# ==========================================
# ОБУЧЕНИЕ И ПРОВЕРКА МОДЕЛЕЙ
# ==========================================

def evaluate_models(
    data,
    features,
    models,
    test_size=0.2,
    threshold=0.5,
    auto_threshold=True
):

    # Проверка входных признаков
    if not features or not set(features).issubset(FEATURES):

        raise ValueError(
            "Выбраны некорректные входные признаки."
        )

    if not 0 < test_size < 1:

        raise ValueError(
            "Некорректный размер тестовой выборки."
        )

    if not 0 < threshold < 1:

        raise ValueError(
            "Порог классификации должен быть между 0 и 1."
        )

    data = (
        data.dropna(
            subset=features + ["target"]
        )
        .sort_values("time")
        .reset_index(drop=True)
    )

    n = len(data)

    # Разделение данных
    test_start = int(
        n * (1 - test_size)
    )

    val_start = int(
        test_start * 0.75
    )

    if not 0 < val_start < test_start < n:

        raise ValueError(
            "Недостаточно данных для обучения."
        )

    validation_boundary = data.iloc[
        val_start
    ]["time"]

    test_boundary = data.iloc[
        test_start
    ]["time"]

    # Обучающая выборка
    train = data.iloc[:val_start]

    # Исключение будущих целевых значений,
    # пересекающих границу валидации
    train = train[
        train["target_date"]
        < validation_boundary
    ]

    # Валидационная выборка
    validation = data.iloc[
        val_start:test_start
    ]

    validation = validation[
        validation["target_date"]
        < test_boundary
    ]

    # Тестовая выборка
    test = data.iloc[test_start:]

    # Данные для повторного обучения
    pretest = data.iloc[:test_start]

    pretest = pretest[
        pretest["target_date"]
        < test_boundary
    ]

    if train.empty or validation.empty or test.empty:

        raise ValueError(
            "После разделения осталось "
            "недостаточно наблюдений."
        )

    if train["target"].nunique() < 2:

        raise ValueError(
            "В обучающей выборке отсутствует один класс. "
            "Выберите другой целевой показатель "
            "или измените порог загрязнения."
        )

    if "KNN" in models:

        k = models["KNN"].get_params()[
            "classifier__n_neighbors"
        ]

        if k > len(train):

            raise ValueError(
                "Слишком большое количество соседей."
            )

    trained_models = {}

    predictions = {}

    validation_rows = []

    test_rows = []

    # Обучение всех выбранных моделей
    for name, model in models.items():

        model.fit(
            train[features],
            train["target"]
        )

        # Предсказания на валидации
        val_scores = model.predict_proba(
            validation[features]
        )[:, 1]

        # Выбор порога только по валидации
        chosen_threshold = (

            select_threshold(
                validation["target"],
                val_scores,
                threshold
            )

            if auto_threshold

            else float(threshold)

        )

        val_pred = (
            val_scores >= chosen_threshold
        ).astype(int)

        validation_rows.append({

            "Модель": name,

            "Порог": chosen_threshold,

            **calculate_metrics(
                validation["target"],
                val_pred,
                val_scores
            )

        })

        # Повторное обучение перед тестированием
        final_model = clone(model)

        final_model.fit(
            pretest[features],
            pretest["target"]
        )

        # Независимое тестирование
        scores = final_model.predict_proba(
            test[features]
        )[:, 1]

        pred = (
            scores >= chosen_threshold
        ).astype(int)

        test_rows.append({

            "Модель": name,

            "Порог": chosen_threshold,

            **calculate_metrics(
                test["target"],
                pred,
                scores
            )

        })

        trained_models[name] = final_model

        predictions[name] = {

            "predicted": pred,

            "probabilities": scores,

            "threshold": chosen_threshold

        }

    # Добавление базовых моделей
    validation_rows.extend(
        baseline_metrics(validation)
    )

    test_rows.extend(
        baseline_metrics(test)
    )

    for name, pred in baseline_predictions(test).items():

        predictions[name] = {

            "predicted": pred,

            "probabilities": pred.astype(float),

            "threshold": None

        }

    return (

        trained_models,

        predictions,

        pd.DataFrame(validation_rows),

        pd.DataFrame(test_rows),

        train,

        validation,

        test

    )


# ==========================================
# ОБУЧЕНИЕ КЛАССИФИКАТОРОВ
# ==========================================

def train_classifiers(
    data,
    features,
    k,
    max_depth,
    n_estimators,
    balanced,
    threshold=0.5,
    auto_threshold=True
):

    models = create_models(
        k,
        max_depth,
        n_estimators,
        balanced
    )

    return evaluate_models(
        data,
        features,
        models,
        test_size=0.2,
        threshold=threshold,
        auto_threshold=auto_threshold
    )