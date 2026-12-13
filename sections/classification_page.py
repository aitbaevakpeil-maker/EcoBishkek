import streamlit as st
import pandas as pd
import numpy as np

import plotly.express as px
import plotly.graph_objects as go

from sklearn.base import clone

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score
)

from utils.labels import INDICATOR_NAMES

from utils.data_loader import load_data

from utils.classification import (
    TARGETS,
    FEATURES,
    train_classifiers
)

from utils.logistic_regression import (
    prepare_classification_data,
    train_logistic_regression
)


# ==========================================
# НАЗВАНИЯ МОДЕЛЕЙ И ЦВЕТА
# ==========================================

COLORS = {

    "KNN": "#3478D3",

    "Decision Tree": "#E85D04",

    "Random Forest": "#16836B",

    "Logistic Regression": "#9670C9",

    "Всегда класс 0": "#999999",

    "Как сегодня": "#704214"

}


# Примерные пороги для экспериментов.
# Не являются универсальными нормативами.
DEFAULT_THRESHOLDS = {

    "us_aqi": 100.0,

    "european_aqi": 60.0,

    "pm2_5": 15.0,

    "pm10": 45.0,

    "carbon_monoxide": 400.0,

    "nitrogen_dioxide": 10.0,

    "sulphur_dioxide": 10.0,

    "ozone": 100.0

}


DEFAULT_FEATURES = [

    "pm2_5",

    "pm10",

    "us_aqi",

    "temperature_2m",

    "relative_humidity_2m",

    "precipitation",

    "surface_pressure",

    "cloud_cover",

    "wind_speed_10m",

    "month"

]


# ==========================================
# КЭШИРОВАНИЕ ОБУЧЕНИЯ
# ==========================================

@st.cache_resource
def get_results(data, settings):

    if settings["logistic_only"]:

        return train_logistic_regression(

            data,

            settings["features"],

            settings["test_size"],

            settings["c_value"],

            settings["balanced"],

            settings["threshold"],

            settings["auto_threshold"]

        )

    return train_classifiers(

        data,

        settings["features"],

        settings["k"],

        settings["max_depth"],

        settings["n_estimators"],

        settings["balanced"],

        settings["threshold"],

        settings["auto_threshold"]

    )


# ==========================================
# ОБЩИЙ ИНТЕРФЕЙС
# ==========================================

def render_classification(logistic_only=False):

    prefix = (
        "logistic"
        if logistic_only
        else "classification"
    )

    if logistic_only:

        st.title("🤖 Логистическая регрессия")

    else:

        st.title("🧠 Классификация качества воздуха")

    st.write(
        "Прогнозирование превышения заданного "
        "порога загрязнения воздуха "
        "с использованием машинного обучения."
    )

    df = load_data()

    st.divider()

    # ==========================================
    # ВЫБОР TARGET
    # ==========================================

    st.header("Выбор целевой переменной")

    target_indicator = st.selectbox(

        "Целевая переменная — Target (Y)",

        options=TARGETS,

        format_func=lambda x: INDICATOR_NAMES[x],

        key=f"{prefix}_target"

    )

    target_name = INDICATOR_NAMES[
        target_indicator
    ]

    col1, col2, col3 = st.columns(3)

    with col1:

        aggregation = st.selectbox(

            "Агрегация целевого показателя",

            options=["mean", "max"],

            format_func=lambda x: {

                "mean": "Среднесуточное значение",

                "max": "Максимальное за сутки"

            }[x],

            index=(
                1
                if target_indicator in [
                    "us_aqi",
                    "european_aqi"
                ]
                else 0
            ),

            key=f"{prefix}_aggregation_{target_indicator}"

        )

    with col2:

        pollution_threshold = st.number_input(

            "Порог целевого показателя",

            min_value=0.0,

            value=DEFAULT_THRESHOLDS[
                target_indicator
            ],

            step=1.0,

            key=(
                f"{prefix}_pollution_threshold_"
                f"{target_indicator}_{aggregation}"
            )

        )

    with col3:

        horizon = st.selectbox(

            "Горизонт прогнозирования",

            options=[1, 3, 7],

            format_func=lambda x: f"{x} дн.",

            key=f"{prefix}_horizon"

        )

    aggregation_name = (

        "Среднесуточное значение"

        if aggregation == "mean"

        else "Максимальное значение за сутки"

    )

    unit = (

        "ед. AQI"

        if target_indicator in [
            "us_aqi",
            "european_aqi"
        ]

        else "мкг/м³"

    )

    st.info(

        f"**Задача модели:** определить, превысит ли "
        f"показатель «{target_name}» порог "
        f"{pollution_threshold:g} {unit} "
        f"через {horizon} дн.\n\n"

        f"**Агрегация:** {aggregation_name}."

    )

    st.caption(
        "Пороги по умолчанию предназначены для "
        "экспериментов. Их необходимо выбирать "
        "с учётом показателя, единиц измерения "
        "и периода усреднения."
    )

    # Подготовка данных
    try:

        data, latest = prepare_classification_data(

            df,

            target_indicator,

            pollution_threshold,

            aggregation,

            horizon

        )

    except ValueError as e:

        st.error(str(e))

        st.stop()

    if data.empty or latest.empty:

        st.warning(
            "Недостаточно полных наблюдений."
        )

        st.stop()

    st.divider()

    # ==========================================
    # ЦЕЛЕВАЯ ПЕРЕМЕННАЯ
    # ==========================================

    st.header("Формирование классов")

    class_names = [

        "0 — Без превышения",

        "1 — Повышенное загрязнение"

    ]

    st.markdown(

        f"**Класс 0:** значение показателя "
        f"≤ {pollution_threshold:g} {unit}.\n\n"

        f"**Класс 1:** значение показателя "
        f"> {pollution_threshold:g} {unit}."

    )

    st.latex(

        r"Y_t="

        r"\begin{cases}"

        r"1,&Z_{t+h}>L\\"

        r"0,&Z_{t+h}\leq L"

        r"\end{cases}"

    )

    st.caption(

        "Z — исследуемый показатель; "
        "h — горизонт прогнозирования; "
        "L — выбранный порог."

    )

    counts = (

        data["target"]

        .value_counts()

        .reindex(
            [0, 1],
            fill_value=0
        )

    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Всего наблюдений",
        len(data)
    )

    col2.metric(
        "Класс 0",
        int(counts[0])
    )

    col3.metric(
        "Класс 1",
        int(counts[1])
    )

    col4.metric(

        "Доля класса 1",

        f"{counts[1] / len(data) * 100:.2f}%"

    )

    distribution = pd.DataFrame({

        "Класс": class_names,

        "Количество дней": [
            counts[0],
            counts[1]
        ]

    })

    fig_distribution = px.bar(

        distribution,

        x="Класс",

        y="Количество дней",

        color="Класс",

        text_auto=True,

        color_discrete_sequence=[
            "#16836B",
            "#E85D04"
        ],

        title="Распределение целевой переменной"

    )

    st.plotly_chart(
        fig_distribution,
        width="stretch"
    )

    if min(counts) == 0:

        st.error(
            "При выбранном пороге существует "
            "только один класс. Для бинарной "
            "классификации необходимо наличие "
            "обоих классов."
        )

        st.stop()

    elif min(counts) / len(data) < 0.1:

        st.warning(
            "Обнаружен сильный дисбаланс классов. "
            "Необходимо учитывать Recall, "
            "F1-score и Average Precision."
        )

    st.caption(
        "При увеличении горизонта прогнозирования "
        "последние наблюдения исключаются из "
        "размеченного датасета, поскольку их "
        "будущие значения неизвестны."
    )

    st.divider()

    # ==========================================
    # ВЫБОР FEATURES
    # ==========================================

    st.header("Выбор входных признаков")

    feature_names = {

        key: INDICATOR_NAMES.get(
            key,
            key
        )

        for key in FEATURES

    }

    for key in TARGETS:

        if key in [
            "us_aqi",
            "european_aqi"
        ]:

            feature_names[key] = (
                "Максимальный за сутки — "
                + INDICATOR_NAMES[key]
            )

        else:

            feature_names[key] = (
                "Среднесуточное значение — "
                + INDICATOR_NAMES[key]
            )

    feature_names[target_indicator] = (

        f"{aggregation_name} — "

        f"{target_name}"

    )

    feature_names.update({

        "precipitation": "Осадки за сутки (мм)",

        "wind_sin": "Синус направления ветра",

        "wind_cos": "Косинус направления ветра",

        "month": "Месяц"

    })

    features = st.multiselect(

        "Входные признаки — Features (X)",

        options=FEATURES,

        default=DEFAULT_FEATURES,

        format_func=lambda x: feature_names[x],

        key=f"{prefix}_features"

    )

    st.caption(
        "В качестве входных признаков используются "
        "показатели текущих суток. "
        "Будущие значения целевой переменной "
        "не передаются модели."
    )

    if target_indicator in features:

        st.info(
            "Выбранный целевой показатель также "
            "используется как входной признак. "
            "Это допустимо, поскольку X содержит "
            "текущее значение, а Y описывает "
            "будущее событие."
        )

    if not features:

        st.warning(
            "Выберите хотя бы один входной признак."
        )

        st.stop()

    st.subheader("Первые наблюдения обучаемого датасета")

    preview = data[

        ["time"]

        + features

        + [
            "target_date",
            "next_value",
            "target"
        ]

    ].copy()

    preview = preview.rename(

        columns={

            **feature_names,

            "time": "Дата входных данных",

            "target_date": "Дата прогноза",

            "next_value": "Будущее значение Y",

            "target": "Целевой класс"

        }

    )

    st.dataframe(

        preview.head(10).round(3),

        width="stretch",

        hide_index=True

    )

    st.caption(
        "Будущее значение Y и целевой класс "
        "показаны для объяснения формирования "
        "датасета. Они не входят в признаки X."
    )

    st.divider()

    # ==========================================
    # НАСТРОЙКИ ОБУЧЕНИЯ
    # ==========================================

    st.header("Настройки моделей")

    k = 5

    max_depth = 5

    n_estimators = 100

    test_size = 0.2

    c_value = 1.0

    if logistic_only:

        col1, col2 = st.columns(2)

        with col1:

            test_percent = st.slider(

                "Размер тестовой выборки (%)",

                min_value=15,

                max_value=40,

                value=20,

                step=5,

                key=f"{prefix}_test_percent"

            )

            test_size = test_percent / 100

        with col2:

            c_value = st.select_slider(

                "Параметр регуляризации C",

                options=[
                    0.01,
                    0.1,
                    1.0,
                    10.0,
                    100.0
                ],

                value=1.0,

                key=f"{prefix}_c"

            )

        st.caption(
            "Чем меньше C, тем сильнее регуляризация."
        )

    else:

        col1, col2, col3 = st.columns(3)

        with col1:

            k = st.slider(

                "KNN — количество соседей",

                min_value=1,

                max_value=25,

                value=5,

                step=2,

                key=f"{prefix}_k"

            )

        with col2:

            max_depth = st.slider(

                "Максимальная глубина дерева",

                min_value=2,

                max_value=20,

                value=5,

                key=f"{prefix}_depth"

            )

        with col3:

            n_estimators = st.select_slider(

                "Количество деревьев Random Forest",

                options=[
                    50,
                    100,
                    150,
                    200
                ],

                value=100,

                key=f"{prefix}_trees"

            )

    auto_threshold = st.checkbox(

        "Автоматический подбор порога классификации",

        value=True,

        key=f"{prefix}_auto_threshold"

    )

    threshold = st.slider(

        "Порог решения модели",

        min_value=0.05,

        max_value=0.95,

        value=0.5,

        step=0.05,

        disabled=auto_threshold,

        key=f"{prefix}_model_threshold"

    )

    balanced = st.checkbox(

        "Учитывать дисбаланс классов",

        value=True,

        key=f"{prefix}_balanced"

    )

    st.caption(
        "Порог загрязнения используется "
        "для формирования классов. "
        "Порог решения модели определяет, "
        "при какой оценке модель выбирает класс 1. "
        "Это два разных параметра."
    )

    if not logistic_only:

        st.caption(
            "Балансировка применяется к "
            "Decision Tree, Random Forest "
            "и Logistic Regression."
        )

    settings = {

        "target_indicator": target_indicator,

        "pollution_threshold": pollution_threshold,

        "aggregation": aggregation,

        "horizon": horizon,

        "features": features,

        "k": k,

        "max_depth": max_depth,

        "n_estimators": n_estimators,

        "test_size": test_size,

        "c_value": c_value,

        "balanced": balanced,

        "threshold": threshold,

        "auto_threshold": auto_threshold,

        "logistic_only": logistic_only

    }

    settings_key = f"{prefix}_trained_settings"

    if st.button(

        "🚀 Обучить модель"
        if logistic_only
        else "🚀 Обучить модели",

        key=f"{prefix}_train_button",

        type="primary"

    ):

        st.session_state[
            settings_key
        ] = settings.copy()

    if st.session_state.get(settings_key) != settings:

        st.info(
            "Для выбранных параметров "
            "нажмите кнопку обучения."
        )

        st.stop()

    # ==========================================
    # ОБУЧЕНИЕ
    # ==========================================

    try:

        with st.spinner("Обучение моделей..."):

            (

                models,

                predictions,

                validation_metrics,

                test_metrics,

                train,

                validation,

                test

            ) = get_results(

                data,

                settings

            )

    except ValueError as e:

        st.error(str(e))

        st.stop()

    st.success(
        "Обучение успешно завершено."
    )

    st.divider()

    # ==========================================
    # РАЗДЕЛЕНИЕ ДАННЫХ
    # ==========================================

    st.header("Разделение набора данных")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Обучающая выборка",
        len(train)
    )

    col2.metric(
        "Валидационная выборка",
        len(validation)
    )

    col3.metric(
        "Тестовая выборка",
        len(test)
    )

    split_table = pd.DataFrame([

        {

            "Выборка": name,

            "Начало": sample["time"].min(),

            "Конец": sample["time"].max(),

            "Последняя дата Y":
                sample["target_date"].max(),

            "Наблюдения": len(sample),

            "Класс 0":
                int((sample["target"] == 0).sum()),

            "Класс 1":
                int((sample["target"] == 1).sum())

        }

        for name, sample in [

            ("Обучение", train),

            ("Валидация", validation),

            ("Тестирование", test)

        ]

    ])

    st.dataframe(

        split_table,

        width="stretch",

        hide_index=True

    )

    st.info(
        "Данные разделяются хронологически. "
        "На границах выборок исключаются записи, "
        "будущие целевые значения которых "
        "пересекают следующий период."
    )

    if validation["target"].sum() < 10:

        st.warning(
            "В валидационной выборке менее "
            "10 положительных событий. "
            "Выбор порога может быть нестабильным."
        )

    st.divider()

    # ==========================================
    # ВАЛИДАЦИЯ
    # ==========================================

    st.header("Результаты на валидации")

    validation_table = (
        validation_metrics
        .sort_values(
            "F1-score",
            ascending=False
        )
    )

    st.dataframe(

        validation_table.round(4),

        width="stretch",

        hide_index=True

    )

    model_names = list(
        models.keys()
    )

    if validation["target"].nunique() == 2:

        best_model = validation_table[

            validation_table["Модель"]
            .isin(model_names)

        ].iloc[0]["Модель"]

        st.success(

            f"Лучший обучаемый алгоритм "
            f"по F1 на валидации: {best_model}."

        )

        best_overall = validation_table.iloc[0]

        if best_overall["Модель"] not in model_names:

            st.warning(

                f"Простое правило "
                f"«{best_overall['Модель']}» "
                f"показало результат не хуже "
                f"обучаемых моделей на валидации."

            )

    else:

        best_model = model_names[0]

        st.warning(
            "На валидации отсутствует один класс. "
            "Надёжно выбрать лучшую модель "
            "или автоматически подобрать порог "
            "невозможно."
        )

    st.caption(
        "После выбора порога модель переобучается "
        "на доступных данных до начала тестового "
        "периода. Порог остаётся фиксированным, "
        "хотя распределение оценок после "
        "переобучения может измениться."
    )

    st.divider()

    # ==========================================
    # ТЕСТИРОВАНИЕ
    # ==========================================

    st.header("Оценка качества моделей")

    st.dataframe(

        test_metrics.round(4),

        width="stretch",

        hide_index=True

    )

    metric_name = st.selectbox(

        "Метрика сравнения",

        options=[

            "Accuracy",

            "Precision",

            "Recall",

            "F1-score",

            "ROC-AUC",

            "AP"

        ],

        index=3,

        key=f"{prefix}_metric"

    )

    fig_metrics = px.bar(

        test_metrics,

        x="Модель",

        y=metric_name,

        color="Модель",

        color_discrete_map=COLORS,

        text_auto=".3f",

        title=f"Сравнение по метрике {metric_name}"

    )

    fig_metrics.update_layout(
        yaxis_range=[0, 1.1]
    )

    st.plotly_chart(
        fig_metrics,
        width="stretch"
    )

    st.caption(
        "AP — Average Precision. "
        "Базовая модель «Как сегодня» "
        "предполагает, что текущее превышение "
        "порога сохранится через выбранный "
        "горизонт прогнозирования."
    )

    if test["target"].nunique() < 2:

        st.warning(
            "В тестовой выборке присутствует "
            "только один класс. "
            "ROC-AUC и AP не рассчитываются."
        )

    st.download_button(

        "📥 Скачать сравнение моделей",

        data=test_metrics.to_csv(
            index=False
        ).encode("utf-8-sig"),

        file_name=f"{prefix}_comparison.csv",

        mime="text/csv",

        key=f"{prefix}_download_metrics"

    )

    st.divider()

    # ==========================================
    # ПОДРОБНЫЙ АНАЛИЗ
    # ==========================================

    st.header("Подробный анализ модели")

    all_names = list(
        predictions.keys()
    )

    selected_model = st.selectbox(

        "Выберите модель",

        options=all_names,

        index=all_names.index(
            best_model
        ),

        key=f"{prefix}_selected_model"

    )

    result = predictions[
        selected_model
    ]

    y_test = test["target"]

    y_pred = result["predicted"]

    probabilities = result[
        "probabilities"
    ]

    selected_metrics = test_metrics[

        test_metrics["Модель"]
        == selected_model

    ].iloc[0]

    metric_columns = st.columns(3)

    for i, name in enumerate([

        "Accuracy",

        "Precision",

        "Recall",

        "F1-score",

        "ROC-AUC",

        "AP"

    ]):

        value = selected_metrics[name]

        metric_columns[i % 3].metric(

            name,

            f"{value:.4f}"

            if pd.notna(value)

            else "Недоступно"

        )

    if result["threshold"] is not None:

        st.write(

            f"**Порог решения модели:** "
            f"{result['threshold']:.2f}"

        )

    st.divider()

    # ==========================================
    # МАТРИЦА ОШИБОК
    # ==========================================

    st.header("Матрица ошибок")

    cm = confusion_matrix(

        y_test,

        y_pred,

        labels=[0, 1]

    )

    fig_cm = px.imshow(

        cm,

        x=[
            "Прогноз 0",
            "Прогноз 1"
        ],

        y=[
            "Истинный 0",
            "Истинный 1"
        ],

        text_auto=True,

        color_continuous_scale="Greens",

        aspect="auto",

        title=f"Confusion Matrix — {selected_model}"

    )

    fig_cm.update_layout(

        xaxis_title="Предсказанный класс",

        yaxis_title="Истинный класс",

        height=450

    )

    st.plotly_chart(
        fig_cm,
        width="stretch"
    )

    tn, fp, fn, tp = cm.ravel()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("TN", int(tn))

    col2.metric("FP", int(fp))

    col3.metric("FN", int(fn))

    col4.metric("TP", int(tp))

    st.write(

        f"Модель обнаружила **{tp}** случаев "
        f"превышения порога, пропустила **{fn}** "
        f"и выдала **{fp}** ложных предупреждений."

    )

    st.divider()

    # ==========================================
    # ОТЧЁТ О КЛАССИФИКАЦИИ
    # ==========================================

    st.header("Отчёт о классификации")

    report = classification_report(

        y_test,

        y_pred,

        labels=[0, 1],

        target_names=class_names,

        output_dict=True,

        zero_division=0

    )

    report_df = pd.DataFrame({

        name: values

        for name, values in report.items()

        if isinstance(values, dict)

    }).T

    st.dataframe(

        report_df.round(4),

        width="stretch"

    )

    st.divider()

    # ==========================================
    # ROC-КРИВЫЕ
    # ==========================================

    st.header("ROC-анализ")

    if y_test.nunique() == 2:

        fig_roc = go.Figure()

        for name, pred in predictions.items():

            fpr, tpr, _ = roc_curve(

                y_test,

                pred["probabilities"]

            )

            roc_auc = auc(
                fpr,
                tpr
            )

            fig_roc.add_trace(

                go.Scatter(

                    x=fpr,

                    y=tpr,

                    mode="lines",

                    name=(
                        f"{name} "
                        f"(AUC={roc_auc:.3f})"
                    ),

                    line=dict(
                        color=COLORS[name],
                        width=3
                    )

                )

            )

        fig_roc.add_trace(

            go.Scatter(

                x=[0, 1],

                y=[0, 1],

                mode="lines",

                name="Случайный классификатор",

                line=dict(
                    color="gray",
                    dash="dash"
                )

            )

        )

        fig_roc.update_layout(

            xaxis_title="False Positive Rate",

            yaxis_title="True Positive Rate",

            xaxis_range=[0, 1],

            yaxis_range=[0, 1.05],

            height=500

        )

        st.plotly_chart(
            fig_roc,
            width="stretch"
        )

    else:

        st.warning(
            "Для ROC-анализа нужны оба класса."
        )

    st.divider()

    # ==========================================
    # PRECISION–RECALL
    # ==========================================

    st.header("Кривые Precision–Recall")

    if y_test.nunique() == 2:

        fig_pr = go.Figure()

        for name, pred in predictions.items():

            precision, recall, _ = (

                precision_recall_curve(

                    y_test,

                    pred["probabilities"]

                )

            )

            ap = average_precision_score(

                y_test,

                pred["probabilities"]

            )

            fig_pr.add_trace(

                go.Scatter(

                    x=recall,

                    y=precision,

                    mode="lines",

                    name=f"{name} (AP={ap:.3f})",

                    line=dict(
                        color=COLORS[name],
                        width=2
                    )

                )

            )

        fig_pr.add_hline(

            y=float(y_test.mean()),

            line_dash="dash",

            annotation_text="Доля класса 1"

        )

        fig_pr.update_layout(

            xaxis_title="Recall",

            yaxis_title="Precision",

            xaxis_range=[0, 1],

            yaxis_range=[0, 1.05],

            height=500

        )

        st.plotly_chart(
            fig_pr,
            width="stretch"
        )

    else:

        st.warning(
            "Для полноценной оценки "
            "Precision–Recall нужны оба класса."
        )

    st.caption(
        "Average Precision характеризует "
        "качество ранжирования положительных "
        "наблюдений. Особенно полезна при "
        "несбалансированных классах."
    )

    st.divider()

    # ==========================================
    # ВАЖНОСТЬ ПРИЗНАКОВ
    # ==========================================

    if selected_model in [

        "Decision Tree",

        "Random Forest"

    ]:

        st.header("Важность признаков")

        model = models[selected_model]

        importance = pd.DataFrame({

            "Признак": [

                feature_names[f]

                for f in features

            ],

            "Важность":
                model.feature_importances_

        }).sort_values(

            "Важность",

            ascending=True

        )

        fig_importance = px.bar(

            importance,

            x="Важность",

            y="Признак",

            orientation="h",

            color_discrete_sequence=[
                "#16836B"
            ]

        )

        st.plotly_chart(

            fig_importance,

            width="stretch"

        )

        st.caption(
            "Важность признаков не доказывает "
            "причинно-следственное влияние."
        )

    # ==========================================
    # КОЭФФИЦИЕНТЫ ЛОГИСТИЧЕСКОЙ РЕГРЕССИИ
    # ==========================================

    if selected_model == "Logistic Regression":

        st.header("Коэффициенты модели")

        classifier = models[

            selected_model

        ].named_steps["classifier"]

        coefficients = pd.DataFrame({

            "Признак": [

                feature_names[f]

                for f in features

            ],

            "Коэффициент": classifier.coef_[0]

        })

        st.dataframe(

            coefficients.round(4),

            width="stretch",

            hide_index=True

        )

        fig_coef = px.bar(

            coefficients,

            x="Коэффициент",

            y="Признак",

            orientation="h",

            color="Коэффициент",

            color_continuous_scale="RdBu_r",

            color_continuous_midpoint=0,

            title="Коэффициенты стандартизированных признаков"

        )

        st.plotly_chart(
            fig_coef,
            width="stretch"
        )

        st.caption(
            "Положительный коэффициент увеличивает "
            "логарифм шансов класса 1 при прочих "
            "равных признаках, отрицательный — уменьшает."
        )

    st.divider()

    # ==========================================
    # РЕЗУЛЬТАТЫ ПРОГНОЗИРОВАНИЯ
    # ==========================================

    st.header("Результаты предсказаний")

    results = pd.DataFrame({

        "Дата входных данных":
            test["time"].values,

        "Дата прогноза":
            test["target_date"].values,

        "Фактическое значение показателя":
            test["next_value"].values,

        "Истинный класс":
            y_test.values,

        "Предсказанный класс":
            y_pred,

        "Оценка класса 1":
            probabilities

    })

    results["Результат"] = np.where(

        results["Истинный класс"]
        == results["Предсказанный класс"],

        "Верно",

        "Ошибка"

    )

    st.dataframe(

        results.round(4),

        width="stretch",

        hide_index=True

    )

    st.download_button(

        "📥 Скачать результаты",

        data=results.to_csv(
            index=False
        ).encode("utf-8-sig"),

        file_name=f"{prefix}_results.csv",

        mime="text/csv",

        key=f"{prefix}_download_results"

    )

    st.divider()

    # ==========================================
    # ИНТЕРАКТИВНОЕ ПРЕДСКАЗАНИЕ
    # ==========================================

    st.header("Интерактивное предсказание")

    st.write(

        f"Введите текущие показатели, "
        f"чтобы оценить класс загрязнения "
        f"через {horizon} дн."

    )

    prediction_model = st.selectbox(

        "Алгоритм для нового прогноза",

        options=model_names,

        index=model_names.index(
            best_model
        ),

        key=f"{prefix}_prediction_model"

    )

    st.caption(

        "Начальные значения взяты из "
        "последнего полного дня датасета: "

        f"{latest['time'].iloc[0]:%d.%m.%Y}."

    )

    with st.form(

        f"{prefix}_prediction_form"

    ):

        scenario_date = st.date_input(

            "Дата входных показателей",

            value=latest[
                "time"
            ].iloc[0].date(),

            key=f"{prefix}_scenario_date"

        )

        inputs = {}

        for feature in features:

            if feature == "month":

                inputs[feature] = (
                    scenario_date.month
                )

                continue

            kwargs = {

                "label": feature_names[feature],

                "value": float(
                    latest[feature].iloc[0]
                ),

                "step": 0.1,

                "key": (
                    f"{prefix}_input_"
                    f"{target_indicator}_"
                    f"{aggregation}_{feature}"
                )

            }

            if feature in [

                "relative_humidity_2m",

                "cloud_cover"

            ]:

                kwargs["min_value"] = 0.0

                kwargs["max_value"] = 100.0

            elif feature in [

                "wind_sin",

                "wind_cos"

            ]:

                kwargs["min_value"] = -1.0

                kwargs["max_value"] = 1.0

            elif feature != "temperature_2m":

                kwargs["min_value"] = 0.0

            inputs[feature] = st.number_input(
                **kwargs
            )

        submitted = st.form_submit_button(
            "Определить класс"
        )

    if submitted:

        new_data = pd.DataFrame(

            [inputs],

            columns=features

        )

        # Новый прогноз строится на отдельной модели
        full_data = data.dropna(

            subset=features + [
                "target"
            ]

        )

        # Не используем данные, которые ещё
        # не были известны на дату сценария
        full_data = full_data[

            full_data["target_date"]

            <= pd.Timestamp(scenario_date)

        ]

        if full_data["target"].nunique() < 2:

            st.error(
                "На выбранную дату недостаточно "
                "исторических данных обоих классов."
            )

            st.stop()

        live_model = clone(

            models[prediction_model]

        )

        if prediction_model == "KNN":

            neighbors = live_model.get_params()[

                "classifier__n_neighbors"

            ]

            if neighbors > len(full_data):

                st.error(
                    "Недостаточно исторических "
                    "наблюдений для KNN."
                )

                st.stop()

        live_model.fit(

            full_data[features],

            full_data["target"]

        )

        score = live_model.predict_proba(

            new_data

        )[0][1]

        chosen_threshold = predictions[

            prediction_model

        ]["threshold"]

        predicted_class = int(

            score >= chosen_threshold

        )

        forecast_date = (

            pd.Timestamp(scenario_date)

            + pd.Timedelta(days=horizon)

        )

        col1, col2, col3 = st.columns(3)

        col1.metric(

            "Дата прогноза",

            forecast_date.strftime(
                "%d.%m.%Y"
            )

        )

        col2.metric(

            "Предсказанный класс",

            predicted_class

        )

        col3.metric(

            "Оценка класса 1",

            f"{score * 100:.2f}%"

        )

        if predicted_class == 1:

            st.warning(

                f"Модель предсказывает превышение "
                f"порога {pollution_threshold:g} "
                f"{unit} для показателя "
                f"«{target_name}»."

            )

        else:

            st.success(

                f"Модель не предсказывает "
                f"превышение выбранного порога "
                f"для показателя «{target_name}»."

            )

        st.caption(

            f"Модель обучена на "
            f"{len(full_data)} известных наблюдениях. "
            "Оценки класса 1 не проходили "
            "калибровку вероятностей."

        )

        if scenario_date < latest[
            "time"
        ].iloc[0].date():

            st.warning(
                "Выбран исторический сценарий. "
                "Порог и настройки модели могли "
                "быть подобраны на более поздних "
                "данных, поэтому результат нельзя "
                "считать независимой исторической "
                "проверкой."
            )

        # История интерактивных предсказаний
        history_key = f"{prefix}_history"

        if history_key not in st.session_state:

            st.session_state[
                history_key
            ] = []

        st.session_state[
            history_key
        ].append({

            "Модель": prediction_model,

            "Дата входных данных":
                scenario_date,

            "Дата прогноза":
                forecast_date.date(),

            "Target": target_name,

            "Агрегация": aggregation_name,

            "Порог загрязнения":
                pollution_threshold,

            "Горизонт": horizon,

            "Класс": predicted_class,

            "Оценка класса 1":
                round(float(score), 4)

        })

    st.divider()

    # ==========================================
    # ИСТОРИЯ ПРЕДСКАЗАНИЙ
    # ==========================================

    st.header("История предсказаний")

    history = st.session_state.get(

        f"{prefix}_history",

        []

    )

    if history:

        history_df = pd.DataFrame(
            history
        )

        st.dataframe(

            history_df,

            width="stretch",

            hide_index=True

        )

        st.download_button(

            "📥 Скачать историю",

            data=history_df.to_csv(
                index=False
            ).encode("utf-8-sig"),

            file_name=f"{prefix}_history.csv",

            mime="text/csv",

            key=f"{prefix}_download_history"

        )

        if st.button(

            "Очистить историю",

            key=f"{prefix}_clear_history"

        ):

            st.session_state[
                f"{prefix}_history"
            ] = []

            st.rerun()

    else:

        st.info(
            "История предсказаний пока пуста."
        )

    st.divider()

    # ==========================================
    # СИГМОИДНАЯ ФУНКЦИЯ
    # ==========================================

    if logistic_only:

        st.header("Сигмоидная функция")

        z = np.linspace(
            -10,
            10,
            300
        )

        sigmoid = 1 / (

            1 + np.exp(-z)

        )

        fig_sigmoid = go.Figure()

        fig_sigmoid.add_trace(

            go.Scatter(

                x=z,

                y=sigmoid,

                mode="lines",

                name="Сигмоида",

                line=dict(
                    color="#16836B",
                    width=3
                )

            )

        )

        fig_sigmoid.add_hline(

            y=predictions[

                "Logistic Regression"

            ]["threshold"],

            line_dash="dash",

            annotation_text="Порог решения"

        )

        fig_sigmoid.update_layout(

            xaxis_title="Линейная комбинация z",

            yaxis_title="Оценка класса 1",

            height=400

        )

        st.plotly_chart(

            fig_sigmoid,

            width="stretch"

        )

    # ==========================================
    # МАТЕМАТИЧЕСКИЕ ФОРМУЛЫ
    # ==========================================

    with st.expander(
        "Математические основы"
    ):

        st.subheader(
            "Целевая переменная"
        )

        st.latex(

            r"Y_t=\mathbb{1}(Z_{t+h}>L)"

        )

        st.subheader(
            "Логистическая регрессия"
        )

        st.latex(

            r"z=b_0+b_1x_1+\ldots+b_nx_n"

        )

        st.latex(

            r"P(Y=1)=\frac{1}{1+e^{-z}}"

        )

        if not logistic_only:

            st.subheader("KNN")

            st.latex(

                r"d(x,y)="

                r"\sqrt{\sum_{i=1}^{n}(x_i-y_i)^2}"

            )

            st.subheader("Decision Tree")

            st.latex(

                r"Gini=1-\sum_{i=1}^{k}p_i^2"

            )

            st.subheader("Random Forest")

            st.latex(

                r"\hat{p}=\frac{1}{M}"

                r"\sum_{m=1}^{M}p_m"

            )

        st.subheader("Accuracy")

        st.latex(

            r"Accuracy="

            r"\frac{TP+TN}{TP+TN+FP+FN}"

        )

        st.subheader("Precision")

        st.latex(

            r"Precision=\frac{TP}{TP+FP}"

        )

        st.subheader("Recall")

        st.latex(

            r"Recall=\frac{TP}{TP+FN}"

        )

        st.subheader("F1-score")

        st.latex(

            r"F_1=2\frac{Precision\cdot Recall}"

            r"{Precision+Recall}"

        )

    st.warning(
        "Если параметры модели изменяются после "
        "просмотра тестовых результатов, "
        "для окончательной оценки необходим "
        "новый независимый тестовый период."
    )

    st.info(
        "Модели используют исторические модельные "
        "данные Open-Meteo. "
        "Результаты являются экспериментальными "
        "и не заменяют официальный прогноз "
        "качества воздуха."
    )

    st.caption(
        "EcoBishkek | Машинное обучение"
    )


# ==========================================
# ЗАПУСК ВКЛАДКИ КЛАССИФИКАЦИИ
# ==========================================

if __name__ in ["__main__", "<run_path>"]:

    render_classification(
        logistic_only=False
    )