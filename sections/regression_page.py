
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from utils.style import apply_style
from utils.data_loader import load_data
from utils.regression import train_regression
from utils.labels import INDICATOR_NAMES

st.title("📈 Линейная регрессия")

st.write(
    "Предсказание уровня загрязнения воздуха "
    "на основе метеорологических показателей."
)

# Загрузка данных
df = load_data()

# Зависимые переменные
targets = {
    key: INDICATOR_NAMES[key]
    for key in [
        "pm2_5",
        "pm10",
        "us_aqi"
    ]
}

# Независимые переменные
weather_features = {
    key: INDICATOR_NAMES[key]
    for key in [
        "temperature_2m",
        "relative_humidity_2m",
        "precipitation",
        "surface_pressure",
        "cloud_cover",
        "wind_speed_10m"
    ]
}

st.divider()

# Настройки модели
st.header("Настройки модели")

regression_type = st.radio(
    "Вид линейной регрессии",
    [
        "Простая линейная регрессия",
        "Множественная линейная регрессия"
    ]
)

target = st.selectbox(
    "Зависимая переменная Y",
    options=list(targets.keys()),
    format_func=lambda x: targets[x]
)

# Выбор независимых переменных
if regression_type == "Простая линейная регрессия":

    feature = st.selectbox(
        "Независимая переменная X",
        options=list(weather_features.keys()),
        format_func=lambda x: weather_features[x]
    )

    features = [feature]

else:

    features = st.multiselect(
        "Независимые переменные X",
        options=list(weather_features.keys()),
        default=list(weather_features.keys()),
        format_func=lambda x: weather_features[x]
    )

    if len(features) < 2:
        st.warning(
            "Выберите минимум два признака."
        )
        st.stop()

# Периодичность
frequency = st.radio(
    "Периодичность данных",
    ["Почасовые", "Среднесуточные"],
    index=1
)

data = df[["time"] + features + [target]].copy()

if frequency == "Среднесуточные":

    data = (
        data.set_index("time")
        .resample("D")
        .mean()
        .reset_index()
    )

    # Осадки за сутки — сумма, а не среднее
    if "precipitation" in features:

        daily_precipitation = (
            df.set_index("time")["precipitation"]
            .resample("D")
            .sum(min_count=1)
        )

        data["precipitation"] = (
            data["time"].map(daily_precipitation)
        )

test_percent = st.slider(
    "Размер тестовой выборки (%)",
    min_value=10,
    max_value=40,
    value=20,
    step=5
)

test_size = test_percent / 100

st.caption(
    "Данные разделяются хронологически "
    "без случайного перемешивания."
)

# Обучение модели
@st.cache_resource
def get_model(data, features, target, test_size):

    return train_regression(
        data,
        features,
        target,
        test_size
    )


try:

    model, metrics, results, train, test = get_model(
        data,
        features,
        target,
        test_size
    )

except ValueError as e:

    st.error(str(e))
    st.stop()

st.divider()

# Информация о выборках
st.header("Обучение модели")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Всего наблюдений",
    len(train) + len(test)
)

col2.metric(
    "Обучающая выборка",
    len(train)
)

col3.metric(
    "Тестовая выборка",
    len(test)
)

st.caption(
    f"Обучение: {train['time'].min():%d.%m.%Y} — "
    f"{train['time'].max():%d.%m.%Y}"
)

st.caption(
    f"Тестирование: {test['time'].min():%d.%m.%Y} — "
    f"{test['time'].max():%d.%m.%Y}"
)

st.divider()

# Уравнение регрессии
st.header("Уравнение линейной регрессии")

equation = f"\\hat{{y}} = {model.intercept_:.4f}"

for i, coefficient in enumerate(model.coef_, start=1):

    sign = "+" if coefficient >= 0 else "-"

    equation += (
        f" {sign} "
        f"{abs(coefficient):.4f}x_{{{i}}}"
    )

st.latex(equation)

# Коэффициенты модели
coefficients = pd.DataFrame({
    "Переменная": [
        f"X{i}"
        for i in range(1, len(features) + 1)
    ],

    "Признак": [
        weather_features[f]
        for f in features
    ],

    "Коэффициент": model.coef_
})

st.dataframe(
    coefficients.round(4),
    width="stretch",
    hide_index=True
)

st.metric(
    "Свободный коэффициент B₀",
    f"{model.intercept_:.4f}"
)

st.caption(
    "Коэффициент показывает изменение "
    "предсказанного Y при увеличении X "
    "на одну единицу, при прочих равных условиях."
)

st.divider()

# Метрики качества
st.header("Оценка качества модели")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "R²",
    f"{metrics['R2']:.4f}"
)

col2.metric(
    "MAE",
    f"{metrics['MAE']:.4f}"
)

col3.metric(
    "MSE",
    f"{metrics['MSE']:.4f}"
)

col4.metric(
    "RMSE",
    f"{metrics['RMSE']:.4f}"
)

if test[target].nunique() == 1:

    st.warning(
        "Тестовые значения постоянны. "
        "R² в этом случае неинформативен."
    )

st.write(
    f"MAE базовой модели: "
    f"**{metrics['Baseline_MAE']:.4f}**"
)

if metrics["MAE"] < metrics["Baseline_MAE"]:

    st.success(
        "Линейная регрессия показывает "
        "меньшую среднюю абсолютную ошибку, "
        "чем предсказание среднего значения "
        "обучающей выборки."
    )

else:

    st.warning(
        "Модель не превосходит базовое "
        "предсказание по метрике MAE."
    )

if metrics["R2"] < 0:

    st.warning(
        "Отрицательный R² означает низкое "
        "качество модели на тестовых данных."
    )

with st.expander("Что означают метрики?"):

    st.write("""
    - R² — коэффициент детерминации.
    - MAE — средняя абсолютная ошибка.
    - MSE — средняя квадратичная ошибка.
    - RMSE — корень из средней квадратичной ошибки.

    Чем меньше MAE, MSE и RMSE, тем лучше.
    Чем ближе R² к единице, тем лучше.
    """)

st.divider()

# Линия простой регрессии
if len(features) == 1:

    st.header("Линия регрессии")

    feature = features[0]

    fig_regression = px.scatter(
        train,
        x=feature,
        y=target,
        opacity=0.4,
        labels=INDICATOR_NAMES,
        title="Обучающие данные и линия регрессии",
        color_discrete_sequence=["#16836B"]
    )

    line_data = (
        train[[feature]]
        .sort_values(feature)
    )

    line_predictions = model.predict(line_data)

    fig_regression.add_trace(
        go.Scatter(
            x=line_data[feature],
            y=line_predictions,
            mode="lines",
            name="Линия регрессии",
            line=dict(
                color="#E85D04",
                width=3
            )
        )
    )

    st.plotly_chart(
        fig_regression,
        width="stretch"
    )

    st.divider()

# Сравнение результатов
st.header("Наблюдаемые и предсказанные значения")

fig_comparison = go.Figure()

fig_comparison.add_trace(
    go.Scatter(
        x=results["time"],
        y=results["Наблюдаемое значение"],
        mode="lines",
        name="Наблюдаемое значение",
        line=dict(color="#16836B")
    )
)

fig_comparison.add_trace(
    go.Scatter(
        x=results["time"],
        y=results["Предсказанное значение"],
        mode="lines",
        name="Предсказанное значение",
        line=dict(
            color="#E85D04",
            dash="dash"
        )
    )
)

fig_comparison.update_layout(
    title="Результаты на тестовой выборке",
    xaxis_title="Дата",
    yaxis_title=targets[target],
    height=450
)

st.plotly_chart(
    fig_comparison,
    width="stretch"
)

# Диаграмма фактических и предсказанных значений
fig_accuracy = px.scatter(
    results,
    x="Наблюдаемое значение",
    y="Предсказанное значение",
    opacity=0.5,
    title="Сравнение наблюдений и предсказаний",
    color_discrete_sequence=["#16836B"]
)

minimum = min(
    results["Наблюдаемое значение"].min(),
    results["Предсказанное значение"].min()
)

maximum = max(
    results["Наблюдаемое значение"].max(),
    results["Предсказанное значение"].max()
)

fig_accuracy.add_trace(
    go.Scatter(
        x=[minimum, maximum],
        y=[minimum, maximum],
        mode="lines",
        name="Идеальное предсказание",
        line=dict(
            color="#E85D04",
            dash="dash"
        )
    )
)

st.plotly_chart(
    fig_accuracy,
    width="stretch"
)

st.divider()

# Анализ остатков
st.header("Анализ остатков")

fig_residuals = px.scatter(
    results,
    x="Предсказанное значение",
    y="Остаток",
    title="Распределение остатков",
    opacity=0.5,
    color_discrete_sequence=["#16836B"]
)

fig_residuals.add_hline(
    y=0,
    line_color="red",
    line_dash="dash"
)

st.plotly_chart(
    fig_residuals,
    width="stretch"
)

fig_hist = px.histogram(
    results,
    x="Остаток",
    nbins=30,
    title="Гистограмма ошибок модели",
    color_discrete_sequence=["#16836B"]
)

st.plotly_chart(
    fig_hist,
    width="stretch"
)

with st.expander("Таблица результатов предсказания"):

    st.dataframe(
        results.rename(
            columns=INDICATOR_NAMES
        ).round(4),
        width="stretch",
        hide_index=True
    )

st.download_button(
    "📥 Скачать результаты регрессии",
    data=results.to_csv(
        index=False
    ).encode("utf-8-sig"),
    file_name="linear_regression_results.csv",
    mime="text/csv"
)

st.divider()

# Предсказание по введённым значениям
st.header("Предсказание загрязнения воздуха")

st.write(
    "Введите предполагаемые погодные условия "
    "для расчёта значения выбранного показателя."
)

with st.form("prediction_form"):

    input_data = {}

    for feature in features:

        input_data[feature] = st.number_input(
            weather_features[feature],
            value=float(train[feature].median()),
            step=0.1,
            key=f"input_{feature}"
        )

    submitted = st.form_submit_button(
        "Рассчитать предсказание"
    )

    if submitted:

        new_data = pd.DataFrame(
            [input_data],
            columns=features
        )

        outside_range = [
            weather_features[f]
            for f in features
            if not (
                train[f].min()
                <= input_data[f]
                <= train[f].max()
            )
        ]

        if outside_range:

            st.warning(
                "Значения за пределами обучающих "
                "данных: " + ", ".join(outside_range)
            )

        prediction = model.predict(new_data)[0]

        st.metric(
            f"Предсказанное значение: {targets[target]}",
            f"{prediction:.2f}"
        )

        if prediction < 0:

            st.warning(
                "Модель предсказала отрицательное "
                "значение. Физически это невозможно."
            )

        st.caption(
            "Результат является оценкой "
            "математической модели, а не измерением."
        )

st.divider()

# Теоретическая часть
with st.expander("Математические формулы"):

    st.subheader("Простая линейная регрессия")

    st.latex(r"\hat{y}=b_0+b_1x")

    st.subheader("Множественная линейная регрессия")

    st.latex(
        r"\hat{y}=b_0+b_1x_1+\ldots+b_px_p"
    )

    st.subheader("Метод наименьших квадратов")

    st.latex(
        r"S=\sum_{i=1}^{n}(y_i-\hat{y}_i)^2"
        r"\rightarrow\min"
    )

    st.subheader("Средняя абсолютная ошибка")

    st.latex(
        r"MAE=\frac{1}{n}"
        r"\sum_{i=1}^{n}|y_i-\hat{y}_i|"
    )

    st.subheader("Средняя квадратичная ошибка")

    st.latex(
        r"MSE=\frac{1}{n}"
        r"\sum_{i=1}^{n}(y_i-\hat{y}_i)^2"
    )

    st.subheader("RMSE")

    st.latex(r"RMSE=\sqrt{MSE}")

    st.subheader("Коэффициент детерминации")

    st.latex(
        r"R^2=1-\frac{"
        r"\sum_{i=1}^{n}(y_i-\hat{y}_i)^2"
        r"}{"
        r"\sum_{i=1}^{n}(y_i-\bar{y})^2"
        r"}"
    )

st.info(
    "Модель обучена на исторических данных "
    "Open-Meteo и предсказывает модельные "
    "показатели загрязнения воздуха."
)

st.caption("EcoBishkek | Линейная регрессия")
