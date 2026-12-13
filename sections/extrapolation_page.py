
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from utils.style import apply_style
from utils.data_loader import load_data
from utils.labels import INDICATOR_NAMES

from utils.extrapolation import (
    linear_extrapolation,
    polynomial_extrapolation,
    exponential_extrapolation,
    evaluate_extrapolation,
    create_future_dates
)

st.title("📈 Экстраполяция")

st.write(
    "Оценка будущих значений загрязнения "
    "атмосферного воздуха города Бишкек "
    "за пределами известного периода."
)

# Загрузка данных
df = load_data()

# Названия показателей на русском языке
indicators = {
    key: INDICATOR_NAMES[key]
    for key in [
        "pm2_5",
        "pm10",
        "us_aqi",
        "carbon_monoxide",
        "nitrogen_dioxide",
        "sulphur_dioxide",
        "ozone"
    ]
}

st.divider()

# Настройки
st.header("Параметры исследования")

indicator = st.selectbox(
    "Выберите показатель",
    options=list(indicators.keys()),
    format_func=lambda x: indicators[x]
)

# Формирование суточного ряда
series = (
    df.set_index("time")[indicator]
    .sort_index()
    .resample("D")
    .mean()
)

if series.isna().any():

    st.error(
        "Временной ряд содержит пропуски."
    )

    st.stop()

col1, col2, col3 = st.columns(3)

with col1:

    history_days = st.select_slider(
        "Размер исторического окна",
        options=[30, 60, 90, 180, 365, 730],
        value=90
    )

with col2:

    horizon = st.select_slider(
        "Горизонт экстраполяции (дни)",
        options=[7, 14, 30],
        value=7
    )

with col3:

    degree = st.slider(
        "Степень многочлена",
        min_value=2,
        max_value=5,
        value=2
    )

st.caption(
    "Историческое окно определяет количество "
    "последних дней, используемых для "
    "построения модели."
)

st.divider()

# Информация о временном ряде
st.header("Исходный временной ряд")

st.caption(
    f"Исследуемый показатель: {indicators[indicator]}"
)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Количество дней",
    len(series)
)

col2.metric(
    "Последнее значение",
    f"{series.iloc[-1]:.2f}"
)

col3.metric(
    "Последняя дата",
    series.index[-1].strftime("%d.%m.%Y")
)

fig_original = go.Figure()

fig_original.add_trace(
    go.Scatter(
        x=series.index,
        y=series.values,
        mode="lines",
        name="Исторические значения",
        line=dict(color="#16836B")
    )
)

fig_original.update_layout(
    title="Историческая динамика загрязнения",
    xaxis_title="Дата",
    yaxis_title=indicators[indicator],
    height=450
)

st.plotly_chart(
    fig_original,
    width="stretch"
)

st.divider()

# Проверка методов на исторических данных
st.header("Оценка точности методов")

st.write(
    "Последние дни временного ряда "
    "используются для проверки точности. "
    "Модели обучаются только на более "
    "ранних значениях."
)

if len(series) < history_days + horizon:

    st.error(
        "Недостаточно исторических данных."
    )

    st.stop()

# Последние дни — тестовая выборка
train = series.iloc[
    -(history_days + horizon):-horizon
]

test = series.iloc[-horizon:]

st.caption(
    f"Обучающий период: "
    f"{train.index[0]:%d.%m.%Y} — "
    f"{train.index[-1]:%d.%m.%Y}"
)

st.caption(
    f"Проверочный период: "
    f"{test.index[0]:%d.%m.%Y} — "
    f"{test.index[-1]:%d.%m.%Y}"
)

# Экстраполяция на тестовую выборку
predictions = {
    "Линейная": linear_extrapolation(
        train,
        horizon
    ),

    "Полиномиальная": polynomial_extrapolation(
        train,
        horizon,
        degree
    )
}

# Экспоненциальная модель
try:

    predictions["Экспоненциальная"] = (
        exponential_extrapolation(
            train,
            horizon
        )
    )

except ValueError as e:

    st.warning(str(e))

colors = {
    "Линейная": "#16836B",
    "Полиномиальная": "#E85D04",
    "Экспоненциальная": "#3478D3"
}

# Сравнение предсказаний
fig_test = go.Figure()

fig_test.add_trace(
    go.Scatter(
        x=test.index,
        y=test.values,
        mode="lines+markers",
        name="Наблюдаемые значения",
        line=dict(
            color="#555555",
            width=3
        )
    )
)

for name, values in predictions.items():

    fig_test.add_trace(
        go.Scatter(
            x=test.index,
            y=values,
            mode="lines+markers",
            name=name,
            line=dict(
                color=colors[name],
                dash="dash"
            )
        )
    )

fig_test.update_layout(
    title="Проверка методов на исторических данных",
    xaxis_title="Дата",
    yaxis_title=indicators[indicator],
    height=450
)

st.plotly_chart(
    fig_test,
    width="stretch"
)

# Расчёт метрик
metrics = []

for name, values in predictions.items():

    if not np.isfinite(values).all():
        continue

    result = evaluate_extrapolation(
        test.values,
        values
    )

    metrics.append({
        "Метод": name,
        **result
    })

# Базовый прогноз для сравнения
baseline = np.full(
    horizon,
    train.iloc[-1]
)

baseline_metrics = evaluate_extrapolation(
    test.values,
    baseline
)

metrics_df = pd.DataFrame(metrics)

if metrics_df.empty:

    st.error(
        "Не удалось вычислить метрики."
    )

    st.stop()

metrics_df = metrics_df.sort_values(
    "RMSE"
).reset_index(drop=True)

st.subheader("Метрики качества")

st.dataframe(
    metrics_df.round(4),
    width="stretch",
    hide_index=True
)

metric_name = st.radio(
    "Метрика сравнения",
    ["MAE", "MSE", "RMSE"],
    index=2,
    horizontal=True
)

fig_metrics = px.bar(
    metrics_df,
    x="Метод",
    y=metric_name,
    color="Метод",
    color_discrete_map=colors,
    text_auto=".4f",
    title=f"Сравнение по метрике {metric_name}"
)

fig_metrics.add_hline(
    y=baseline_metrics[metric_name],
    line_dash="dash",
    line_color="gray",
    annotation_text="Базовый прогноз"
)

st.plotly_chart(
    fig_metrics,
    width="stretch"
)

best = metrics_df.loc[
    metrics_df[metric_name].idxmin()
]

st.success(
    f"Минимальная ошибка среди методов: "
    f"{best['Метод']} — "
    f"{best[metric_name]:.4f}"
)

st.write(
    f"Ошибка базового прогноза: "
    f"**{baseline_metrics[metric_name]:.4f}**"
)

if best[metric_name] >= baseline_metrics[metric_name]:

    st.warning(
        "Ни один из рассмотренных методов "
        "не превзошёл базовый прогноз "
        "на выбранной тестовой выборке."
    )

st.caption(
    "Базовый прогноз предполагает, "
    "что последнее известное значение "
    "останется неизменным."
)

st.divider()

# Экстраполяция в будущее
st.header("Экстраполяция будущих значений")

# Используем последние доступные данные
history = series.tail(history_days)

future_dates = create_future_dates(
    history,
    horizon
)

future_predictions = {
    "Линейная": linear_extrapolation(
        history,
        horizon
    ),

    "Полиномиальная": polynomial_extrapolation(
        history,
        horizon,
        degree
    )
}

try:

    future_predictions["Экспоненциальная"] = (
        exponential_extrapolation(
            history,
            horizon
        )
    )

except ValueError as e:

    st.warning(str(e))

# График будущих значений
fig_future = go.Figure()

fig_future.add_trace(
    go.Scatter(
        x=history.index,
        y=history.values,
        mode="lines",
        name="Исторические данные",
        line=dict(
            color="#555555",
            width=2
        )
    )
)

# Вертикальная граница известного периода
fig_future.add_shape(
    type="line",
    x0=history.index[-1],
    x1=history.index[-1],
    y0=0,
    y1=1,
    yref="paper",
    line=dict(
        color="gray",
        dash="dash"
    )
)

for name, values in future_predictions.items():

    if not np.isfinite(values).all():

        st.warning(
            f"{name}: получены некорректные "
            "числовые значения."
        )

        continue

    graph_dates = [
        history.index[-1]
    ] + list(future_dates)

    graph_values = [
        history.iloc[-1]
    ] + list(values)

    fig_future.add_trace(
        go.Scatter(
            x=graph_dates,
            y=graph_values,
            mode="lines+markers",
            name=name,
            line=dict(
                color=colors[name],
                width=2.5,
                dash="dash"
            )
        )
    )

fig_future.update_layout(
    title=(
        f"Экстраполяция на {horizon} дней"
    ),
    xaxis_title="Дата",
    yaxis_title=indicators[indicator],
    height=500
)

st.plotly_chart(
    fig_future,
    width="stretch"
)

st.caption(
    "Пунктирные линии обозначают "
    "оценки за пределами исторических данных."
)

st.divider()

# Таблица будущих значений
st.header("Результаты экстраполяции")

st.caption(
    f"Прогнозируемый показатель: "
    f"{indicators[indicator]}"
)

results = pd.DataFrame({
    "Дата": future_dates
})

for name, values in future_predictions.items():

    results[name] = values

st.dataframe(
    results.round(4),
    width="stretch",
    hide_index=True
)

# Проверка физической корректности
for name, values in future_predictions.items():

    if (values < 0).any():

        st.warning(
            f"{name}: модель предсказывает "
            "отрицательные значения, "
            "которые физически невозможны."
        )

st.download_button(
    "📥 Скачать результаты экстраполяции",
    data=results.to_csv(
        index=False
    ).encode("utf-8-sig"),
    file_name="extrapolation_results.csv",
    mime="text/csv"
)

st.divider()

# Средние значения будущего периода
st.header("Сравнение будущих значений")

valid_predictions = {
    name: values
    for name, values in future_predictions.items()
    if np.isfinite(values).all()
}

if valid_predictions:

    columns = st.columns(len(valid_predictions))

    for column, (name, values) in zip(
        columns,
        valid_predictions.items()
    ):

        column.metric(
            name,
            f"{np.mean(values):.2f}"
        )

st.caption(
    f"Средние оценки показателя "
    f"«{indicators[indicator]}» "
    f"на следующие {horizon} дней "
    "после окончания датасета."
)

st.divider()

# Теоретическая часть
with st.expander("Математические формулы"):

    st.subheader("Линейная экстраполяция")

    st.latex(
        r"y=a+bx"
    )

    st.subheader("Полиномиальная экстраполяция")

    st.latex(
        r"y=a_0+a_1x+a_2x^2+\ldots+a_nx^n"
    )

    st.subheader("Экспоненциальная экстраполяция")

    st.latex(
        r"y=ae^{bx}"
    )

    st.write(
        "После логарифмирования "
        "экспоненциальной функции:"
    )

    st.latex(
        r"\ln(y)=\ln(a)+bx"
    )

    st.subheader("RMSE")

    st.latex(
        r"RMSE=\sqrt{"
        r"\frac{1}{n}"
        r"\sum_{i=1}^{n}(y_i-\hat{y}_i)^2"
        r"}"
    )

# Ограничения
st.warning(
    "Экстраполяция предполагает сохранение "
    "выявленных закономерностей в будущем. "
    "Чем больше горизонт, тем выше риск ошибки. "
    "Методы не учитывают внезапные изменения "
    "погоды и источников загрязнения."
)

st.info(
    "Экстраполяция выполнена на основе "
    "исторических модельных данных Open-Meteo. "
    "Результаты не являются официальным "
    "прогнозом качества воздуха."
)

st.caption(
    "EcoBishkek | Экстраполяция"
)
