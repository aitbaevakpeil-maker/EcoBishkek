
import streamlit as st
import pandas as pd
import plotly.express as px

from utils.style import apply_style
from utils.data_loader import load_data
from utils.labels import INDICATOR_NAMES

from utils.correlation import (
    calculate_correlation_matrix,
    calculate_pair_correlation,
    interpret_correlation,
    rank_factors
)

st.title("🔗 Корреляционный анализ")

st.write(
    "Исследование взаимосвязи погодных условий "
    "и загрязнения атмосферного воздуха Бишкека."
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
        "european_aqi",
        "carbon_monoxide",
        "nitrogen_dioxide",
        "sulphur_dioxide",
        "ozone",
        "temperature_2m",
        "relative_humidity_2m",
        "precipitation",
        "surface_pressure",
        "cloud_cover",
        "wind_speed_10m"
    ]
}

weather_factors = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "surface_pressure",
    "cloud_cover",
    "wind_speed_10m"
]

st.divider()

# Настройки анализа
st.header("Параметры исследования")

col1, col2 = st.columns(2)

with col1:

    method = st.radio(
        "Метод корреляционного анализа",
        ["pearson", "spearman"],
        format_func=lambda x: {
            "pearson": "Корреляция Пирсона",
            "spearman": "Корреляция Спирмена"
        }[x]
    )

with col2:

    frequency = st.radio(
        "Периодичность данных",
        ["Почасовые", "Среднесуточные"],
        index=1
    )

# Выбор периода
min_date = df["time"].min().date()
max_date = df["time"].max().date()

col1, col2 = st.columns(2)

with col1:
    start_date = st.date_input(
        "Начальная дата",
        value=min_date,
        min_value=min_date,
        max_value=max_date
    )

with col2:
    end_date = st.date_input(
        "Конечная дата",
        value=max_date,
        min_value=min_date,
        max_value=max_date
    )

if start_date > end_date:
    st.error("Начальная дата позже конечной.")
    st.stop()

# Фильтрация
filtered = df[
    (df["time"].dt.date >= start_date)
    & (df["time"].dt.date <= end_date)
].copy()

# Среднесуточные значения
if frequency == "Среднесуточные":

    filtered = (
        filtered.set_index("time")[list(indicators)]
        .resample("D")
        .mean()
        .reset_index()
    )

if len(filtered) < 3:
    st.warning(
        "Выберите период минимум "
        "с тремя наблюдениями."
    )
    st.stop()

st.metric(
    "Количество наблюдений",
    len(filtered)
)

if method == "pearson":
    st.info(
        "Коэффициент Пирсона оценивает "
        "силу и направление линейной связи."
    )
else:
    st.info(
        "Коэффициент Спирмена оценивает "
        "монотонную связь на основе рангов."
    )

st.divider()

# Матрица корреляции
st.header("Матрица корреляции")

selected_columns = st.multiselect(
    "Выберите показатели для анализа",
    options=list(indicators.keys()),
    default=[
        "pm2_5",
        "pm10",
        "us_aqi",
        "temperature_2m",
        "relative_humidity_2m",
        "precipitation",
        "surface_pressure",
        "wind_speed_10m"
    ],
    format_func=lambda x: indicators[x]
)

if len(selected_columns) >= 2:

    matrix = calculate_correlation_matrix(
        filtered,
        selected_columns,
        method
    )

    # Перевод названий строк и столбцов
    matrix = matrix.rename(
        index=indicators,
        columns=indicators
    )

    fig_matrix = px.imshow(
        matrix,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        color_continuous_midpoint=0,
        zmin=-1,
        zmax=1,
        aspect="auto",
        title="Тепловая карта корреляций"
    )

    fig_matrix.update_layout(height=600)

    st.plotly_chart(
        fig_matrix,
        width="stretch"
    )

    st.caption(
        "Красный цвет — положительная связь, "
        "синий — отрицательная, "
        "светлый — слабая или близкая к нулю."
    )

    with st.expander("Числовая матрица корреляции"):

        st.dataframe(
            matrix.round(4),
            width="stretch"
        )

    st.download_button(
        "📥 Скачать матрицу корреляции",
        data=matrix.to_csv().encode("utf-8-sig"),
        file_name="correlation_matrix.csv",
        mime="text/csv"
    )

else:
    st.warning("Выберите минимум два показателя.")

st.divider()

# Парная корреляция
st.header("Парный корреляционный анализ")

col1, col2 = st.columns(2)

with col1:

    x = st.selectbox(
        "Независимая переменная X",
        options=list(indicators.keys()),
        index=list(indicators).index(
            "temperature_2m"
        ),
        format_func=lambda x: indicators[x]
    )

with col2:

    y_options = [
        col for col in indicators
        if col != x
    ]

    y = st.selectbox(
        "Переменная Y",
        options=y_options,
        format_func=lambda x: indicators[x]
    )

# Вычисление коэффициента
pair_data = filtered[
    ["time", x, y]
].dropna()

r = calculate_pair_correlation(
    pair_data,
    x,
    y,
    method
)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Коэффициент корреляции",
    f"{r:.4f}" if pd.notna(r) else "Нет данных"
)

col2.metric(
    "Абсолютное значение",
    f"{abs(r):.4f}" if pd.notna(r) else "Нет данных"
)

col3.metric(
    "Количество наблюдений",
    len(pair_data)
)

st.subheader(interpret_correlation(r))

# Диаграмма рассеяния
if not pair_data.empty:

    trendline = None

    if (
        method == "pearson"
        and pair_data[x].nunique() > 1
        and len(pair_data) >= 3
    ):
        trendline = "ols"

    fig_scatter = px.scatter(
        pair_data,
        x=x,
        y=y,
        trendline=trendline,
        opacity=0.45,
        hover_data=["time"],
        labels=INDICATOR_NAMES,
        title=(
            f"Связь: {indicators[x]} — "
            f"{indicators[y]}"
        ),
        color_discrete_sequence=["#16836B"]
    )

    fig_scatter.update_layout(height=500)

    st.plotly_chart(
        fig_scatter,
        width="stretch"
    )

# Автоматический вывод
if pd.notna(r):

    st.subheader("Вывод")

    if abs(r) < 1e-10:

        st.write(
            "Коэффициент корреляции "
            "близок к нулю."
        )

    elif r > 0:

        st.write(
            f"При увеличении показателя "
            f"«{indicators[x]}» показатель "
            f"«{indicators[y]}» имеет "
            f"тенденцию к увеличению."
        )

    else:

        st.write(
            f"При увеличении показателя "
            f"«{indicators[x]}» показатель "
            f"«{indicators[y]}» имеет "
            f"тенденцию к уменьшению."
        )

    st.write(
        f"Характер связи: "
        f"**{interpret_correlation(r)}**."
    )

st.divider()

# Связь погодных факторов с загрязнением
st.header("Связь погодных факторов с загрязнением")

target = st.selectbox(
    "Исследуемый показатель загрязнения",
    options=["pm2_5", "pm10", "us_aqi"],
    format_func=lambda x: indicators[x],
    key="target_pollution"
)

ranking = rank_factors(
    filtered,
    target,
    weather_factors,
    method
)

# Перевод названий погодных факторов
ranking["Фактор"] = ranking["Фактор"].map(
    indicators
)

st.dataframe(
    ranking.round(4),
    width="stretch",
    hide_index=True
)

# Столбчатая диаграмма
valid_ranking = ranking.dropna(
    subset=["Коэффициент корреляции"]
)

if not valid_ranking.empty:

    fig_factors = px.bar(
        valid_ranking,
        x="Коэффициент корреляции",
        y="Фактор",
        orientation="h",
        color="Коэффициент корреляции",
        color_continuous_scale="RdBu_r",
        range_color=[-1, 1],
        text_auto=".2f",
        title=(
            f"Корреляция погодных факторов "
            f"с показателем «{indicators[target]}»"
        )
    )

    fig_factors.update_layout(
        xaxis_range=[-1, 1],
        yaxis_autorange="reversed"
    )

    st.plotly_chart(
        fig_factors,
        width="stretch"
    )

    strongest = valid_ranking.iloc[0]

    st.success(
        f"Наибольшая по модулю корреляция: "
        f"{strongest['Фактор']} "
        f"(r = "
        f"{strongest['Коэффициент корреляции']:.4f})."
    )

st.divider()

# Теоретическая часть
with st.expander("Математические формулы"):

    st.subheader("Коэффициент Пирсона")

    st.latex(
        r"r_{xy}=\frac{"
        r"\sum_{i=1}^{n}(x_i-\bar{x})(y_i-\bar{y})"
        r"}{"
        r"\sqrt{\sum_{i=1}^{n}(x_i-\bar{x})^2"
        r"\sum_{i=1}^{n}(y_i-\bar{y})^2}"
        r"}"
    )

    st.subheader("Коэффициент Спирмена")

    st.latex(
        r"r_s=\operatorname{corr}"
        r"(\operatorname{rank}(X),"
        r"\operatorname{rank}(Y))"
    )

    st.write(
        "Спирмен рассчитывается как корреляция "
        "Пирсона между рангами наблюдений."
    )

st.warning(
    "Корреляция не доказывает наличие "
    "причинно-следственной связи. "
    "На результаты могут влиять сезонность, "
    "скрытые факторы и выбросы."
)

st.caption(
    "Источник: исторические модельные "
    "данные Open-Meteo."
)

st.caption("EcoBishkek | Корреляционный анализ")
