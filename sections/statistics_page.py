
import streamlit as st
import pandas as pd
import plotly.express as px

from utils.style import apply_style
from utils.data_loader import load_data
from utils.statistics import calculate_statistics
from utils.air_quality import get_aqi_category
from utils.labels import INDICATOR_NAMES


st.title("📊 Статистический анализ")

st.write(
    "Расчёт статистических характеристик "
    "загрязнения воздуха и погодных условий Бишкека."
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
        "surface_pressure",
        "precipitation",
        "cloud_cover",
        "wind_speed_10m"
    ]
}

st.divider()

# Настройки исследования
st.header("Параметры анализа")

indicator = st.selectbox(
    "Выберите показатель",
    options=list(indicators.keys()),
    format_func=lambda x: indicators[x]
)

col1, col2 = st.columns(2)

min_date = df["time"].min().date()
max_date = df["time"].max().date()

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

# Фильтрация данных
filtered = df[
    (df["time"].dt.date >= start_date)
    & (df["time"].dt.date <= end_date)
].copy()

if filtered.empty:
    st.warning("За выбранный период данных нет.")
    st.stop()

# Выбранный показатель
series = filtered[indicator].dropna()

if series.empty:
    st.warning("Нет значений для расчёта.")
    st.stop()

# Расчёт статистики
stats = calculate_statistics(series)

st.divider()

# Основные характеристики
st.header("Основные статистические характеристики")

st.caption(
    f"Исследуемый показатель: {indicators[indicator]}"
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Среднее",
    f"{stats['Среднее арифметическое']:.2f}"
)

col2.metric(
    "Медиана",
    f"{stats['Медиана']:.2f}"
)

col3.metric(
    "Минимум",
    f"{stats['Минимум']:.2f}"
)

col4.metric(
    "Максимум",
    f"{stats['Максимум']:.2f}"
)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Дисперсия",
    f"{stats['Дисперсия']:.2f}"
)

col2.metric(
    "Стандартное отклонение",
    f"{stats['Стандартное отклонение']:.2f}"
)

col3.metric(
    "Количество наблюдений",
    len(series)
)

# Полная таблица статистических характеристик
st.subheader("Результаты расчётов")

stats_table = pd.DataFrame({
    "Характеристика": list(stats.keys()),
    "Значение": [
        f"{value:.4f}"
        if isinstance(value, (int, float))
        else str(value)
        for value in stats.values()
    ]
})

st.dataframe(
    stats_table,
    width="stretch",
    hide_index=True
)

st.download_button(
    "📥 Скачать результаты анализа",
    data=stats_table.to_csv(
        index=False
    ).encode("utf-8-sig"),
    file_name="statistical_analysis.csv",
    mime="text/csv"
)

st.divider()

# Гистограмма
st.header("Распределение значений")

bins = st.slider(
    "Количество интервалов гистограммы",
    min_value=10,
    max_value=100,
    value=30
)

fig_hist = px.histogram(
    filtered,
    x=indicator,
    nbins=bins,
    labels=INDICATOR_NAMES,
    title="Гистограмма распределения",
    color_discrete_sequence=["#16836B"]
)

fig_hist.add_vline(
    x=series.mean(),
    line_color="red",
    line_dash="dash",
    annotation_text="Среднее"
)

fig_hist.add_vline(
    x=series.median(),
    line_color="blue",
    line_dash="dot",
    annotation_text="Медиана"
)

fig_hist.update_layout(
    xaxis_title=indicators[indicator],
    yaxis_title="Частота",
    bargap=0.05
)

st.plotly_chart(
    fig_hist,
    width="stretch"
)

st.divider()

# Диаграмма размаха
st.header("Диаграмма размаха — Box Plot")

fig_box = px.box(
    filtered,
    y=indicator,
    points="outliers",
    labels=INDICATOR_NAMES,
    title="Квартили и потенциальные выбросы",
    color_discrete_sequence=["#16836B"]
)

st.plotly_chart(
    fig_box,
    width="stretch"
)

st.caption(
    "Диаграмма показывает медиану, квартили, "
    "разброс и потенциальные выбросы."
)

st.divider()

# Среднемесячные значения
st.header("Среднемесячная динамика")

monthly = (
    filtered.set_index("time")[indicator]
    .resample("MS")
    .mean()
    .reset_index()
)

fig_monthly = px.line(
    monthly,
    x="time",
    y=indicator,
    markers=True,
    labels={
        **INDICATOR_NAMES,
        "time": "Месяц"
    },
    title="Изменение среднемесячных значений",
    color_discrete_sequence=["#16836B"]
)

st.plotly_chart(
    fig_monthly,
    width="stretch"
)

st.divider()

# Распределение категорий качества воздуха
st.header("Распределение качества воздуха")

filtered["category"] = filtered["us_aqi"].apply(
    lambda x: get_aqi_category(x)[0]
    if pd.notna(x) else "Нет данных"
)

category_counts = (
    filtered["category"]
    .value_counts()
    .rename_axis("Категория")
    .reset_index(name="Количество часов")
)

colors = {
    "Хорошее": "#00E400",
    "Умеренное": "#E4C900",
    "Вредное для чувствительных групп": "#FF7E00",
    "Вредное": "#FF0000",
    "Очень вредное": "#8F3F97",
    "Опасное": "#7E0023",
    "Нет данных": "#999999"
}

fig_pie = px.pie(
    category_counts,
    names="Категория",
    values="Количество часов",
    color="Категория",
    color_discrete_map=colors,
    hole=0.4,
    title="Доля почасовых категорий качества воздуха"
)

fig_pie.update_traces(
    textposition="inside",
    textinfo="percent"
)

st.plotly_chart(
    fig_pie,
    width="stretch"
)

st.dataframe(
    category_counts,
    hide_index=True,
    width="stretch"
)

st.divider()

# Автоматические выводы
st.header("Результаты анализа")

st.write(f"""
- Исследуемый показатель: **{indicators[indicator]}**.
- Количество наблюдений: **{len(series)}**.
- Среднее значение: **{series.mean():.2f}**.
- Медиана: **{series.median():.2f}**.
- Стандартное отклонение: **{series.std(ddof=0):.2f}**.
- Размах значений: **{series.max() - series.min():.2f}**.
""")

# Коэффициент асимметрии
skewness = series.skew()

if pd.isna(skewness) or series.nunique() == 1:
    st.info("Асимметрию распределения оценить нельзя.")

elif skewness > 0.5:
    st.info(
        "Распределение имеет правостороннюю "
        "асимметрию."
    )

elif skewness < -0.5:
    st.info(
        "Распределение имеет левостороннюю "
        "асимметрию."
    )

else:
    st.info(
        "Распределение приблизительно симметрично "
        "по коэффициенту асимметрии."
    )

st.caption(
    "Источник: исторические модельные данные Open-Meteo."
)

st.caption("EcoBishkek | Статистический анализ")
