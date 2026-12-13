
import streamlit as st
import pandas as pd

from utils.data_loader import load_data
from utils.air_quality import get_aqi_category
from utils.style import apply_style
from utils.labels import INDICATOR_NAMES


st.set_page_config(
    page_title="Набор данных | EcoBishkek",
    page_icon="📋",
    layout="wide"
)

apply_style()

st.title("📋 Набор данных")

st.write(
    "Исторические данные загрязнения атмосферного "
    "воздуха и погодных условий города Бишкек."
)

# Загрузка данных
df = load_data()

# Добавление категории качества воздуха
df["category"] = df["us_aqi"].apply(
    lambda x: get_aqi_category(x)[0]
    if pd.notna(x) else "Нет данных"
)

# Названия показателей на русском языке
columns_names = {
    **INDICATOR_NAMES,
    "category": "Качество воздуха"
}

st.divider()

# Общая информация
st.header("Характеристики набора данных")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Количество строк", len(df))
col2.metric("Исходные столбцы", len(df.columns) - 1)
col3.metric("Пропущенные значения", df.isnull().sum().sum())
col4.metric("Дубликаты", df.duplicated().sum())

st.caption(
    f"Период исследования: "
    f"{df['time'].min():%d.%m.%Y} — "
    f"{df['time'].max():%d.%m.%Y}"
)

st.divider()

# Фильтрация
st.header("Фильтрация данных")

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
    st.error("Начальная дата не может быть позже конечной.")
    st.stop()

# Выбор категории
categories = st.multiselect(
    "Категории качества воздуха",
    options=df["category"].unique().tolist(),
    default=df["category"].unique().tolist()
)

# Выбор столбцов
selected_columns = st.multiselect(
    "Выберите отображаемые показатели",
    options=list(df.columns),
    default=[
        "time",
        "pm2_5",
        "pm10",
        "us_aqi",
        "temperature_2m",
        "relative_humidity_2m",
        "wind_speed_10m",
        "category"
    ],
    format_func=lambda x: columns_names.get(x, x)
)

# Применение фильтров
filtered = df[
    (df["time"].dt.date >= start_date)
    & (df["time"].dt.date <= end_date)
    & (df["category"].isin(categories))
]

st.divider()

# Результаты фильтрации
st.header("Результаты")

col1, col2 = st.columns(2)

col1.metric("Найдено записей", len(filtered))

col2.metric(
    "Доля от всех данных",
    f"{len(filtered) / len(df) * 100:.2f}%"
)

if filtered.empty:
    st.warning("По выбранным параметрам данные не найдены.")
    st.stop()

if not selected_columns:
    st.warning("Выберите хотя бы один показатель.")
    st.stop()

# Отображение таблицы
display_df = filtered[selected_columns].rename(
    columns=columns_names
)

st.dataframe(
    display_df,
    width="stretch",
    hide_index=True,
    height=500
)

# Скачивание данных
csv = filtered[selected_columns].to_csv(
    index=False
).encode("utf-8-sig")

st.download_button(
    label="📥 Скачать отфильтрованные данные CSV",
    data=csv,
    file_name="bishkek_filtered_data.csv",
    mime="text/csv"
)

st.divider()

# Проверка качества данных
st.header("Проверка качества данных")

missing = pd.DataFrame({
    "Показатель": [
        columns_names.get(col, col)
        for col in df.columns
    ],
    "Пропущенные значения": df.isnull().sum().values,
    "Доля пропусков (%)": (
        df.isnull().mean().values * 100
    ).round(2)
})

with st.expander("Показать информацию о пропусках"):
    st.dataframe(
        missing,
        width="stretch",
        hide_index=True
    )

if df.isnull().sum().sum() == 0:
    st.success("В исходном наборе данных пропусков нет.")
else:
    st.warning("В наборе данных обнаружены пропуски.")

st.info(
    "Источник исторических данных: Open-Meteo. "
    "Показатели загрязнения являются модельными "
    "оценками CAMS."
)

st.caption("EcoBishkek | Набор данных")
