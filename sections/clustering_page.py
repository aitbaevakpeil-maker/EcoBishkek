
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from utils.style import apply_style
from utils.data_loader import load_data
from utils.labels import INDICATOR_NAMES

from utils.clustering import (
    prepare_clustering_data,
    train_clustering
)

st.title("🧩 Кластеризация качества воздуха")

st.write(
    "Выявление групп дней со схожими "
    "характеристиками загрязнения воздуха "
    "и погодных условий города Бишкек."
)

# Загрузка данных
df = load_data()

daily = prepare_clustering_data(df)

# Названия показателей на русском языке
feature_names = {
    key: INDICATOR_NAMES[key]
    for key in [
        "pm2_5",
        "pm10",
        "us_aqi",
        "carbon_monoxide",
        "nitrogen_dioxide",
        "sulphur_dioxide",
        "ozone",
        "temperature_2m",
        "relative_humidity_2m",
        "surface_pressure",
        "cloud_cover",
        "precipitation",
        "wind_speed_10m"
    ]
}

# Уточнение суточных показателей
feature_names.update({
    "us_aqi": "Средний американский индекс (US AQI)",
    "precipitation": "Осадки за сутки (мм)"
})

st.divider()

# Настройки кластеризации
st.header("Параметры кластеризации")

method = st.radio(
    "Метод кластеризации",
    [
        "K-Means",
        "Иерархическая"
    ]
)

features = st.multiselect(
    "Выберите признаки кластеризации",
    options=list(feature_names.keys()),
    default=[
        "pm2_5",
        "temperature_2m",
        "relative_humidity_2m",
        "wind_speed_10m"
    ],
    format_func=lambda x: feature_names[x]
)

if len(features) < 2:

    st.warning(
        "Выберите минимум два признака."
    )

    st.stop()

k = st.slider(
    "Количество кластеров K",
    min_value=2,
    max_value=8,
    value=3
)

st.caption(
    "Перед кластеризацией признаки "
    "стандартизируются с помощью StandardScaler."
)


# Кэширование результатов
@st.cache_data
def get_clusters(data, features, k, method):

    return train_clustering(
        data,
        features,
        k,
        method
    )


try:

    with st.spinner("Выполняется кластеризация..."):

        (
            clustered,
            centers,
            silhouette,
            evaluation
        ) = get_clusters(
            daily,
            features,
            k,
            method
        )

except ValueError as e:

    st.error(str(e))
    st.stop()

# Названия кластеров
clustered["Кластер"] = (
    "Кластер "
    + clustered["cluster"].astype(str)
)

centers["Кластер"] = (
    "Кластер "
    + centers["cluster"].astype(str)
)

palette = px.colors.qualitative.Plotly

cluster_colors = {
    f"Кластер {i}": palette[i]
    for i in range(k)
}

st.divider()

# Основные результаты
st.header("Результаты кластеризации")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Количество дней",
    len(clustered)
)

col2.metric(
    "Количество признаков",
    len(features)
)

col3.metric(
    "Количество кластеров",
    clustered["cluster"].nunique()
)

col4.metric(
    "Silhouette Score",
    f"{silhouette:.4f}"
)

if "pm2_5" not in features:

    st.info(
        "Концентрация частиц PM2.5 не участвует "
        "в формировании кластеров, но используется "
        "для их последующего анализа."
    )

st.divider()

# Диаграмма рассеяния
st.header("Визуализация кластеров")

col1, col2 = st.columns(2)

with col1:

    x_feature = st.selectbox(
        "Признак по оси X",
        options=features,
        index=(
            features.index("temperature_2m")
            if "temperature_2m" in features
            else 0
        ),
        format_func=lambda x: feature_names[x]
    )

with col2:

    y_options = [
        f for f in features
        if f != x_feature
    ]

    y_feature = st.selectbox(
        "Признак по оси Y",
        options=y_options,
        format_func=lambda x: feature_names[x]
    )

fig_clusters = px.scatter(
    clustered,
    x=x_feature,
    y=y_feature,
    color="Кластер",
    color_discrete_map=cluster_colors,
    hover_data=[
        "time",
        "pm2_5",
        "us_aqi"
    ],
    opacity=0.75,
    labels={
        **feature_names,
        "time": "Дата"
    },
    title=f"Распределение кластеров — {method}"
)

# Добавление центров кластеров
for _, center in centers.iterrows():

    fig_clusters.add_trace(
        go.Scatter(
            x=[center[x_feature]],
            y=[center[y_feature]],
            mode="markers",
            name=f"Центр {center['Кластер']}",
            marker=dict(
                symbol="x",
                size=18,
                color=cluster_colors[
                    center["Кластер"]
                ],
                line=dict(width=2)
            )
        )
    )

fig_clusters.update_layout(
    height=550
)

st.plotly_chart(
    fig_clusters,
    width="stretch"
)

st.caption(
    "Каждая точка соответствует одному дню. "
    "Цвет обозначает принадлежность к кластеру. "
    "Крестиками отмечены средние точки групп."
)

st.caption(
    "График показывает только два признака. "
    "При обучении используются все "
    "выбранные признаки."
)

st.divider()

# Распределение объектов
st.header("Количество дней в кластерах")

counts = (
    clustered.groupby("Кластер")
    .size()
    .reset_index(
        name="Количество дней"
    )
)

counts["Доля (%)"] = (
    counts["Количество дней"]
    / len(clustered) * 100
)

col1, col2 = st.columns(2)

with col1:

    fig_bar = px.bar(
        counts,
        x="Кластер",
        y="Количество дней",
        color="Кластер",
        color_discrete_map=cluster_colors,
        text_auto=True,
        title="Размеры кластеров"
    )

    st.plotly_chart(
        fig_bar,
        width="stretch"
    )

with col2:

    fig_pie = px.pie(
        counts,
        names="Кластер",
        values="Количество дней",
        color="Кластер",
        color_discrete_map=cluster_colors,
        hole=0.4,
        title="Доли кластеров"
    )

    st.plotly_chart(
        fig_pie,
        width="stretch"
    )

st.dataframe(
    counts.round(2),
    width="stretch",
    hide_index=True
)

st.divider()

# Центры кластеров
st.header("Центры кластеров")

center_table = centers[
    ["Кластер"] + features
].rename(
    columns=feature_names
)

st.dataframe(
    center_table.round(3),
    width="stretch",
    hide_index=True
)

st.caption(
    "Центры представлены в исходных "
    "единицах измерения."
)

st.divider()

# Характеристики загрязнения
st.header("Характеристики каждого кластера")

profile_columns = [
    "pm2_5",
    "pm10",
    "us_aqi",
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m"
]

profiles = (
    clustered.groupby("Кластер")[
        profile_columns
    ]
    .mean()
    .reset_index()
)

st.dataframe(
    profiles.rename(
        columns=feature_names
    ).round(2),
    width="stretch",
    hide_index=True
)

indicator = st.selectbox(
    "Показатель для сравнения кластеров",
    options=profile_columns,
    format_func=lambda x: feature_names[x]
)

fig_profiles = px.bar(
    profiles,
    x="Кластер",
    y=indicator,
    color="Кластер",
    color_discrete_map=cluster_colors,
    text_auto=".2f",
    labels=feature_names,
    title="Средние характеристики кластеров"
)

st.plotly_chart(
    fig_profiles,
    width="stretch"
)

# Диаграмма размаха по кластерам
fig_box = px.box(
    clustered,
    x="Кластер",
    y=indicator,
    color="Кластер",
    color_discrete_map=cluster_colors,
    labels=feature_names,
    title="Распределение показателя по кластерам"
)

st.plotly_chart(
    fig_box,
    width="stretch"
)

# Автоматические выводы
st.subheader("Интерпретация кластеров")

ordered = profiles.sort_values("pm2_5")

lowest = ordered.iloc[0]
highest = ordered.iloc[-1]

st.write(
    f"**{lowest['Кластер']}** имеет "
    f"наименьшую среднюю концентрацию частиц PM2.5 — "
    f"**{lowest['pm2_5']:.2f} мкг/м³**."
)

st.write(
    f"**{highest['Кластер']}** имеет "
    f"наибольшую среднюю концентрацию частиц PM2.5 — "
    f"**{highest['pm2_5']:.2f} мкг/м³**."
)

for _, row in ordered.iterrows():

    with st.expander(row["Кластер"]):

        st.write(
            f"Средняя концентрация частиц PM2.5: "
            f"**{row['pm2_5']:.2f} мкг/м³**"
        )

        st.write(
            f"Средний американский индекс (US AQI): "
            f"**{row['us_aqi']:.2f}**"
        )

        st.write(
            f"Средняя температура воздуха: "
            f"**{row['temperature_2m']:.2f} °C**"
        )

        st.write(
            f"Средняя влажность воздуха: "
            f"**{row['relative_humidity_2m']:.2f}%**"
        )

        st.write(
            f"Средняя скорость ветра: "
            f"**{row['wind_speed_10m']:.2f} км/ч**"
        )

st.caption(
    "Номера кластеров условны. "
    "Они не соответствуют официальным "
    "категориям качества воздуха."
)

st.divider()

# Оценка качества кластеризации
st.header("Оценка качества кластеризации")

st.subheader("Метод силуэта")

st.write(
    "Коэффициент силуэта характеризует "
    "компактность кластеров и степень "
    "их отделённости друг от друга."
)

if not evaluation.empty:

    fig_silhouette = px.line(
        evaluation,
        x="Количество кластеров",
        y="Silhouette",
        markers=True,
        title="Коэффициент силуэта для разных K",
        color_discrete_sequence=["#16836B"]
    )

    fig_silhouette.update_xaxes(dtick=1)

    fig_silhouette.add_vline(
        x=k,
        line_color="gray",
        line_dash="dash"
    )

    st.plotly_chart(
        fig_silhouette,
        width="stretch"
    )

    best = evaluation.loc[
        evaluation["Silhouette"].idxmax()
    ]

    st.info(
        "Максимальный коэффициент силуэта "
        "среди исследованных вариантов "
        f"получен при K = "
        f"{int(best['Количество кластеров'])}. "
        f"Silhouette = {best['Silhouette']:.4f}."
    )

# Метод локтя
if (
    method == "K-Means"
    and "Inertia" in evaluation.columns
):

    st.subheader("Метод локтя — Elbow Method")

    fig_elbow = px.line(
        evaluation,
        x="Количество кластеров",
        y="Inertia",
        markers=True,
        title="Метод локтя",
        color_discrete_sequence=["#E85D04"]
    )

    fig_elbow.update_xaxes(dtick=1)

    st.plotly_chart(
        fig_elbow,
        width="stretch"
    )

    st.caption(
        "Предпочтительное количество кластеров "
        "можно определить по участку, "
        "где дальнейшее увеличение K "
        "даёт небольшое уменьшение Inertia."
    )

with st.expander("Таблица оценки качества"):

    st.dataframe(
        evaluation.round(4),
        width="stretch",
        hide_index=True
    )

st.divider()

# Кластеризация во времени
st.header("Распределение кластеров во времени")

fig_time = px.scatter(
    clustered,
    x="time",
    y="pm2_5",
    color="Кластер",
    color_discrete_map=cluster_colors,
    labels={
        **feature_names,
        "time": "Дата"
    },
    title="Принадлежность дней к кластерам"
)

st.plotly_chart(
    fig_time,
    width="stretch"
)

# Анализ сезонности кластеров
st.subheader("Кластеры по временам года")

seasons = {
    12: "Зима",
    1: "Зима",
    2: "Зима",
    3: "Весна",
    4: "Весна",
    5: "Весна",
    6: "Лето",
    7: "Лето",
    8: "Лето",
    9: "Осень",
    10: "Осень",
    11: "Осень"
}

clustered["Сезон"] = (
    clustered["time"]
    .dt.month
    .map(seasons)
)

season_counts = (
    clustered.groupby(
        ["Сезон", "Кластер"]
    )
    .size()
    .reset_index(
        name="Количество дней"
    )
)

fig_season = px.bar(
    season_counts,
    x="Сезон",
    y="Количество дней",
    color="Кластер",
    color_discrete_map=cluster_colors,
    barmode="stack",
    category_orders={
        "Сезон": [
            "Зима",
            "Весна",
            "Лето",
            "Осень"
        ]
    },
    title="Распределение кластеров по сезонам"
)

st.plotly_chart(
    fig_season,
    width="stretch"
)

st.divider()

# Таблица результатов
st.header("Результаты кластеризации")

results = clustered[
    ["time"] + features + ["Кластер"]
].rename(
    columns={
        "time": "Дата",
        **feature_names
    }
)

st.dataframe(
    results.round(3),
    width="stretch",
    hide_index=True
)

st.download_button(
    "📥 Скачать результаты кластеризации",
    data=results.to_csv(
        index=False
    ).encode("utf-8-sig"),
    file_name="clustering_results.csv",
    mime="text/csv"
)

st.divider()

# Математическая часть
with st.expander("Математические основы"):

    st.subheader("Стандартизация")

    st.latex(
        r"z=\frac{x-\mu}{\sigma}"
    )

    st.subheader("Евклидово расстояние")

    st.latex(
        r"d(x,y)=\sqrt{"
        r"\sum_{i=1}^{n}(x_i-y_i)^2}"
    )

    st.subheader("Центроид кластера")

    st.latex(
        r"\mu_k=\frac{1}{|C_k|}"
        r"\sum_{x_i\in C_k}x_i"
    )

    st.subheader("Целевая функция K-Means")

    st.latex(
        r"J=\sum_{k=1}^{K}"
        r"\sum_{x_i\in C_k}"
        r"\|x_i-\mu_k\|^2"
        r"\rightarrow\min"
    )

    st.subheader("Коэффициент силуэта")

    st.latex(
        r"s(i)=\frac{b(i)-a(i)}"
        r"{\max(a(i),b(i))}"
    )

    st.write("""
    - a(i) — среднее расстояние до объектов
      собственного кластера.
    - b(i) — минимальное среднее расстояние
      до объектов другого кластера.
    """)

    st.subheader("Иерархическая кластеризация")

    st.write(
        "Каждый объект первоначально образует "
        "отдельный кластер. Затем кластеры "
        "последовательно объединяются."
    )

    st.write(
        "Метод Уорда объединяет группы так, "
        "чтобы минимизировать увеличение "
        "внутрикластерной суммы квадратов."
    )

st.info(
    "Кластеризация выполнена на исторических "
    "модельных данных Open-Meteo за три года."
)

st.caption(
    "EcoBishkek | Кластеризация"
)
