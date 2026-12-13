import streamlit as st
import plotly.express as px

from utils.style import apply_style
from utils.data_loader import load_data
from utils.labels import INDICATOR_NAMES


st.set_page_config(
    page_title="EcoBishkek",
    page_icon="🌿",
    layout="wide"
)


# ==========================================
# ГЛАВНАЯ СТРАНИЦА
# ==========================================

def home():

    apply_style()

    # Загрузка данных
    df = load_data()

    # Заголовок
    st.title("🌿 EcoBishkek")

    st.subheader(
        "Интеллектуальная система анализа и "
        "прогнозирования качества воздуха города Бишкек"
    )

    st.markdown("""
    EcoBishkek — аналитическая система, предназначенная
    для мониторинга, анализа и прогнозирования загрязнения
    атмосферного воздуха города Бишкек с использованием
    методов статистического анализа и машинного обучения.
    """)

    st.divider()

    # Основные показатели
    st.header("Общая информация")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Наблюдения",
        f"{len(df):,}".replace(",", " ")
    )

    col2.metric(
        "Период исследования",
        "3 года"
    )

    col3.metric(
        "Средняя концентрация частиц PM2.5",
        f"{df['pm2_5'].mean():.2f} мкг/м³"
    )

    col4.metric(
        "Средний американский индекс (US AQI)",
        f"{df['us_aqi'].mean():.1f}"
    )

    st.caption(
        "Период: "
        f"{df['time'].min():%d.%m.%Y} — "
        f"{df['time'].max():%d.%m.%Y}"
    )

    st.divider()

    # ==========================================
    # ДИНАМИКА КАЧЕСТВА ВОЗДУХА
    # ==========================================

    st.header("Динамика качества воздуха")

    daily = (
        df.set_index("time")[["pm2_5", "pm10", "us_aqi"]]
        .resample("D")
        .mean()
        .reset_index()
    )

    indicator = st.selectbox(
        "Выберите показатель",
        ["pm2_5", "pm10", "us_aqi"],
        format_func=lambda x: INDICATOR_NAMES.get(x, x)
    )

    fig = px.line(
        daily,
        x="time",
        y=indicator,
        labels={
            **INDICATOR_NAMES,
            "time": "Дата"
        },
        title="Среднесуточные значения за три года"
    )

    fig.update_traces(
        line_color="#16836B"
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.divider()

    # ==========================================
    # ВОЗМОЖНОСТИ СИСТЕМЫ
    # ==========================================

    st.header("Возможности системы")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.subheader("📊 Анализ данных")

        st.write("""
        - Статистический анализ
        - Корреляционный анализ
        - Анализ временных рядов
        - Сравнение загрязнения по годам
        - Анализ сезонности
        - Взаимосвязь загрязнения и погоды
        """)

        st.page_link(
            "pages/Анализ.py",
            label="Перейти к анализу",
            icon="📊"
        )

    with col2:

        st.subheader("🧠 Машинное обучение")

        st.write("""
        - Линейная регрессия
        - Логистическая регрессия
        - Классификация
        - KNN
        - Decision Tree
        - Random Forest
        - Кластеризация
        """)

        st.page_link(
            "pages/Машинное_обучение.py",
            label="Перейти к моделям",
            icon="🧠"
        )

    with col3:

        st.subheader("🔮 Прогнозирование")

        st.write("""
        - Линейная экстраполяция
        - Полиномиальная экстраполяция
        - Экспоненциальная экстраполяция
        - ARIMA
        - Наивный прогноз
        - История прогнозов
        """)

        st.page_link(
            "pages/Прогнозирование.py",
            label="Перейти к прогнозированию",
            icon="🔮"
        )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("🌍 Мониторинг")

        st.write(
            "Получение актуальных показателей "
            "качества воздуха из Open-Meteo и IQAir."
        )

        st.page_link(
            "pages/Мониторинг.py",
            label="Открыть мониторинг",
            icon="🌍"
        )

    with col2:

        st.subheader("📁 Набор данных")

        st.write(
            "Просмотр исторических экологических "
            "и метеорологических данных за три года."
        )

        st.page_link(
            "pages/Набор_данных.py",
            label="Открыть набор данных",
            icon="📁"
        )

    st.divider()

    # Источники данных
    st.header("Источники данных")

    st.info("""
    Open-Meteo — источник исторических модельных
    данных качества воздуха и метеорологических
    условий города Бишкек за три года.

    IQAir — дополнительный источник данных
    для текущего мониторинга качества воздуха.
    """)

    st.caption("EcoBishkek | Учебный проект • 2026")


# ==========================================
# НАВИГАЦИЯ
# ==========================================

navigation = st.navigation([

    st.Page(
        home,
        title="Главная",
        icon="🏠",
        default=True
    ),

    st.Page(
        "pages/Мониторинг.py",
        title="Мониторинг",
        icon="🌍",
        url_path="monitoring"
    ),

    st.Page(
        "pages/Набор_данных.py",
        title="Набор данных",
        icon="📁",
        url_path="dataset"
    ),

    st.Page(
        "pages/Анализ.py",
        title="Анализ",
        icon="📊",
        url_path="analysis"
    ),

    st.Page(
        "pages/Машинное_обучение.py",
        title="Машинное обучение",
        icon="🧠",
        url_path="machine-learning"
    ),

    st.Page(
        "pages/Прогнозирование.py",
        title="Прогнозирование",
        icon="🔮",
        url_path="forecasting"
    ),

    st.Page(
        "pages/О_проекте.py",
        title="О проекте",
        icon="ℹ️",
        url_path="about"
    )

])

navigation.run()