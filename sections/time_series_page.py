
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from utils.style import apply_style
from utils.labels import INDICATOR_NAMES
from plotly.subplots import make_subplots

from utils.data_loader import load_data

from utils.time_series import (
    prepare_time_series,
    moving_average,
    exponential_smoothing,
    calculate_trend,
    decompose_series,
    calculate_autocorrelation
)

st.title("📅 Анализ временных рядов")

st.write(
    "Исследование динамики, тренда, сезонности "
    "и колеблемости загрязнения воздуха Бишкека."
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

# ==========================================
# СРАВНЕНИЕ КАЧЕСТВА ВОЗДУХА ПО ГОДАМ
# ==========================================

st.header("📊 Сравнение качества воздуха по годам")

st.write(
    "Сравнение уровня загрязнения атмосферного "
    "воздуха Бишкека за три полных годовых периода."
)

periods = [
    ("2023–2024", "2023-12-10", "2024-12-10"),
    ("2024–2025", "2024-12-10", "2025-12-10"),
    ("2025–2026", "2025-12-10", "2026-12-10")
]

annual_results = []

for period_name, period_start, period_end in periods:

    start = pd.Timestamp(period_start)
    end = pd.Timestamp(period_end)

    year_data = df[
        (df["time"] >= start)
        & (df["time"] < end)
    ].copy()

    columns = [
        "pm2_5",
        "pm10",
        "us_aqi"
    ]

    # Проверка полноты почасовых наблюдений
    expected_hours = pd.date_range(
        start=start,
        end=end,
        freq="h",
        inclusive="left"
    )

    if year_data["time"].duplicated().any():

        st.warning(
            f"Период {period_name} содержит "
            "повторяющиеся наблюдения."
        )

        continue

    year_data = (
        year_data
        .set_index("time")[columns]
        .reindex(expected_hours)
    )

    if year_data.isna().any().any():

        st.warning(
            f"Период {period_name} содержит "
            "пропущенные данные и исключён "
            "из сравнения."
        )

        continue

    # Максимальный US AQI за каждый день
    daily_aqi = (
        year_data["us_aqi"]
        .resample("D")
        .max()
    )

    total_days = len(daily_aqi)

    clean_days = int(
        (daily_aqi <= 50).sum()
    )

    polluted_days = int(
        (daily_aqi > 100).sum()
    )

    polluted_percent = (
        polluted_days / total_days * 100
    )

    annual_results.append({

        "Период": period_name,

        "Количество дней": total_days,

        "Средний PM2.5": (
            year_data["pm2_5"].mean()
        ),

        "Средний PM10": (
            year_data["pm10"].mean()
        ),

        "Средний US AQI": (
            year_data["us_aqi"].mean()
        ),

        "Максимальный US AQI": (
            year_data["us_aqi"].max()
        ),

        "Дни с хорошим воздухом": clean_days,

        "Дни с US AQI > 100": polluted_days,

        "Доля дней с US AQI > 100 (%)":
            polluted_percent

    })


annual = pd.DataFrame(annual_results)

if len(annual) < 2:

    st.warning(
        "Недостаточно полных годовых "
        "периодов для сравнения."
    )

else:

    st.caption(
        "2023–2024: 10.12.2023 — 09.12.2024 | "
        "2024–2025: 10.12.2024 — 09.12.2025 | "
        "2025–2026: 10.12.2025 — 09.12.2026"
    )

    st.subheader("Годовая статистика")

    st.dataframe(
        annual.round(2),
        width="stretch",
        hide_index=True
    )

    st.caption(
        "Концентрации PM2.5 и PM10 "
        "измеряются в мкг/м³. "
        "Средний US AQI рассчитан "
        "по почасовым значениям."
    )

    st.caption(
        "День считается днём с хорошим воздухом, "
        "если максимальный US AQI за сутки "
        "не превышает 50. "
        "День с повышенным загрязнением — "
        "если максимальный US AQI выше 100."
    )

    annual_indicators = {

        "Средний PM2.5":
            "Средняя концентрация PM2.5 (мкг/м³)",

        "Средний PM10":
            "Средняя концентрация PM10 (мкг/м³)",

        "Средний US AQI":
            "Средний американский индекс (US AQI)",

        "Максимальный US AQI":
            "Максимальный американский индекс (US AQI)",

        "Доля дней с US AQI > 100 (%)":
            "Доля дней с повышенным загрязнением (%)"

    }

    annual_indicator = st.selectbox(
        "Выберите показатель для сравнения по годам",
        options=list(annual_indicators.keys()),
        format_func=lambda x: annual_indicators[x],
        key="annual_air_quality_indicator"
    )

    # Определение минимального и максимального загрязнения
    min_value = annual[annual_indicator].min()

    max_value = annual[annual_indicator].max()

    best_periods = annual.loc[
        annual[annual_indicator] == min_value,
        "Период"
    ].tolist()

    worst_periods = annual.loc[
        annual[annual_indicator] == max_value,
        "Период"
    ].tolist()

    annual_plot = annual.copy()

    annual_plot["Цвет"] = annual_plot[
        annual_indicator
    ].apply(
        lambda value:
        "Одинаковое значение"
        if min_value == max_value
        else "Минимальное загрязнение"
        if value == min_value
        else "Максимальное загрязнение"
        if value == max_value
        else "Промежуточное значение"
    )

    # Столбчатая диаграмма
    fig_annual = px.bar(
        annual_plot,
        x="Период",
        y=annual_indicator,
        color="Цвет",
        text_auto=".2f",
        color_discrete_map={
            "Минимальное загрязнение": "#16836B",
            "Максимальное загрязнение": "#E85D04",
            "Промежуточное значение": "#3478D3",
            "Одинаковое значение": "#3478D3"
        },
        labels={
            annual_indicator:
                annual_indicators[annual_indicator]
        },
        title="Сравнение качества воздуха по годам"
    )

    fig_annual.update_layout(
        height=450,
        showlegend=False,
        xaxis_title="Годовой период",
        yaxis_title=(
            annual_indicators[annual_indicator]
        )
    )

    st.plotly_chart(
        fig_annual,
        width="stretch"
    )

    # Карточки минимального и максимального загрязнения
    col1, col2 = st.columns(2)

    col1.metric(
        "Период с минимальным загрязнением",
        ", ".join(best_periods),
        f"{min_value:.2f}",
        delta_color="off"
    )

    col2.metric(
        "Период с максимальным загрязнением",
        ", ".join(worst_periods),
        f"{max_value:.2f}",
        delta_color="off"
    )

    if min_value == max_value:

        st.info(
            "По выбранному показателю "
            "все исследуемые периоды "
            "имеют одинаковое значение."
        )

    else:

        st.success(
            f"По показателю "
            f"«{annual_indicators[annual_indicator]}» "
            f"наименьшее загрязнение наблюдалось "
            f"в периоде: {', '.join(best_periods)}. "
            f"Значение: {min_value:.2f}."
        )

        st.warning(
            f"Наибольшее загрязнение "
            f"по выбранному показателю "
            f"наблюдалось в периоде: "
            f"{', '.join(worst_periods)}. "
            f"Значение: {max_value:.2f}."
        )

    # Динамика загрязнения по годам
    st.subheader("Динамика загрязнения по годам")

    fig_annual_trend = px.line(
        annual,
        x="Период",
        y=annual_indicator,
        markers=True,
        text=annual_indicator,
        labels={
            annual_indicator:
                annual_indicators[annual_indicator]
        },
        title="Изменение показателя по годовым периодам",
        color_discrete_sequence=["#16836B"]
    )

    fig_annual_trend.update_traces(
        texttemplate="%{y:.2f}",
        textposition="top center",
        line=dict(width=3),
        marker=dict(size=12)
    )

    fig_annual_trend.update_layout(
        height=400,
        xaxis_title="Годовой период",
        yaxis_title=(
            annual_indicators[annual_indicator]
        )
    )

    st.plotly_chart(
        fig_annual_trend,
        width="stretch"
    )

    # Изменение загрязнения за три года
    st.subheader("Изменение загрязнения за три года")

    if len(annual) == 3:

        first_value = annual.iloc[0][annual_indicator]

        middle_value = annual.iloc[1][annual_indicator]

        last_value = annual.iloc[2][annual_indicator]

        difference = last_value - first_value

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "2023–2024",
            f"{first_value:.2f}"
        )

        col2.metric(
            "2024–2025",
            f"{middle_value:.2f}"
        )

        col3.metric(
            "2025–2026",
            f"{last_value:.2f}"
        )

        if first_value > 0:

            change_percent = (
                difference / first_value * 100
            )

            st.metric(
                "Относительное изменение "
                "между первым и последним периодом",
                f"{change_percent:+.2f}%"
            )

            if change_percent < 0:

                st.success(
                    f"В последнем годовом периоде "
                    f"выбранный показатель снизился "
                    f"на {abs(change_percent):.2f}% "
                    f"по сравнению с первым периодом."
                )

            elif change_percent > 0:

                st.warning(
                    f"В последнем годовом периоде "
                    f"выбранный показатель увеличился "
                    f"на {change_percent:.2f}% "
                    f"по сравнению с первым периодом."
                )

            else:

                st.info(
                    "Значения первого и последнего "
                    "годовых периодов совпадают."
                )

        else:

            st.info(
                f"Абсолютное изменение: "
                f"{difference:+.2f}. "
                "Процентное изменение невозможно "
                "рассчитать, так как начальное "
                "значение равно нулю."
            )

        # Определение общей динамики
        annual_values = annual[annual_indicator]

        if annual_values.nunique() == 1:

            st.info(
                "Показатель остаётся неизменным "
                "во всех трёх периодах."
            )

        elif annual_values.is_monotonic_decreasing:

            st.success(
                "Наблюдается последовательное "
                "снижение выбранного показателя."
            )

        elif annual_values.is_monotonic_increasing:

            st.warning(
                "Наблюдается последовательное "
                "увеличение выбранного показателя."
            )

        else:

            st.info(
                "Показатель изменяется неравномерно: "
                "наблюдаются периоды увеличения "
                "и уменьшения загрязнения."
            )

    else:

        st.info(
            "Для оценки изменений за три года "
            "необходимы три полных периода."
        )

    # Сравнение количества дней
    st.subheader("Количество дней по качеству воздуха")

    annual_days = annual.copy()

    annual_days["Дни с умеренным воздухом"] = (
        annual_days["Количество дней"]
        - annual_days["Дни с хорошим воздухом"]
        - annual_days["Дни с US AQI > 100"]
    )

    fig_annual_days = px.bar(
        annual_days,
        x="Период",
        y=[
            "Дни с хорошим воздухом",
            "Дни с умеренным воздухом",
            "Дни с US AQI > 100"
        ],
        barmode="group",
        text_auto=True,
        color_discrete_map={
            "Дни с хорошим воздухом": "#16836B",
            "Дни с умеренным воздухом": "#EAB308",
            "Дни с US AQI > 100": "#E85D04"
        },
        labels={
            "value": "Количество дней",
            "variable": "Категория"
        },
        title="Распределение дней по качеству воздуха"
    )

    fig_annual_days.update_layout(
        height=450,
        xaxis_title="Годовой период",
        yaxis_title="Количество дней"
    )

    st.plotly_chart(
        fig_annual_days,
        width="stretch"
    )

    # Сравнение долей дней
    st.subheader("Доля дней с повышенным загрязнением")

    fig_annual_percent = px.bar(
        annual,
        x="Период",
        y="Доля дней с US AQI > 100 (%)",
        color="Доля дней с US AQI > 100 (%)",
        color_continuous_scale="YlOrRd",
        text_auto=".2f",
        title="Процент дней с US AQI выше 100"
    )

    fig_annual_percent.update_layout(
        height=400,
        xaxis_title="Годовой период",
        yaxis_title="Доля дней (%)"
    )

    st.plotly_chart(
        fig_annual_percent,
        width="stretch"
    )

    st.caption(
        "Сравнение долей дней учитывает, "
        "что первый годовой период содержит "
        "366 дней, а остальные — 365 дней."
    )

    # Итоговый вывод
    st.subheader("Итоговый вывод по годам")

    for metric in [
        "Средний PM2.5",
        "Средний PM10",
        "Средний US AQI"
    ]:

        minimum = annual[metric].min()

        best = annual.loc[
            annual[metric] == minimum,
            "Период"
        ].tolist()

        st.write(
            f"**{annual_indicators[metric]}:** "
            f"минимальное значение наблюдалось "
            f"в периоде {', '.join(best)} — "
            f"{minimum:.2f}."
        )

    st.info(
        "Чем ниже средняя концентрация PM2.5, "
        "PM10 и средний US AQI, тем лучше "
        "качество воздуха по соответствующему "
        "показателю. Результаты разных "
        "показателей могут различаться."
    )

    st.download_button(
        "📥 Скачать годовую статистику",
        data=annual_days.round(4).to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="annual_air_quality.csv",
        mime="text/csv",
        key="download_annual_statistics"
    )

    st.caption(
        "Годовое сравнение выполняется "
        "по всему историческому датасету "
        "независимо от фильтров остальных "
        "разделов страницы."
    )

    st.caption(
        "Выводы основаны на исторических "
        "модельных данных Open-Meteo "
        "и не являются непосредственными "
        "измерениями всех станций Бишкека."
    )

st.divider()

# ==========================================
# ПАРАМЕТРЫ АНАЛИЗА
# ==========================================

st.header("Параметры исследования")

col1, col2 = st.columns(2)

with col1:

    indicator = st.selectbox(
        "Исследуемый показатель",
        options=list(indicators.keys()),
        format_func=lambda x: indicators[x]
    )

with col2:

    frequency_name = st.selectbox(
        "Периодичность временного ряда",
        [
            "Почасовая",
            "Суточная",
            "Месячная"
        ],
        index=1
    )

frequencies = {
    "Почасовая": "h",
    "Суточная": "D",
    "Месячная": "MS"
}

frequency = frequencies[frequency_name]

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

filtered = df[
    (df["time"].dt.date >= start_date)
    & (df["time"].dt.date <= end_date)
].copy()

if filtered.empty:

    st.warning("Данные отсутствуют.")

    st.stop()

# Формирование временного ряда
series = prepare_time_series(
    filtered,
    indicator,
    frequency
)

if len(series) < 3:

    st.warning(
        "Для анализа необходимо "
        "минимум три наблюдения."
    )

    st.stop()

if series.isna().any():

    st.warning(
        "Временной ряд содержит пропуски. "
        "Необходимо предварительно восстановить их."
    )

    st.stop()

st.divider()

# ==========================================
# ХАРАКТЕРИСТИКИ ВРЕМЕННОГО РЯДА
# ==========================================

st.header("Характеристики временного ряда")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Количество уровней",
    len(series)
)

col2.metric(
    "Среднее значение",
    f"{series.mean():.2f}"
)

col3.metric(
    "Минимум",
    f"{series.min():.2f}"
)

col4.metric(
    "Максимум",
    f"{series.max():.2f}"
)

st.write(
    f"Периодичность: **{frequency_name}**"
)

st.write(
    "Тип ряда: **полный временной ряд** "
    "с равными интервалами наблюдений "
    "и без пропущенных уровней."
)

st.caption(
    "Для агрегированных месячных значений "
    "интервалы соответствуют календарным месяцам. "
    "Первый и последний месяцы могут быть неполными."
)

# ==========================================
# ИСХОДНЫЙ ВРЕМЕННОЙ РЯД
# ==========================================

st.header("Исходный временной ряд")

fig_original = go.Figure()

fig_original.add_trace(
    go.Scatter(
        x=series.index,
        y=series.values,
        mode="lines",
        name=indicators[indicator],
        line=dict(color="#16836B")
    )
)

fig_original.update_layout(
    title="Динамика загрязнения воздуха",
    xaxis_title="Дата",
    yaxis_title=indicators[indicator],
    height=450
)

fig_original.update_xaxes(
    rangeslider_visible=True
)

st.plotly_chart(
    fig_original,
    width="stretch"
)

st.divider()

# ==========================================
# СГЛАЖИВАНИЕ ВРЕМЕННОГО РЯДА
# ==========================================

st.header("Сглаживание временного ряда")

col1, col2 = st.columns(2)

with col1:

    window = st.slider(
        "Окно скользящего среднего",
        min_value=2,
        max_value=min(90, len(series)),
        value=min(7, len(series))
    )

with col2:

    alpha = st.slider(
        "Коэффициент сглаживания α",
        min_value=0.01,
        max_value=1.0,
        value=0.2,
        step=0.01
    )

ma = moving_average(
    series,
    window
)

ema = exponential_smoothing(
    series,
    alpha
)

fig_smoothing = go.Figure()

fig_smoothing.add_trace(
    go.Scatter(
        x=series.index,
        y=series.values,
        name="Исходный ряд",
        line=dict(
            color="#A0A0A0",
            width=1
        )
    )
)

fig_smoothing.add_trace(
    go.Scatter(
        x=ma.index,
        y=ma.values,
        name=f"Скользящее среднее ({window})",
        line=dict(
            color="#16836B",
            width=3
        )
    )
)

fig_smoothing.add_trace(
    go.Scatter(
        x=ema.index,
        y=ema.values,
        name=f"Экспоненциальное сглаживание ({alpha})",
        line=dict(
            color="#E85D04",
            width=2
        )
    )
)

fig_smoothing.update_layout(
    title="Сравнение методов сглаживания",
    xaxis_title="Дата",
    yaxis_title=indicators[indicator],
    height=500
)

st.plotly_chart(
    fig_smoothing,
    width="stretch"
)

st.caption(
    "Сглаживание уменьшает влияние "
    "кратковременных колебаний и помогает "
    "увидеть общую динамику показателя."
)

st.divider()

# ==========================================
# АНАЛИЗ ТРЕНДА
# ==========================================

st.header("Анализ основной тенденции — тренда")

trend, slope = calculate_trend(series)

fig_trend = go.Figure()

fig_trend.add_trace(
    go.Scatter(
        x=series.index,
        y=series.values,
        name="Исходный ряд",
        line=dict(
            color="#16836B",
            width=1
        )
    )
)

fig_trend.add_trace(
    go.Scatter(
        x=trend.index,
        y=trend.values,
        name="Линейный тренд",
        line=dict(
            color="#E85D04",
            width=3
        )
    )
)

fig_trend.update_layout(
    title="Основная тенденция временного ряда",
    xaxis_title="Дата",
    yaxis_title=indicators[indicator],
    height=450
)

st.plotly_chart(
    fig_trend,
    width="stretch"
)

st.metric(
    "Коэффициент наклона тренда",
    f"{slope:.6f}"
)

if slope > 1e-10:

    st.info(
        "Линейный тренд показывает "
        "тенденцию увеличения показателя."
    )

elif slope < -1e-10:

    st.info(
        "Линейный тренд показывает "
        "тенденцию уменьшения показателя."
    )

else:

    st.info(
        "Линейный тренд близок к горизонтальному."
    )

st.caption(
    "Направление тренда само по себе "
    "не доказывает статистическую значимость "
    "изменений."
)

# Колеблемость
residuals = series - trend

volatility = residuals.std(ddof=0)

st.metric(
    "Колеблемость относительно тренда",
    f"{volatility:.4f}"
)

st.caption(
    "Колеблемость рассчитана как стандартное "
    "отклонение значений от линейного тренда."
)

st.divider()

# ==========================================
# ДЕКОМПОЗИЦИЯ ВРЕМЕННОГО РЯДА
# ==========================================

st.header("Декомпозиция временного ряда")

period_options = {
    "Почасовая": {
        "Суточная сезонность (24 часа)": 24,
        "Недельная сезонность (168 часов)": 168
    },

    "Суточная": {
        "Недельная сезонность (7 дней)": 7,
        "Годовая сезонность (365 дней)": 365
    },

    "Месячная": {
        "Годовая сезонность (12 месяцев)": 12
    }
}

available_periods = period_options[frequency_name]

period_name = st.selectbox(
    "Период сезонности",
    options=list(available_periods.keys()),
    key=f"seasonal_period_{frequency}"
)

period = available_periods[period_name]

model_name = st.radio(
    "Тип сезонной модели",
    [
        "Аддитивная",
        "Мультипликативная"
    ]
)

model_type = (
    "additive"
    if model_name == "Аддитивная"
    else "multiplicative"
)

if len(series) < 2 * period:

    st.warning(
        f"Для декомпозиции необходимо "
        f"минимум {2 * period} наблюдений."
    )

elif (
    model_type == "multiplicative"
    and (series <= 0).any()
):

    st.warning(
        "Мультипликативная модель требует "
        "строго положительных значений."
    )

else:

    decomposition = decompose_series(
        series,
        period,
        model_type
    )

    fig_decomposition = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        subplot_titles=[
            "Исходный временной ряд",
            "Тренд",
            "Сезонная составляющая",
            "Остаток"
        ],
        vertical_spacing=0.08
    )

    components = [
        decomposition.observed,
        decomposition.trend,
        decomposition.seasonal,
        decomposition.resid
    ]

    colors = [
        "#16836B",
        "#3478D3",
        "#E85D04",
        "#9670C9"
    ]

    for i, component in enumerate(components):

        fig_decomposition.add_trace(
            go.Scatter(
                x=component.index,
                y=component.values,
                mode="lines",
                line=dict(
                    color=colors[i],
                    width=1.5
                )
            ),
            row=i + 1,
            col=1
        )

    fig_decomposition.update_layout(
        height=850,
        showlegend=False,
        title="Компоненты временного ряда"
    )

    st.plotly_chart(
        fig_decomposition,
        width="stretch"
    )

    if model_type == "additive":

        st.latex(
            r"Y(t)=T(t)+S(t)+R(t)"
        )

    else:

        st.latex(
            r"Y(t)=T(t)\cdot S(t)\cdot R(t)"
        )

st.divider()

# ==========================================
# СЕЗОННОСТЬ ЗАГРЯЗНЕНИЯ
# ==========================================

st.header("Сезонность загрязнения")

filtered["month"] = filtered["time"].dt.month

month_names = {
    1: "Январь",
    2: "Февраль",
    3: "Март",
    4: "Апрель",
    5: "Май",
    6: "Июнь",
    7: "Июль",
    8: "Август",
    9: "Сентябрь",
    10: "Октябрь",
    11: "Ноябрь",
    12: "Декабрь"
}

monthly = (
    filtered.groupby("month")[indicator]
    .mean()
    .reset_index()
)

monthly["Месяц"] = monthly["month"].map(
    month_names
)

fig_month = px.bar(
    monthly,
    x="Месяц",
    y=indicator,
    color=indicator,
    color_continuous_scale="YlOrRd",
    text_auto=".2f",
    labels=INDICATOR_NAMES,
    title="Среднее загрязнение по месяцам года"
)

st.plotly_chart(
    fig_month,
    width="stretch"
)

worst_month = monthly.loc[
    monthly[indicator].idxmax()
]

best_month = monthly.loc[
    monthly[indicator].idxmin()
]

col1, col2 = st.columns(2)

col1.metric(
    "Месяц с максимальным средним",
    worst_month["Месяц"],
    f"{worst_month[indicator]:.2f}",
    delta_color="off"
)

col2.metric(
    "Месяц с минимальным средним",
    best_month["Месяц"],
    f"{best_month[indicator]:.2f}",
    delta_color="off"
)

# ==========================================
# СРАВНЕНИЕ ВРЕМЁН ГОДА
# ==========================================

st.subheader("Сравнение времён года")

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

filtered["season"] = filtered["month"].map(
    seasons
)

seasonal = (
    filtered.groupby("season")[indicator]
    .mean()
    .reindex([
        "Зима",
        "Весна",
        "Лето",
        "Осень"
    ])
    .dropna()
    .reset_index()
)

fig_season = px.bar(
    seasonal,
    x="season",
    y=indicator,
    color="season",
    text_auto=".2f",
    color_discrete_map={
        "Зима": "#3478D3",
        "Весна": "#16836B",
        "Лето": "#EAB308",
        "Осень": "#E85D04"
    },
    labels={
        **INDICATOR_NAMES,
        "season": "Время года"
    },
    title="Средние показатели по временам года"
)

st.plotly_chart(
    fig_season,
    width="stretch"
)

st.caption(
    "Средние значения рассчитаны только "
    "по выбранному периоду наблюдений."
)

st.divider()

# ==========================================
# ПОЧАСОВАЯ ДИНАМИКА
# ==========================================

st.header("Загрязнение по часам суток")

filtered["hour"] = filtered["time"].dt.hour

hourly = (
    filtered.groupby("hour")[indicator]
    .mean()
    .reset_index()
)

fig_hour = px.line(
    hourly,
    x="hour",
    y=indicator,
    markers=True,
    labels={
        **INDICATOR_NAMES,
        "hour": "Час суток"
    },
    title="Средняя суточная динамика загрязнения",
    color_discrete_sequence=["#16836B"]
)

fig_hour.update_xaxes(
    dtick=1
)

st.plotly_chart(
    fig_hour,
    width="stretch"
)

worst_hour = hourly.loc[
    hourly[indicator].idxmax()
]

st.metric(
    "Час с максимальным средним значением",
    f"{int(worst_hour['hour']):02d}:00"
)

st.divider()

# ==========================================
# АВТОКОРРЕЛЯЦИОННЫЙ АНАЛИЗ
# ==========================================

st.header("Автокорреляция временного ряда")

st.write(
    "Автокорреляция показывает связь "
    "между значениями одного временного "
    "ряда с различными временными сдвигами."
)

max_lags = st.slider(
    "Максимальное количество лагов",
    min_value=1,
    max_value=min(365, len(series) - 1),
    value=min(30, len(series) - 1)
)

if series.nunique() < 2:

    st.warning(
        "Автокорреляция не определяется "
        "для постоянного временного ряда."
    )

else:

    acf_data = calculate_autocorrelation(
        series,
        max_lags
    )

    fig_acf = px.bar(
        acf_data,
        x="Лаг",
        y="Автокорреляция",
        title="Автокорреляционная функция (ACF)",
        color_discrete_sequence=["#16836B"]
    )

    fig_acf.add_hline(
        y=0,
        line_color="gray"
    )

    fig_acf.update_layout(
        yaxis_range=[-1, 1],
        height=400
    )

    st.plotly_chart(
        fig_acf,
        width="stretch"
    )

    st.caption(
        "Лаг 1 означает связь с предыдущим "
        "наблюдением, лаг 2 — со значением "
        "через два временных интервала."
    )

st.divider()

# ==========================================
# РЕЗУЛЬТАТЫ АНАЛИЗА
# ==========================================

st.header("Результаты анализа")

results = pd.DataFrame({

    "Дата": series.index,

    "Исходное значение": series.values,

    "Скользящее среднее": ma.values,

    "Экспоненциальное сглаживание": ema.values,

    "Тренд": trend.values,

    "Остаток относительно тренда": residuals.values

})

with st.expander("Показать таблицу результатов"):

    st.dataframe(
        results.round(4),
        width="stretch",
        hide_index=True
    )

st.download_button(
    "📥 Скачать результаты анализа",
    data=results.to_csv(
        index=False
    ).encode("utf-8-sig"),
    file_name="time_series_analysis.csv",
    mime="text/csv"
)

# ==========================================
# МАТЕМАТИЧЕСКИЕ ФОРМУЛЫ
# ==========================================

with st.expander("Математические формулы"):

    st.subheader("Среднее загрязнение за год")

    st.latex(
        r"\bar{x}=\frac{1}{n}"
        r"\sum_{i=1}^{n}x_i"
    )

    st.subheader("Процент изменения загрязнения")

    st.latex(
        r"P=\frac{X_{last}-X_{first}}"
        r"{X_{first}}\cdot100\%"
    )

    st.write(
        "Отрицательное значение показывает "
        "снижение выбранного показателя, "
        "положительное — увеличение."
    )

    st.subheader("Доля дней с повышенным загрязнением")

    st.latex(
        r"D=\frac{N_{AQI>100}}{N_{total}}"
        r"\cdot100\%"
    )

    st.subheader("Скользящее среднее")

    st.latex(
        r"MA_t=\frac{1}{k}"
        r"\sum_{i=0}^{k-1}Y_{t-i}"
    )

    st.subheader("Экспоненциальное сглаживание")

    st.latex(
        r"E_t=\alpha Y_t+(1-\alpha)E_{t-1}"
    )

    st.subheader("Линейный тренд")

    st.latex(
        r"T_t=a+bt"
    )

    st.subheader("Аддитивная модель")

    st.latex(
        r"Y(t)=T(t)+S(t)+R(t)"
    )

    st.subheader("Мультипликативная модель")

    st.latex(
        r"Y(t)=T(t)\cdot S(t)\cdot R(t)"
    )

st.info(
    "Анализ выполнен на основе исторических "
    "модельных данных качества воздуха "
    "города Бишкек из Open-Meteo."
)

st.caption("EcoBishkek | Анализ временных рядов")
