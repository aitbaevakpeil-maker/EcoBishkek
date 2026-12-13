
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from utils.style import apply_style
from utils.labels import INDICATOR_NAMES
from utils.data_loader import load_data

from utils.weather_impact import (
    POLLUTION_FEATURES,
    WEATHER_FEATURES,
    WEATHER_TARGETS,
    prepare_hourly_data,
    calculate_weather_correlation,
    calculate_lag_correlation,
    train_weather_models
)


st.title(
    "🌦️ Взаимосвязь загрязнения воздуха и погоды"
)

st.write(
    "Исследование статистической и временной "
    "связи между загрязнением атмосферного "
    "воздуха и метеорологическими условиями "
    "города Бишкек."
)

st.info(
    "Цель исследования — определить, "
    "связано ли загрязнение воздуха "
    "с последующими изменениями погоды "
    "и улучшает ли оно прогноз "
    "метеорологических показателей."
)

# Загрузка данных
df = load_data()

try:

    data = prepare_hourly_data(df)

except ValueError as e:

    st.error(str(e))

    st.stop()

if len(data) < 100:

    st.warning(
        "Недостаточно данных для анализа."
    )

    st.stop()

# Обучающий период для исследования связей
split_time = data.index[
    int(len(data) * 0.8)
]

analysis_data = data[
    data.index < split_time
]

st.divider()

# Общая информация
st.header("Исходные данные исследования")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Почасовые наблюдения",
    f"{len(df):,}".replace(",", " ")
)

col2.metric(
    "Загрязняющие вещества",
    len(POLLUTION_FEATURES)
)

col3.metric(
    "Погодные факторы",
    len(WEATHER_FEATURES)
)

st.caption(
    f"Период исследования: "
    f"{data.index.min():%d.%m.%Y} — "
    f"{data.index.max():%d.%m.%Y}."
)

st.divider()

# Теоретическое описание
st.header("Связь загрязнения воздуха с погодой")

st.markdown("""
Аэрозольные частицы и загрязняющие вещества
могут участвовать в атмосферных процессах:

- рассеивании солнечного излучения;
- поглощении солнечного излучения;
- изменении теплового баланса;
- образовании облачных капель;
- изменении условий образования осадков.

Погодные условия также влияют на концентрацию
загрязняющих веществ. Поэтому взаимосвязь
может быть двусторонней.
""")

st.warning(
    "Статистическая связь не является "
    "доказательством причинного воздействия."
)

st.divider()

# Корреляционный анализ
st.header("Корреляционный анализ")

method_name = st.radio(
    "Метод расчёта корреляции",
    ["Пирсон", "Спирмен"],
    horizontal=True
)

method = (
    "pearson"
    if method_name == "Пирсон"
    else "spearman"
)

correlation = calculate_weather_correlation(
    analysis_data,
    method
)

display_matrix = correlation.rename(
    index=INDICATOR_NAMES,
    columns=INDICATOR_NAMES
)

fig_corr = px.imshow(
    display_matrix,
    text_auto=".2f",
    color_continuous_scale="RdBu_r",
    zmin=-1,
    zmax=1,
    aspect="auto",
    title=(
        f"Корреляция загрязнения "
        f"и погоды — {method_name}"
    )
)

fig_corr.update_layout(
    height=550,
    xaxis_title="Погодные показатели",
    yaxis_title="Загрязняющие вещества"
)

st.plotly_chart(
    fig_corr,
    width="stretch"
)

st.dataframe(
    display_matrix.round(3),
    width="stretch"
)

st.caption(
    "Матрица показывает статистическую связь "
    "между загрязнителями и погодой "
    "в один и тот же момент времени."
)

st.caption(
    "Корреляционный и лаговый анализ "
    "выполняются на первых 80% данных, "
    "чтобы не использовать тестовый период "
    "при предварительном исследовании."
)

st.divider()

# Исследование выбранной зависимости
st.header("Исследование отдельной зависимости")

col1, col2 = st.columns(2)

with col1:

    pollutant = st.selectbox(
        "Загрязняющее вещество",
        options=POLLUTION_FEATURES,
        format_func=lambda x: INDICATOR_NAMES[x]
    )

with col2:

    weather = st.selectbox(
        "Погодный показатель",
        options=WEATHER_TARGETS,
        format_func=lambda x: INDICATOR_NAMES[x]
    )

selected_correlation = correlation.loc[
    pollutant,
    weather
]

if pd.notna(selected_correlation):

    st.metric(
        "Коэффициент корреляции",
        f"{selected_correlation:.4f}"
    )

    absolute_corr = abs(
        selected_correlation
    )

    if absolute_corr >= 0.7:

        strength = "сильная"

    elif absolute_corr >= 0.3:

        strength = "умеренная"

    else:

        strength = "слабая"

    if selected_correlation > 0:

        direction = "положительная"

    elif selected_correlation < 0:

        direction = "отрицательная"

    else:

        direction = "нулевая"

    st.info(
        f"Наблюдается {strength} "
        f"{direction} статистическая связь."
    )

else:

    st.warning(
        "Коэффициент корреляции "
        "не может быть рассчитан."
    )

# Диаграмма рассеяния
fig_scatter = px.scatter(
    analysis_data.reset_index(),
    x=pollutant,
    y=weather,
    trendline="ols",
    opacity=0.35,
    labels=INDICATOR_NAMES,
    color_discrete_sequence=["#16836B"],
    title=(
        f"{INDICATOR_NAMES[pollutant]} "
        f"и {INDICATOR_NAMES[weather]}"
    )
)

st.plotly_chart(
    fig_scatter,
    width="stretch"
)

st.caption(
    "Линия регрессии показывает общую "
    "линейную статистическую зависимость."
)

st.divider()

# Лаговый анализ
st.header("Лаговый корреляционный анализ")

st.write(
    "Исследуется связь текущего загрязнения "
    "воздуха с погодным показателем "
    "через определённое количество часов."
)

lags = [
    0,
    1,
    3,
    6,
    12,
    24,
    48
]

lag_mode = st.radio(
    "Что исследовать?",
    [
        "Будущее значение погоды",
        "Изменение погоды"
    ],
    horizontal=True
)

use_change = (
    lag_mode == "Изменение погоды"
)

if use_change:

    lags = [
        lag for lag in lags
        if lag > 0
    ]

lag_results = calculate_lag_correlation(
    analysis_data,
    pollutant,
    weather,
    lags,
    method,
    use_change
)

fig_lag = px.line(
    lag_results,
    x="Лаг (часы)",
    y="Корреляция",
    markers=True,
    hover_data=[
        "Количество наблюдений"
    ],
    title=(
        "Связь загрязнения с последующей "
        "погодой при различных лагах"
    ),
    color_discrete_sequence=["#16836B"]
)

fig_lag.add_hline(
    y=0,
    line_dash="dash",
    line_color="gray"
)

fig_lag.update_yaxes(
    range=[-1, 1]
)

fig_lag.update_xaxes(
    tickvals=lags
)

st.plotly_chart(
    fig_lag,
    width="stretch"
)

st.dataframe(
    lag_results.round(4),
    width="stretch",
    hide_index=True
)

valid_lags = lag_results.dropna(
    subset=["Корреляция"]
)

if not valid_lags.empty:

    best_index = (
        valid_lags["Корреляция"]
        .abs()
        .idxmax()
    )

    best_lag = valid_lags.loc[
        best_index
    ]

    st.success(
        "Наиболее сильная статистическая "
        "связь среди выбранных лагов "
        f"наблюдается через "
        f"{int(best_lag['Лаг (часы)'])} ч. "
        f"Корреляция = "
        f"{best_lag['Корреляция']:.4f}."
    )

st.caption(
    "Лаг 24 часа означает, что концентрация "
    "загрязнителя в текущий момент "
    "сопоставляется с погодным показателем "
    "через 24 часа."
)

st.caption(
    "Режим изменения погоды сравнивает "
    "загрязнение с разницей между будущим "
    "и текущим погодным значением."
)

st.divider()

# Регрессионный анализ
st.header("Регрессионный анализ")

st.write(
    "Сравнение моделей прогнозирования "
    "погодных показателей с использованием "
    "данных о загрязнении воздуха."
)

features = st.multiselect(
    "Выберите загрязняющие вещества",
    options=POLLUTION_FEATURES,
    default=[
        "pm2_5",
        "pm10"
    ],
    format_func=lambda x: INDICATOR_NAMES[x]
)

target = st.selectbox(
    "Прогнозируемый погодный показатель",
    options=WEATHER_TARGETS,
    format_func=lambda x: INDICATOR_NAMES[x]
)

horizon = st.select_slider(
    "Горизонт прогнозирования (часы)",
    options=[
        1,
        3,
        6,
        12,
        24,
        48
    ],
    value=24
)

if not features:

    st.warning(
        "Выберите хотя бы один загрязнитель."
    )

    st.stop()

if len(features) == 1:

    st.caption(
        "Для модели «Только загрязнение» "
        "используется простая линейная регрессия."
    )

else:

    st.caption(
        "Для модели «Только загрязнение» "
        "используется множественная "
        "линейная регрессия."
    )


@st.cache_data
def get_weather_models(
    data,
    features,
    target,
    horizon
):

    return train_weather_models(
        data,
        features,
        target,
        horizon
    )


try:

    with st.spinner(
        "Обучение математических моделей..."
    ):

        (
            metrics,
            results,
            coefficients,
            train,
            test
        ) = get_weather_models(
            data,
            features,
            target,
            horizon
        )

except ValueError as e:

    st.error(str(e))

    st.stop()

st.divider()

# Разделение данных
st.subheader("Разделение набора данных")

col1, col2 = st.columns(2)

col1.metric(
    "Обучающая выборка",
    len(train)
)

col2.metric(
    "Тестовая выборка",
    len(test)
)

st.caption(
    "Первые 80% временного ряда используются "
    "как обучающий период, последние 20% — "
    "как тестовый. Пограничные наблюдения "
    "исключаются для предотвращения "
    "пересечения прогнозных периодов."
)

# Описание моделей
st.subheader("Сравниваемые модели")

st.markdown("""
**1. Наивный прогноз**

Будущее значение считается равным
текущему погодному значению.

**2. Только загрязнение**

Используются концентрации выбранных
загрязняющих веществ.

**3. Без загрязнения**

Используются текущие погодные
и календарные показатели.

**4. С загрязнением**

Используются погодные, календарные
показатели и концентрации загрязнителей.
""")

st.divider()

# Метрики моделей
st.header("Оценка качества моделей")

st.caption(
    f"Прогнозируемый показатель: "
    f"{INDICATOR_NAMES[target]}"
)

st.dataframe(
    metrics.round(4),
    width="stretch",
    hide_index=True
)

metric_name = st.selectbox(
    "Выберите метрику",
    [
        "MAE",
        "MSE",
        "RMSE",
        "R²"
    ],
    index=2
)

colors = {
    "Наивный прогноз": "#888888",
    "Только загрязнение": "#E85D04",
    "Без загрязнения": "#3478D3",
    "С загрязнением": "#16836B"
}

fig_metrics = px.bar(
    metrics,
    x="Модель",
    y=metric_name,
    color="Модель",
    color_discrete_map=colors,
    text_auto=".4f",
    title=f"Сравнение моделей по {metric_name}"
)

st.plotly_chart(
    fig_metrics,
    width="stretch"
)

# Лучшая модель по RMSE
best = metrics.loc[
    metrics["RMSE"].idxmin()
]

st.success(
    f"Минимальная ошибка RMSE: "
    f"{best['RMSE']:.4f}. "
    f"Модель: {best['Модель']}."
)

st.caption(
    "MAE, MSE и RMSE: чем меньше, тем лучше. "
    "R²: чем ближе к 1, тем лучше "
    "модель объясняет изменчивость "
    "тестовых значений."
)

st.divider()

# Проверка полезности загрязняющих веществ
st.header(
    "Влияние загрязнителей на точность прогноза"
)

without_pollution = metrics.loc[
    metrics["Модель"] == "Без загрязнения",
    "RMSE"
].iloc[0]

with_pollution = metrics.loc[
    metrics["Модель"] == "С загрязнением",
    "RMSE"
].iloc[0]

col1, col2, col3 = st.columns(3)

col1.metric(
    "RMSE без загрязнения",
    f"{without_pollution:.4f}"
)

col2.metric(
    "RMSE с загрязнением",
    f"{with_pollution:.4f}"
)

if without_pollution > 0:

    improvement = (
        (without_pollution - with_pollution)
        / without_pollution
        * 100
    )

    col3.metric(
        "Уменьшение ошибки",
        f"{improvement:.2f}%"
    )

    if improvement > 0:

        st.success(
            "Добавление данных о загрязнении "
            "уменьшило ошибку прогноза "
            "на тестовой выборке."
        )

    elif improvement < 0:

        st.warning(
            "Добавление данных о загрязнении "
            "не улучшило точность прогноза "
            "на тестовой выборке."
        )

    else:

        st.info(
            "Точность моделей не изменилась."
        )

else:

    col3.metric(
        "Уменьшение ошибки",
        "—"
    )

st.warning(
    "Улучшение качества прогноза означает "
    "наличие дополнительной предсказательной "
    "информации, но не доказывает, "
    "что загрязнение является причиной "
    "изменения погоды."
)

st.divider()

# Коэффициенты регрессии
st.header("Коэффициенты загрязняющих веществ")

display_coefficients = coefficients.copy()

display_coefficients["Показатель"] = (
    display_coefficients["Показатель"]
    .map(INDICATOR_NAMES)
)

st.dataframe(
    display_coefficients.round(6),
    width="stretch",
    hide_index=True
)

fig_coef = px.bar(
    display_coefficients,
    x="Коэффициент",
    y="Показатель",
    orientation="h",
    color_discrete_sequence=["#16836B"],
    title=(
        "Коэффициенты модели "
        "с погодой и загрязнением"
    )
)

fig_coef.add_vline(
    x=0,
    line_color="gray"
)

st.plotly_chart(
    fig_coef,
    width="stretch"
)

st.caption(
    "Положительный коэффициент соответствует "
    "положительной условной связи, "
    "отрицательный — обратной. "
    "Коэффициенты представлены в исходных "
    "масштабах признаков, поэтому их величины "
    "нельзя напрямую сравнивать между собой."
)

st.divider()

# График фактических и прогнозных значений
st.header("Фактические и прогнозные значения")

max_days = max(
    1,
    min(
        30,
        len(results) // 24
    )
)

display_days = st.number_input(
    "Количество дней для отображения",
    min_value=1,
    max_value=max_days,
    value=min(7, max_days),
    step=1
)

plot_data = results.tail(
    int(display_days) * 24
)

fig_prediction = go.Figure()

fig_prediction.add_trace(
    go.Scatter(
        x=plot_data["Дата прогноза"],
        y=plot_data["Фактическое значение"],
        name="Фактическое значение",
        mode="lines",
        line=dict(
            color="#555555",
            width=3
        )
    )
)

for model_name, color in colors.items():

    fig_prediction.add_trace(
        go.Scatter(
            x=plot_data["Дата прогноза"],
            y=plot_data[model_name],
            name=model_name,
            mode="lines",
            line=dict(
                color=color,
                width=2
            )
        )
    )

fig_prediction.update_layout(
    title=(
        f"Прогнозирование через "
        f"{horizon} ч"
    ),
    xaxis_title="Дата и время",
    yaxis_title=INDICATOR_NAMES[target],
    height=550,
    hovermode="x unified"
)

st.plotly_chart(
    fig_prediction,
    width="stretch"
)

st.caption(
    "На графике отображаются результаты "
    "прогнозирования на исторической "
    "тестовой выборке."
)

st.divider()

# Результаты анализа
st.header("Результаты исследования")

st.dataframe(
    results.round(4),
    width="stretch",
    hide_index=True
)

st.download_button(
    "📥 Скачать результаты прогнозирования",
    data=results.to_csv(
        index=False
    ).encode("utf-8-sig"),
    file_name="weather_impact_results.csv",
    mime="text/csv"
)

st.download_button(
    "📥 Скачать сравнение моделей",
    data=metrics.to_csv(
        index=False
    ).encode("utf-8-sig"),
    file_name="weather_models_metrics.csv",
    mime="text/csv"
)

st.download_button(
    "📥 Скачать лаговый анализ",
    data=lag_results.to_csv(
        index=False
    ).encode("utf-8-sig"),
    file_name="lag_correlation.csv",
    mime="text/csv"
)

st.divider()

# Математическая часть
with st.expander("Математические основы"):

    st.subheader("Корреляция Пирсона")

    st.latex(
        r"r="
        r"\frac{\sum(x_i-\bar{x})(y_i-\bar{y})}"
        r"{\sqrt{\sum(x_i-\bar{x})^2"
        r"\sum(y_i-\bar{y})^2}}"
    )

    st.subheader("Лаговая корреляция")

    st.latex(
        r"r(k)=corr(X_t,Y_{t+k})"
    )

    st.write("""
    - X — концентрация загрязнителя.
    - Y — погодный показатель.
    - t — текущий момент времени.
    - k — временная задержка.
    """)

    st.subheader(
        "Корреляция с изменением погоды"
    )

    st.latex(
        r"r_{\Delta}(k)="
        r"corr(X_t,Y_{t+k}-Y_t)"
    )

    st.subheader("Простая регрессия")

    st.latex(
        r"\hat{y}=b_0+b_1x"
    )

    st.subheader("Множественная регрессия")

    st.latex(
        r"\hat{y}=b_0+b_1x_1+"
        r"b_2x_2+\ldots+b_nx_n"
    )

    st.subheader(
        "Модель с погодой и загрязнением"
    )

    st.latex(
        r"\hat{Y}_{t+h}="
        r"\beta_0+"
        r"\sum_{i=1}^{m}\beta_iW_{i,t}+"
        r"\sum_{j=1}^{n}\gamma_jP_{j,t}"
    )

    st.write("""
    - W — погодные и календарные признаки.
    - P — концентрации загрязняющих веществ.
    - h — горизонт прогнозирования.
    """)

    st.subheader("MAE")

    st.latex(
        r"MAE=\frac{1}{n}"
        r"\sum_{i=1}^{n}|y_i-\hat{y}_i|"
    )

    st.subheader("MSE")

    st.latex(
        r"MSE=\frac{1}{n}"
        r"\sum_{i=1}^{n}(y_i-\hat{y}_i)^2"
    )

    st.subheader("RMSE")

    st.latex(
        r"RMSE=\sqrt{\frac{1}{n}"
        r"\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}"
    )

    st.subheader("Коэффициент детерминации")

    st.latex(
        r"R^2=1-"
        r"\frac{\sum(y_i-\hat{y}_i)^2}"
        r"{\sum(y_i-\bar{y})^2}"
    )

st.divider()

st.info(
    "Исследование выполнено на исторических "
    "модельных экологических "
    "и метеорологических данных Open-Meteo "
    "города Бишкек за три года."
)

st.warning(
    "Полученные результаты характеризуют "
    "статистические и предсказательные связи. "
    "Для доказательства физического воздействия "
    "загрязнения на погоду необходимы "
    "дополнительные исследования."
)

st.caption(
    "EcoBishkek | Загрязнение воздуха и погода"
)
