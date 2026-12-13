
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from utils.style import apply_style
from utils.data_loader import load_data
from utils.database import save_forecast
from utils.labels import INDICATOR_NAMES

from utils.forecasting import (
    prepare_forecast_data,
    make_forecast,
    compare_models,
    future_dates
)

st.title("🔮 Прогнозирование качества воздуха")

st.write(
    "Прогнозирование загрязнения атмосферного "
    "воздуха города Бишкек на основе "
    "исторических данных за три года."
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

# Методы прогнозирования
methods = [
    "Наивный прогноз",
    "ARIMA"
]

colors = {
    "Наивный прогноз": "#E85D04",
    "ARIMA": "#16836B"
}

st.divider()

# Настройки прогнозирования
st.header("Параметры прогнозирования")

with st.form("forecast_settings_form"):

    col1, col2 = st.columns(2)

    with col1:

        indicator = st.selectbox(
            "Прогнозируемый показатель",
            options=list(indicators.keys()),
            format_func=lambda x: indicators[x]
        )

    with col2:

        horizon = st.select_slider(
            "Горизонт прогнозирования (дни)",
            options=[7, 14, 30],
            value=7
        )

    selected_methods = st.multiselect(
        "Методы прогнозирования",
        options=methods,
        default=methods
    )

    st.subheader("Параметры ARIMA (p, d, q)")

    col1, col2, col3 = st.columns(3)

    with col1:

        p = st.slider(
            "p — авторегрессия",
            min_value=0,
            max_value=3,
            value=1
        )

    with col2:

        d = st.slider(
            "d — дифференцирование",
            min_value=0,
            max_value=2,
            value=1
        )

    with col3:

        q = st.slider(
            "q — скользящее среднее ошибок",
            min_value=0,
            max_value=3,
            value=1
        )

    submitted = st.form_submit_button(
        "🚀 Построить прогноз"
    )

if submitted:

    st.session_state["forecast_settings"] = {
        "indicator": indicator,
        "horizon": horizon,
        "methods": selected_methods,
        "order": (p, d, q)
    }

if "forecast_settings" not in st.session_state:

    st.info(
        "Выберите параметры и нажмите "
        "«Построить прогноз»."
    )

    st.stop()

settings = st.session_state["forecast_settings"]

indicator = settings["indicator"]
horizon = settings["horizon"]

# Исключение старых методов из состояния приложения
selected_methods = [
    method for method in settings["methods"]
    if method in methods
]

order = settings["order"]

if not selected_methods:

    st.warning("Выберите хотя бы одну модель.")
    st.stop()

# Подготовка временного ряда
series = prepare_forecast_data(
    df,
    indicator
)

if series.isna().any():

    st.error(
        "Временной ряд содержит пропуски."
    )

    st.stop()

if len(series) < 3 * horizon + 30:

    st.error(
        "Недостаточно исторических наблюдений."
    )

    st.stop()

st.divider()

# Информация о данных
st.header("Исторические данные")

st.caption(
    f"Исследуемый показатель: {indicators[indicator]}"
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Количество дней",
    len(series)
)

col2.metric(
    "Среднее значение",
    f"{series.mean():.2f}"
)

col3.metric(
    "Последнее значение",
    f"{series.iloc[-1]:.2f}"
)

col4.metric(
    "Горизонт прогноза",
    f"{horizon} дней"
)

st.caption(
    f"Исторический период: "
    f"{series.index[0]:%d.%m.%Y} — "
    f"{series.index[-1]:%d.%m.%Y}"
)

# График исторических данных
fig_history = go.Figure()

fig_history.add_trace(
    go.Scatter(
        x=series.index,
        y=series.values,
        mode="lines",
        name="Исторические данные",
        line=dict(color="#16836B")
    )
)

fig_history.update_layout(
    title="Динамика загрязнения воздуха за три года",
    xaxis_title="Дата",
    yaxis_title=indicators[indicator],
    height=400
)

st.plotly_chart(
    fig_history,
    width="stretch"
)

st.divider()

# Обучение и сравнение моделей
@st.cache_data
def calculate_models(
    series,
    horizon,
    selected_methods,
    order
):

    return compare_models(
        series,
        horizon,
        selected_methods,
        order
    )


# Кэширование прогнозов
@st.cache_data
def calculate_prediction(
    series,
    horizon,
    method,
    order
):

    return make_forecast(
        series,
        horizon,
        method,
        order
    )


st.header("Сравнение моделей прогнозирования")

with st.spinner("Обучение и проверка моделей..."):

    metrics_df, errors = calculate_models(
        series,
        horizon,
        selected_methods,
        order
    )

for method, error in errors.items():

    st.warning(
        f"{method}: {error}"
    )

if metrics_df.empty:

    st.error(
        "Не удалось обучить выбранные модели."
    )

    st.stop()

metrics_df = metrics_df.sort_values(
    "RMSE"
).reset_index(drop=True)

st.dataframe(
    metrics_df.round(4),
    width="stretch",
    hide_index=True
)

st.caption(
    "Метрики рассчитаны по трём последовательным "
    "проверочным интервалам. Для каждого интервала "
    "модель обучается только на предыдущих данных."
)

# График ошибок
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
    text_auto=".3f",
    title=f"Сравнение моделей по {metric_name}"
)

st.plotly_chart(
    fig_metrics,
    width="stretch"
)

# Выбор лучшей модели
best = metrics_df.loc[
    metrics_df[metric_name].idxmin()
]

best_method = best["Метод"]

st.success(
    f"Минимальная ошибка на проверочных данных: "
    f"{best_method} "
    f"({metric_name} = {best[metric_name]:.4f})"
)

st.caption(
    "Выбранная модель показала лучший результат "
    "на исследованных интервалах. Это не гарантирует "
    "такую же точность в будущем."
)

st.divider()

# Проверка на последнем историческом интервале
st.header(
    "Сравнение прогнозов с известными значениями"
)

train = series.iloc[:-horizon]
test = series.iloc[-horizon:]

fig_test = go.Figure()

fig_test.add_trace(
    go.Scatter(
        x=test.index,
        y=test.values,
        mode="lines+markers",
        name="Наблюдаемые значения",
        line=dict(
            color="#333333",
            width=3
        )
    )
)

for method in metrics_df["Метод"]:

    try:

        prediction, _ = calculate_prediction(
            train,
            horizon,
            method,
            order
        )

        fig_test.add_trace(
            go.Scatter(
                x=test.index,
                y=prediction,
                mode="lines+markers",
                name=method,
                line=dict(
                    color=colors[method],
                    dash="dash"
                )
            )
        )

    except Exception as e:

        st.warning(f"{method}: {e}")

fig_test.update_layout(
    title="Последний проверочный интервал",
    xaxis_title="Дата",
    yaxis_title=indicators[indicator],
    height=450
)

st.plotly_chart(
    fig_test,
    width="stretch"
)

st.caption(
    "Этот интервал входит в три периода, "
    "использованные для сравнения моделей."
)

st.divider()

# Прогнозирование за пределами датасета
st.header("Прогноз загрязнения воздуха")

st.caption(
    f"Прогнозируемый показатель: "
    f"{indicators[indicator]}"
)

dates = future_dates(
    series,
    horizon
)

future = pd.DataFrame({
    "Дата": dates
})

intervals = {}

with st.spinner("Построение будущих прогнозов..."):

    for method in metrics_df["Метод"]:

        try:

            prediction, confidence = calculate_prediction(
                series,
                horizon,
                method,
                order
            )

            future[method] = prediction

            if confidence is not None:

                intervals[method] = confidence

        except Exception as e:

            st.warning(
                f"{method}: {e}"
            )

available_models = [
    col for col in future.columns
    if col != "Дата"
]

if not available_models:

    st.error(
        "Не удалось построить будущие прогнозы."
    )

    st.stop()

# По умолчанию выбирается лучшая доступная модель
default_index = (
    available_models.index(best_method)
    if best_method in available_models
    else 0
)

chosen_model = st.selectbox(
    "Модель для отображения прогноза",
    options=available_models,
    index=default_index
)

forecast_values = future[chosen_model]

st.caption(
    f"Прогнозный период: "
    f"{dates[0]:%d.%m.%Y} — "
    f"{dates[-1]:%d.%m.%Y}"
)

# Основные показатели прогноза
col1, col2, col3 = st.columns(3)

col1.metric(
    "Среднее прогнозное значение",
    f"{forecast_values.mean():.2f}"
)

col2.metric(
    "Минимальное значение",
    f"{forecast_values.min():.2f}"
)

col3.metric(
    "Максимальное значение",
    f"{forecast_values.max():.2f}"
)

# График прогнозирования
history = series.tail(90)

fig_forecast = go.Figure()

fig_forecast.add_trace(
    go.Scatter(
        x=history.index,
        y=history.values,
        mode="lines",
        name="Исторические значения",
        line=dict(
            color="#555555",
            width=2
        )
    )
)

# Прогнозный интервал ARIMA
if chosen_model in intervals:

    confidence = intervals[chosen_model]

    lower = confidence.iloc[:, 0].values
    upper = confidence.iloc[:, 1].values

    fig_forecast.add_trace(
        go.Scatter(
            x=dates,
            y=upper,
            mode="lines",
            line=dict(width=0),
            showlegend=False
        )
    )

    fig_forecast.add_trace(
        go.Scatter(
            x=dates,
            y=lower,
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(22,131,107,0.18)",
            name="95% прогнозный интервал"
        )
    )

# Линия прогноза
fig_forecast.add_trace(
    go.Scatter(
        x=dates,
        y=forecast_values,
        mode="lines+markers",
        name=chosen_model,
        line=dict(
            color=colors[chosen_model],
            width=3,
            dash="dash"
        )
    )
)

# Граница исторических данных
fig_forecast.add_shape(
    type="line",
    x0=series.index[-1],
    x1=series.index[-1],
    y0=0,
    y1=1,
    yref="paper",
    line=dict(
        color="gray",
        dash="dash"
    )
)

fig_forecast.update_layout(
    title=f"Прогноз на {horizon} дней — {chosen_model}",
    xaxis_title="Дата",
    yaxis_title=indicators[indicator],
    height=500
)

st.plotly_chart(
    fig_forecast,
    width="stretch"
)

if chosen_model in intervals:

    st.caption(
        "Закрашенная область показывает "
        "модельный 95% прогнозный интервал. "
        "Его достоверность зависит от "
        "предположений модели ARIMA."
    )

st.divider()

# Сравнение будущих прогнозов
st.header("Сравнение ARIMA и наивного прогноза")

fig_all = go.Figure()

for method in available_models:

    fig_all.add_trace(
        go.Scatter(
            x=future["Дата"],
            y=future[method],
            mode="lines+markers",
            name=method,
            line=dict(
                color=colors[method],
                width=3
            )
        )
    )

fig_all.update_layout(
    title="Сравнение будущих прогнозов",
    xaxis_title="Дата",
    yaxis_title=indicators[indicator],
    height=450
)

st.plotly_chart(
    fig_all,
    width="stretch"
)

st.divider()

# Таблица результатов
st.header("Таблица прогнозируемых значений")

st.caption(
    f"Показатель: {indicators[indicator]}"
)

st.dataframe(
    future.round(2),
    width="stretch",
    hide_index=True
)

st.download_button(
    "📥 Скачать прогноз CSV",
    data=future.to_csv(
        index=False
    ).encode("utf-8-sig"),
    file_name="bishkek_forecast.csv",
    mime="text/csv"
)

st.divider()

# Сохранение прогноза в SQLite
st.header("Сохранение прогноза")

st.write(
    "Сохраните результат выбранной модели "
    "в базе данных EcoBishkek."
)

st.write(
    f"Выбранная модель: **{chosen_model}**"
)

st.write(
    f"Показатель: **{indicators[indicator]}**"
)

with st.form("save_forecast_form"):

    note = st.text_area(
        "Комментарий к прогнозу",
        placeholder="Введите комментарий...",
        max_chars=500
    )

    save_button = st.form_submit_button(
        "💾 Сохранить прогноз"
    )

if save_button:

    # Подготовка выбранного прогноза
    forecast_to_save = future[
        ["Дата", chosen_model]
    ].copy()

    forecast_to_save["Дата"] = (
        forecast_to_save["Дата"]
        .dt.strftime("%Y-%m-%d")
    )

    forecast_to_save = forecast_to_save.rename(
        columns={
            chosen_model: "Прогноз"
        }
    )

    model_name = chosen_model

    if chosen_model == "ARIMA":

        model_name = (
            f"ARIMA({order[0]}, "
            f"{order[1]}, {order[2]})"
        )

    try:

        forecast_id = save_forecast(
            indicator=indicators[indicator],
            model=model_name,
            horizon=horizon,
            forecast_df=forecast_to_save,
            note=note
        )

        st.success(
            "Прогноз успешно сохранён! "
            f"Номер записи: {forecast_id}"
        )

    except Exception as e:

        st.error(
            f"Ошибка сохранения: {e}"
        )

st.divider()

# Максимальное прогнозное значение
max_index = forecast_values.idxmax()

st.info(
    f"Максимальное прогнозное значение "
    f"показателя «{indicators[indicator]}» "
    f"по модели {chosen_model}: "
    f"{forecast_values.max():.2f}. "
    f"Дата первого достижения максимума: "
    f"{future.loc[max_index, 'Дата']:%d.%m.%Y}."
)

st.divider()

# Математические формулы
with st.expander("Математические основы моделей"):

    st.subheader("Наивный прогноз")

    st.latex(
        r"\hat{Y}_{t+h}=Y_t"
    )

    st.write(
        "Все будущие значения принимаются "
        "равными последнему известному значению "
        "временного ряда."
    )

    st.subheader("ARIMA (p, d, q)")

    st.write("""
    ARIMA — интегрированная модель авторегрессии
    скользящего среднего.

    - p — порядок авторегрессии.
    - d — порядок дифференцирования.
    - q — порядок скользящего среднего ошибок.
    """)

    st.latex(
        r"\phi(B)(1-B)^dY_t="
        r"c+\theta(B)\varepsilon_t"
    )

    st.subheader("MAE — средняя абсолютная ошибка")

    st.latex(
        r"MAE=\frac{1}{n}"
        r"\sum_{i=1}^{n}|y_i-\hat{y}_i|"
    )

    st.subheader("MSE — средняя квадратичная ошибка")

    st.latex(
        r"MSE=\frac{1}{n}"
        r"\sum_{i=1}^{n}(y_i-\hat{y}_i)^2"
    )

    st.subheader("RMSE — корень из MSE")

    st.latex(
        r"RMSE=\sqrt{MSE}"
    )

    st.write(
        "Чем меньше значения MAE, MSE и RMSE, "
        "тем меньше ошибка прогнозирования."
    )

st.warning(
    "Прогноз строится после последней даты "
    "исторического датасета, а не автоматически "
    "от сегодняшнего дня."
)

st.info(
    "Результаты являются экспериментальными "
    "прогнозами на основе модельных данных "
    "Open-Meteo. Они не учитывают будущие "
    "изменения погоды и выбросов напрямую "
    "и не являются официальным прогнозом."
)

st.caption(
    "EcoBishkek | Прогнозирование качества воздуха"
)
