
import streamlit as st
import pandas as pd
import plotly.express as px
import json
import sqlite3

from utils.style import apply_style
from utils.labels import INDICATOR_NAMES

from utils.database import (
    init_db,
    get_forecasts,
    get_forecast_by_id,
    delete_forecast
)

st.title("🗄️ История прогнозов")

st.write(
    "Просмотр и управление результатами "
    "прогнозирования качества воздуха Бишкека."
)

# Старые названия показателей
old_indicator_names = {
    "PM2.5": "pm2_5",
    "PM2.5 (мкг/м³)": "pm2_5",
    "PM10": "pm10",
    "PM10 (мкг/м³)": "pm10",
    "US AQI": "us_aqi",
    "European AQI": "european_aqi",
    "Угарный газ CO": "carbon_monoxide",
    "Угарный газ CO (мкг/м³)": "carbon_monoxide",
    "Диоксид азота NO₂": "nitrogen_dioxide",
    "Диоксид азота NO₂ (мкг/м³)": "nitrogen_dioxide",
    "Диоксид серы SO₂": "sulphur_dioxide",
    "Диоксид серы SO₂ (мкг/м³)": "sulphur_dioxide",
    "Озон O₃": "ozone",
    "Озон O₃ (мкг/м³)": "ozone"
}


# Перевод названий сохранённых показателей
def translate_indicator(name):

    key = old_indicator_names.get(name, name)

    return INDICATOR_NAMES.get(key, name)


# Инициализация базы данных
try:

    init_db()

    df = get_forecasts()

except sqlite3.Error as e:

    st.error(f"Ошибка базы данных: {e}")

    st.stop()

# Уведомление об удалении
if st.session_state.pop(
    "forecast_deleted_message",
    False
):

    st.success("Запись успешно удалена.")

# Если база данных пуста
if df.empty:

    st.info(
        "Сохранённых прогнозов пока нет. "
        "Перейдите на страницу прогнозирования "
        "и сохраните результат."
    )

    if st.button("Перейти к прогнозированию"):

        st.switch_page(
            "pages/10_Прогнозирование.py"
        )

    st.stop()

# Перевод названий показателей
df = df.copy()

df["indicator"] = df["indicator"].apply(
    translate_indicator
)

# Преобразование времени в часовой пояс Бишкека
df["created_at"] = (
    pd.to_datetime(
        df["created_at"],
        utc=True
    )
    .dt.tz_convert("Asia/Bishkek")
    .dt.strftime("%d.%m.%Y %H:%M")
)

st.divider()

# Общая статистика
st.header("Общая информация")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Сохранённые прогнозы",
    len(df)
)

col2.metric(
    "Прогнозируемые показатели",
    df["indicator"].nunique()
)

col3.metric(
    "Прогнозы ARIMA",
    int(
        df["model"].str.startswith("ARIMA").sum()
    )
)

st.divider()

# Фильтрация
st.header("Фильтрация истории")

col1, col2 = st.columns(2)

with col1:

    indicators = st.multiselect(
        "Прогнозируемый показатель",
        options=df["indicator"].unique().tolist(),
        default=df["indicator"].unique().tolist()
    )

with col2:

    models = st.multiselect(
        "Модель прогнозирования",
        options=df["model"].unique().tolist(),
        default=df["model"].unique().tolist()
    )

filtered = df[
    df["indicator"].isin(indicators)
    & df["model"].isin(models)
].copy()

# Поиск комментариев
search_text = st.text_input(
    "Поиск по комментариям"
)

if search_text:

    filtered = filtered[
        filtered["note"].fillna("").str.contains(
            search_text,
            case=False,
            regex=False
        )
    ]

if filtered.empty:

    st.warning(
        "По выбранным параметрам записи не найдены."
    )

    st.stop()

st.divider()

# Таблица сохранённых прогнозов
st.header("Сохранённые прогнозы")

display_df = filtered.rename(
    columns={
        "id": "ID",
        "created_at": "Дата сохранения",
        "indicator": "Показатель",
        "model": "Модель",
        "horizon": "Горизонт (дни)",
        "start_date": "Начало прогноза",
        "end_date": "Конец прогноза",
        "note": "Комментарий"
    }
)

st.dataframe(
    display_df,
    width="stretch",
    hide_index=True
)

st.download_button(
    "📥 Скачать историю CSV",
    data=display_df.to_csv(
        index=False
    ).encode("utf-8-sig"),
    file_name="forecast_history.csv",
    mime="text/csv"
)

st.divider()

# Просмотр отдельной записи
st.header("Просмотр сохранённого прогноза")

selected_id = st.selectbox(
    "Выберите номер прогноза",
    options=filtered["id"].tolist(),
    format_func=lambda x: f"Прогноз №{x}"
)

record = get_forecast_by_id(
    selected_id
)

if record is None:

    st.warning("Запись не найдена.")

    st.stop()

# Русское название выбранного показателя
indicator_name = translate_indicator(
    record["indicator"]
)

# Преобразование JSON в DataFrame
forecast_df = pd.DataFrame(
    json.loads(record["forecast"])
)

forecast_df["Дата"] = pd.to_datetime(
    forecast_df["Дата"]
)

# Информация о прогнозе
col1, col2, col3 = st.columns(3)

col1.metric(
    "Модель",
    record["model"]
)

col2.metric(
    "Горизонт",
    f"{record['horizon']} дней"
)

col3.metric(
    "Среднее прогнозное значение",
    f"{forecast_df['Прогноз'].mean():.2f}"
)

st.write(
    f"Показатель: **{indicator_name}**"
)

st.write(
    f"Период прогноза: "
    f"**{record['start_date']} — "
    f"{record['end_date']}**"
)

if record["note"]:

    st.write("Комментарий:")

    st.text(record["note"])

# График сохранённого прогноза
fig = px.line(
    forecast_df,
    x="Дата",
    y="Прогноз",
    markers=True,
    labels={
        "Прогноз": indicator_name
    },
    title=f"Сохранённый прогноз №{selected_id}",
    color_discrete_sequence=["#16836B"]
)

fig.update_layout(
    yaxis_title=indicator_name,
    xaxis_title="Дата",
    height=450
)

st.plotly_chart(
    fig,
    width="stretch"
)

# Таблица прогнозируемых значений
st.subheader("Прогнозируемые значения")

st.caption(
    f"Показатель: {indicator_name}"
)

st.dataframe(
    forecast_df.round(3),
    width="stretch",
    hide_index=True
)

st.download_button(
    "📥 Скачать выбранный прогноз",
    data=forecast_df.to_csv(
        index=False
    ).encode("utf-8-sig"),
    file_name=f"forecast_{selected_id}.csv",
    mime="text/csv"
)

st.divider()

# Удаление записи
st.header("Удаление прогноза")

st.warning(
    f"Выбран прогноз №{selected_id}. "
    "После удаления восстановить его нельзя."
)

confirmed = st.checkbox(
    "Подтверждаю удаление записи",
    key=f"confirm_delete_{selected_id}"
)

if st.button(
    "🗑️ Удалить прогноз",
    disabled=not confirmed
):

    try:

        deleted = delete_forecast(
            selected_id
        )

        if deleted:

            st.session_state[
                "forecast_deleted_message"
            ] = True

            st.rerun()

        else:

            st.warning("Запись не найдена.")

    except sqlite3.Error as e:

        st.error(f"Ошибка удаления: {e}")

st.divider()

st.info(
    "Результаты прогнозирования хранятся "
    "в локальной базе данных SQLite."
)

st.caption(
    "EcoBishkek | История прогнозов"
)
