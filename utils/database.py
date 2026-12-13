
import sqlite3
import json
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone
from contextlib import closing


# Путь к базе данных
BASE_DIR = Path(__file__).resolve().parent.parent

DB_PATH = BASE_DIR / "data" / "ecobishkek.db"


# Подключение к базе данных
def get_connection():

    DB_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    return sqlite3.connect(
        DB_PATH,
        timeout=10
    )


# Создание таблицы
def init_db():

    with closing(get_connection()) as conn:

        with conn:

            conn.execute("""
                CREATE TABLE IF NOT EXISTS forecasts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    indicator TEXT NOT NULL,
                    model TEXT NOT NULL,
                    horizon INTEGER NOT NULL,
                    start_date TEXT NOT NULL,
                    end_date TEXT NOT NULL,
                    forecast TEXT NOT NULL,
                    note TEXT
                )
            """)


# Добавление прогноза
def save_forecast(
    indicator,
    model,
    horizon,
    forecast_df,
    note=""
):

    init_db()

    forecast_data = json.dumps(
        forecast_df.to_dict(orient="records"),
        ensure_ascii=False,
        allow_nan=False
    )

    created_at = datetime.now(
        timezone.utc
    ).isoformat()

    start_date = str(
        forecast_df["Дата"].iloc[0]
    )

    end_date = str(
        forecast_df["Дата"].iloc[-1]
    )

    with closing(get_connection()) as conn:

        with conn:

            cursor = conn.execute("""
                INSERT INTO forecasts (
                    created_at,
                    indicator,
                    model,
                    horizon,
                    start_date,
                    end_date,
                    forecast,
                    note
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                created_at,
                indicator,
                model,
                horizon,
                start_date,
                end_date,
                forecast_data,
                note
            ))

            return cursor.lastrowid


# Получение всех сохранённых прогнозов
def get_forecasts():

    init_db()

    with closing(get_connection()) as conn:

        return pd.read_sql_query("""
            SELECT
                id,
                created_at,
                indicator,
                model,
                horizon,
                start_date,
                end_date,
                note
            FROM forecasts
            ORDER BY id DESC
        """, conn)


# Получение одного прогноза
def get_forecast_by_id(forecast_id):

    init_db()

    with closing(get_connection()) as conn:

        conn.row_factory = sqlite3.Row

        cursor = conn.execute("""
            SELECT *
            FROM forecasts
            WHERE id = ?
        """, (int(forecast_id),))

        row = cursor.fetchone()

        if row is None:
            return None

        return dict(row)


# Удаление прогноза
def delete_forecast(forecast_id):

    init_db()

    with closing(get_connection()) as conn:

        with conn:

            cursor = conn.execute("""
                DELETE FROM forecasts
                WHERE id = ?
            """, (int(forecast_id),))

            return cursor.rowcount > 0
