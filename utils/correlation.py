
import pandas as pd


# Матрица корреляции
def calculate_correlation_matrix(df, columns, method):
    return df[columns].corr(method=method)


# Корреляция двух показателей
def calculate_pair_correlation(df, x, y, method):
    return df[x].corr(df[y], method=method)


# Интерпретация коэффициента корреляции
def interpret_correlation(r):

    if pd.isna(r):
        return "Корреляцию невозможно вычислить"

    absolute_r = abs(r)

    if absolute_r < 1e-10:
        return "Корреляционная связь близка к нулю"

    if absolute_r < 0.3:
        strength = "Слабая"
    elif absolute_r <= 0.7:
        strength = "Средняя"
    else:
        strength = "Сильная"

    if r > 0:
        direction = "положительная"
    else:
        direction = "отрицательная"

    return f"{strength} {direction} корреляция"


# Связь погодных факторов с загрязнением
def rank_factors(df, target, factors, method):

    results = []

    for factor in factors:

        r = df[factor].corr(
            df[target],
            method=method
        )

        results.append({
            "Фактор": factor,
            "Коэффициент корреляции": r,
            "Абсолютное значение": abs(r),
            "Интерпретация": interpret_correlation(r)
        })

    result = pd.DataFrame(results)

    return result.sort_values(
        "Абсолютное значение",
        ascending=False
    )
