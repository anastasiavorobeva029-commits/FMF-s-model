"""
Сальдо внешней миграции по этническим группам, 1950–2124 гг.

Модель задаёт рождаемость и смертность официальными коэффициентами, поэтому без миграции
её население растёт только за счёт естественного прироста и расходится с переписями
(ниже на 13–19% в 1970-х, выше на 14–18% в 2010–2020-х). Сальдо миграции восстанавливается
«методом остатка»: между двумя опорными точками (переписи и оценки Armstat, ModelParams.
population_anchors) численность группы меняется на естественный прирост по тем же
коэффициентам, что и в модели, плюс миграция; миграция подбирается так, чтобы попасть
в следующую опорную точку. Внутри периода сальдо распределяется по годам с весами
ModelParams.migration_year_weights (по умолчанию поровну; пик эмиграции 1992–1994 гг. —
по Арутюнян, Гамбарян, 2024, рис. 1). После последней опорной точки миграции нет.

Результат — годовой коэффициент сальдо на 1000 человек своей группы: модель умножает
его на текущую численность группы, поэтому ряд годится для любого масштаба популяции.
"""
from typing import Dict

from ModelParams import ModelParams

GROUPS = ('Armenian', 'Other')


def group_anchors(p: ModelParams) -> Dict[str, Dict[int, float]]:
    """Опорная численность каждой группы: всего × доля армян (и остаток — другие)."""
    return {
        'Armenian': {y: total * share for y, (total, share) in p.population_anchors.items()},
        'Other': {y: total * (1 - share) for y, (total, share) in p.population_anchors.items()},
    }


def net_migration_rates(p: ModelParams, birth_rate: Dict[int, float],
                        death_rate: Dict[int, float]) -> Dict[int, Dict[str, float]]:
    """
    {год: {группа: сальдо на 1000 человек группы на начало года}}.
    Год y переводит численность с начала года y на начало года y + 1.
    """
    years = sorted(p.population_anchors)
    rates = {y: {g: 0.0 for g in GROUPS} for y in range(years[0], 2125)}
    anchors = group_anchors(p)

    for g in GROUPS:
        for start, end in zip(years, years[1:]):
            span = range(start, end)
            weights = {y: p.migration_year_weights[g].get(y, 1.0) for y in span}
            growth = {y: 1 + (birth_rate[y] - death_rate[y]) / 1000 for y in span}

            # Численность к концу периода линейна по масштабу сальдо K:
            # P_end = A + K·B (A — без миграции, B — вклад единичного K)
            a, b = anchors[g][start], 0.0
            for y in span:
                a, b = a * growth[y], b * growth[y] + weights[y]
            k = (anchors[g][end] - a) / b

            pop = anchors[g][start]
            for y in span:
                migrants = k * weights[y]
                rates[y][g] = migrants / pop * 1000
                pop = pop * growth[y] + migrants
    return rates
