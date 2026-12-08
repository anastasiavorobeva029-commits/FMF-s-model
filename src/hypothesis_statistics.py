"""
Статистическая проверка гипотезы по прогонам факторного эксперимента 2 × 2 × 2.

Гипотеза: генетический скрининг и консультирование (с ПГТ) в условиях снижения
ассортативности браков сильнее снижают долю уязвимых генотипов FMF (M/M), чем
улучшение доступности фармакотерапии.

  H0: снижение в варианте «скрининг и ПГТ + снижение ассортативности» не больше,
      чем в варианте «улучшенное лечение»;
  H1: оно больше (односторонняя проверка).

Что считается (все сравнения парные: прогоны с одинаковым сидом, метод общих случайных чисел):
  1. Проверка гипотезы: парный t-критерий (односторонний), размер эффекта d Коэна,
     проверка нормальности разностей (Шапиро–Уилк), непараметрическая проверка
     (критерий Уилкоксона), поправка Холма на 4 проверки (2 года × 2 показателя).
     Дополнительно — то же для «улучшенное лечение + скрининг и ПГТ» против «улучшенного лечения».
  2. Трёхфакторный дисперсионный анализ 2³ с прогоном как блоком: значимость главных
     эффектов и взаимодействий, доля объяснённой вариации, частный η².
  3. Тест эквивалентности (TOST) для главных эффектов: можно ли утверждать, что эффект
     практически равен нулю (меньше границы equivalence_margin), а не просто незначим.
  4. Достаточность числа прогонов: полуширина 95% ДИ в зависимости от числа прогонов.

Новых прогонов не делает: читает factorial_raw_runs.csv, сохранённый factorial_analysis.py.

Запуск:
    python hypothesis_statistics.py                  # результаты в thesis/factorial_analysis/statistics/
    python hypothesis_statistics.py <папка>          # результаты в указанную папку
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

import plot_style as ps
from factorial_analysis import all_cells, cell_key, cell_label, reductions
from test_params import FactorialParams, HypothesisStatsParams


# ---------------- Вспомогательные ----------------
def holm(p_values) -> np.ndarray:
    """Поправка Холма: p-значения, скорректированные на число проверок в семействе."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def ci_half(values, level: float = 0.95) -> float:
    v = np.asarray(values, dtype=float)
    return float(stats.t.ppf(0.5 + level / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))


def main_effect_series(red: pd.DataFrame, factor: str, fp: FactorialParams) -> pd.Series:
    """Главный эффект по прогонам: среднее снижение с фактором минус без него (п.п.)."""
    cells = all_cells(fp)
    with_f = red[[cell_key(on, fp) for on in cells if factor in on]].mean(axis=1)
    without_f = red[[cell_key(on, fp) for on in cells if factor not in on]].mean(axis=1)
    return with_f - without_f


# ---------------- 1. Парные проверки ----------------
def paired_tests(raw: pd.DataFrame, pair: tuple, fp: FactorialParams, hp: HypothesisStatsParams) -> pd.DataFrame:
    """Вариант 1 против варианта 2 (по парам прогонов с одним сидом): H1 — снижение в варианте 1 больше."""
    left, right = (cell_key(c, fp) for c in pair)
    left_label, right_label = (cell_label(c, fp) for c in pair)
    rows = []
    for year in fp.target_years:
        for m, label in fp.metrics.items():
            red = reductions(raw, m, year)
            d = (red[left] - red[right]).to_numpy()
            rows.append({
                'Вариант 1': left_label, 'Вариант 2': right_label,
                'Год': year, 'Показатель': label, 'Прогонов': len(d),
                'Снижение в варианте 1, %': red[left].mean(),
                'Снижение в варианте 2, %': red[right].mean(),
                'Разность, п.п.': d.mean(), '±95% ДИ': ci_half(d),
                't': stats.ttest_1samp(d, 0).statistic,
                'p (t, одност.)': stats.ttest_1samp(d, 0, alternative='greater').pvalue,
                'd Коэна': d.mean() / d.std(ddof=1),
                'p Шапиро–Уилка': stats.shapiro(d).pvalue,
                'p Уилкоксона (одност.)': stats.wilcoxon(d, alternative='greater').pvalue,
            })
    table = pd.DataFrame(rows)
    table['p Холма'] = holm(table['p (t, одност.)'])
    table['Вывод'] = np.where(table['p Холма'] < hp.alpha, 'H0 отклоняется', 'H0 не отклоняется')
    return table


# ---------------- 2. Дисперсионный анализ 2³ ----------------
def anova(raw: pd.DataFrame, fp: FactorialParams, metric: str, year: int) -> pd.DataFrame:
    """
    Трёхфакторный дисперсионный анализ полного плана 2^k с блоками (прогон = блок, общий сид).
    Для каждого эффекта (главного и взаимодействия) контраст C = Σ знак·y, SS = C² / (n·2^k),
    эффект = C / (n·2^(k−1)); остаток — всё, что не объяснено блоками и эффектами.
    """
    wide = raw.pivot(index='run_id', columns='cell', values=f'{metric}_{year}')
    cells = all_cells(fp)
    factors = list(fp.factors)
    k, n = len(factors), len(wide)
    y = wide[[cell_key(on, fp) for on in cells]].to_numpy()       # прогоны × ячейки
    grand = y.mean()
    ss_total = float(((y - grand) ** 2).sum())
    ss_block = float(len(cells) * ((y.mean(axis=1) - grand) ** 2).sum())
    base_mean = float(wide['baseline'].mean())

    rows = []
    for size in range(1, k + 1):
        for subset in itertools.combinations(factors, size):
            signs = np.array([np.prod([1 if f in on else -1 for f in subset]) for on in cells])
            contrast = float((y * signs).sum())
            effect = contrast / (n * 2 ** (k - 1))
            rows.append({'Эффект': ' × '.join(fp.factor_short[f] for f in subset),
                         'Изменение показателя, % от сценария 1': effect / base_mean * 100,
                         'SS': contrast ** 2 / (n * 2 ** k)})
    table = pd.DataFrame(rows)
    ss_error = ss_total - ss_block - table['SS'].sum()
    df_error = (len(cells) - 1) * (n - 1)
    ms_error = ss_error / df_error
    table['F'] = table['SS'] / ms_error
    table['p'] = stats.f.sf(table['F'], 1, df_error)
    table['Доля вариации, %'] = table['SS'] / ss_total * 100
    table['Частный η²'] = table['SS'] / (table['SS'] + ss_error)
    service = pd.DataFrame([
        {'Эффект': 'прогоны (блоки)', 'SS': ss_block, 'Доля вариации, %': ss_block / ss_total * 100},
        {'Эффект': f'остаток (df = {df_error})', 'SS': ss_error, 'Доля вариации, %': ss_error / ss_total * 100},
    ])
    table = pd.concat([table, service], ignore_index=True)
    table.insert(0, 'Показатель', fp.metrics[metric])
    table.insert(0, 'Год', year)
    return table


# ---------------- 3. Эквивалентность (TOST) ----------------
def equivalence(raw: pd.DataFrame, fp: FactorialParams, hp: HypothesisStatsParams) -> pd.DataFrame:
    """
    Два односторонних теста: H0 — |эффект| ≥ Δ. Если обе отвергнуты (p = max < α),
    эффект практически равен нулю. 90% ДИ целиком внутри (−Δ; Δ) — то же условие.
    """
    delta = hp.equivalence_margin
    rows = []
    for year in fp.target_years:
        for m, label in fp.metrics.items():
            red = reductions(raw, m, year)
            for f in hp.equivalence_factors:
                x = main_effect_series(red, f, fp).to_numpy()
                p_low = stats.ttest_1samp(x, -delta, alternative='greater').pvalue
                p_high = stats.ttest_1samp(x, delta, alternative='less').pvalue
                p = max(p_low, p_high)
                half90 = ci_half(x, 0.90)
                rows.append({'Год': year, 'Показатель': label, 'Фактор': fp.factor_short[f],
                             'Главный эффект, п.п.': x.mean(),
                             '90% ДИ, от': x.mean() - half90, '90% ДИ, до': x.mean() + half90,
                             'Граница Δ, п.п.': delta, 'p TOST': p,
                             'Вывод': f'практически равен нулю (|эффект| < {delta:g} п.п.)' if p < hp.alpha
                             else 'эквивалентность нулю не доказана'})
    return pd.DataFrame(rows)


# ---------------- 4. Достаточность числа прогонов ----------------
def runs_ci_width(raw: pd.DataFrame, fp: FactorialParams, hp: HypothesisStatsParams) -> pd.DataFrame:
    """
    Полуширина 95% ДИ при разном числе прогонов: t(n−1)·s / √n, где s — стандартное
    отклонение по выполненным прогонам. Для n больше выполненного — прогноз.
    """
    left, right = (cell_key(c, fp) for c in fp.hypothesis_cells)
    rows = []
    for year in fp.target_years:
        for m, label in fp.metrics.items():
            red = reductions(raw, m, year)
            series = {'Разность в проверке гипотезы': red[left] - red[right]}
            for f in fp.factors:
                series[f'Главный эффект: {fp.factor_short[f]}'] = main_effect_series(red, f, fp)
            for name, x in series.items():
                s = float(x.std(ddof=1))
                for n in hp.runs_grid:
                    rows.append({'Год': year, 'Показатель': label, 'Величина': name,
                                 'Прогонов': n, 'Полуширина 95% ДИ, п.п.': stats.t.ppf(0.975, n - 1) * s / np.sqrt(n),
                                 'Расчёт': 'выполнено' if n <= len(x) else 'прогноз'})
    return pd.DataFrame(rows)


def plot_runs_ci_width(raw: pd.DataFrame, fp: FactorialParams, hp: HypothesisStatsParams,
                       metric: str, year: int, output_path: str):
    left, right = (cell_key(c, fp) for c in fp.hypothesis_cells)
    red = reductions(raw, metric, year)
    curves = [('разность в проверке гипотезы', red[left] - red[right], ps.INK, '-'),
              (f'главный эффект: {fp.factor_short["pharma"]}', main_effect_series(red, 'pharma', fp), ps.INK, (0, (6, 3))),
              (f'главный эффект: {fp.factor_short["assortativity"]}', main_effect_series(red, 'assortativity', fp),
               ps.MUTED, '-')]
    n = np.arange(3, max(hp.runs_grid) + 1)
    fig, ax = ps.new_figure()
    for label, x, color, ls in curves:
        ax.plot(n, stats.t.ppf(0.975, n - 1) * float(x.std(ddof=1)) / np.sqrt(n), color=color, ls=ls, lw=1.5,
                label=label)
    ax.axhline(hp.equivalence_margin, color=ps.MUTED, lw=0.8, ls=':', label=f'граница эквивалентности {hp.equivalence_margin:g} п.п.')
    ax.axvline(len(red), color=ps.MUTED, lw=0.6)
    ax.text(len(red) + 0.6, 0.97, f'выполнено: {len(red)}', transform=ax.get_xaxis_transform(), fontsize=10,
            color=ps.INK_2, va='top')
    ax.set_xlabel('Число прогонов на вариант')
    ax.set_ylabel('Полуширина 95% ДИ, п.п.')
    ax.set_xlim(n[0], n[-1])
    ax.set_ylim(bottom=0)
    ax.legend(loc='upper right')
    ps.save(fig, output_path)


# ---------------- Запуск ----------------
def save_table(table: pd.DataFrame, path: str):
    # p-значения бывают порядка 1e-20: в экспоненциальной записи (до округления), чтобы не превращались в 0
    p_cols = [c for c in table.columns if c.startswith('p ') or c == 'p']
    table = table.copy()
    for col in p_cols:
        table[col] = table[col].map(lambda v: '' if pd.isna(v) else f'{v:.2e}'.replace('.', ','))
    table = table.round(6)
    table.to_csv(path, index=False, sep=';', decimal=',', encoding='utf-8-sig')


if __name__ == '__main__':
    fp = FactorialParams()
    hp = HypothesisStatsParams()
    if len(sys.argv) > 1:
        hp.output_dir = sys.argv[1]
    os.makedirs(hp.output_dir, exist_ok=True)
    raw = pd.read_csv(os.path.join(fp.output_dir, 'factorial_raw_runs.csv'))

    tables = {
        'hypothesis_tests': pd.concat([paired_tests(raw, fp.hypothesis_cells, fp, hp),
                                       paired_tests(raw, hp.extra_cells, fp, hp)], ignore_index=True),
        'anova': pd.concat([anova(raw, fp, m, y) for y in fp.target_years for m in fp.metrics], ignore_index=True),
        'equivalence': equivalence(raw, fp, hp),
        'runs_ci_width': runs_ci_width(raw, fp, hp),
    }
    for name, table in tables.items():
        save_table(table, os.path.join(hp.output_dir, f'{name}.csv'))
    plot_runs_ci_width(raw, fp, hp, 'genetic_sick_pct', max(fp.target_years),
                       os.path.join(hp.output_dir, 'runs_ci_width.png'))

    pd.set_option('display.width', 250, 'display.max_columns', 20, 'display.max_colwidth', 60)
    for name, table in tables.items():
        if name != 'runs_ci_width':
            print(f'\n=== {name} ===\n' + table.round(4).to_string(index=False))
    print(f'\nСохранено в {hp.output_dir}')
