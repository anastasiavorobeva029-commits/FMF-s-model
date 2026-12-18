"""
Статистическое сравнение сценариев: насколько сценарии 2 и 3 снижают распространённость FMF
и долю генотипов M/M по сравнению со сценарием 1 (раздел 3.3) и отличается ли сценарий 3 от 2.

Это другой вопрос, чем проверка гипотезы (hypothesis_statistics.py): там сравниваются отдельные
вмешательства, здесь — сценарии целиком, каждый со своим набором вмешательств.

Сравнения парные: прогон k всех сценариев имеет один и тот же сид (метод общих случайных чисел),
поэтому до 2010 г. сценарии совпадают прогон в прогон — это проверяется первым делом.
Для каждого прогона снижение относительно сценария 1 с тем же сидом, %:
    r = (1 − показатель сценария / показатель сценария 1) · 100,
усреднённое за window лет до контрольного года.

  H0: снижение в варианте 1 не больше, чем в варианте 2;  H1: больше (односторонняя проверка).
  Парный t-критерий, 95% ДИ, d Коэна, поправка Холма внутри каждого сравнения
  (контрольные годы — каждые 10 лет с 2020 г. и 2124 г., два показателя).

Дополнительно (описательно): эффект в каждом году с 2010 г. с 95% ДИ (таблица и рисунок)
и год, начиная с которого эффект устойчиво отличим от нуля.

При малом числе прогонов (3 в масштабе 1:1) нормальность разностей проверить нельзя, а критерий
Уилкоксона при n = 3 не может дать p < 0,125, поэтому эти проверки считаются только при числе
прогонов не меньше min_runs_for_distribution_tests. Для статистики сценарии можно прогнать
в меньшем масштабе с большим числом прогонов (например, 50 000 агентов × 20) и указать папку
с результатами вторым аргументом.

Новых прогонов не делает: читает monte_carlo_all_runs.csv сценариев.

Запуск:
    python scenario_statistics.py                           # прогоны FMFmodel.py, результаты в
                                                            # thesis/comparison_all_scenarios/statistics/
    python scenario_statistics.py <папка>                   # результаты в указанную папку
    python scenario_statistics.py <папка> <папка прогонов>  # прогоны из другой папки (scenario_1..3)
"""
import os
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy import stats

import plot_style as ps
from hypothesis_statistics import ci_half, holm, save_table
from test_params import ScenarioStatsParams


def load_runs(sp: ScenarioStatsParams) -> dict:
    return {name: pd.read_csv(os.path.join(sp.runs_root, name, 'monte_carlo_all_runs.csv')) for name in sp.scenarios}


def pre_intervention_check(runs: dict, sp: ScenarioStatsParams) -> pd.DataFrame:
    """Максимальное расхождение со сценарием 1 до начала вмешательств (должно быть 0)."""
    base = runs['scenario_1']
    rows = []
    for name, df in runs.items():
        if name == 'scenario_1':
            continue
        merged = base.merge(df, on=['run_id', 'year'], suffixes=('_s1', ''))
        early = merged[merged['year'] < sp.intervention_start_year]
        for m, label in sp.metrics.items():
            rows.append({'Сценарий': sp.labels[name], 'Показатель': label,
                         f'Лет до {sp.intervention_start_year} г.': early['year'].nunique(),
                         'Макс. |разность| со сценарием 1': float((early[m] - early[f'{m}_s1']).abs().max())})
    return pd.DataFrame(rows)


def window_means(df: pd.DataFrame, metric: str, year: int, window: int) -> pd.Series:
    """Среднее показателя за window лет до контрольного года, по прогонам."""
    part = df[(df['year'] > year - window) & (df['year'] <= year)]
    return part.groupby('run_id')[metric].mean()


def reductions(runs: dict, metric: str, year: int, sp: ScenarioStatsParams) -> pd.DataFrame:
    """Снижение относительно сценария 1 с тем же сидом, % (строки — прогоны, столбцы — сценарии)."""
    means = pd.DataFrame({name: window_means(df, metric, year, sp.window) for name, df in runs.items()})
    return (1 - means.div(means['scenario_1'], axis=0)) * 100


def scenario_tests(runs: dict, sp: ScenarioStatsParams) -> pd.DataFrame:
    rows = []
    for v1, v2 in sp.comparisons:
        for year in sp.target_years:
            for m, label in sp.metrics.items():
                red = reductions(runs, m, year, sp)
                d = (red[v1] - red[v2]).to_numpy()
                level = window_means(runs['scenario_1'], m, year, sp.window).mean()
                rows.append({
                    'Вариант 1': sp.labels[v1], 'Вариант 2': sp.labels[v2],
                    'Год': year, 'Показатель': label, 'Прогонов': len(d),
                    'Сценарий 1, уровень': level,
                    'Снижение в варианте 1, %': red[v1].mean(),
                    'Снижение в варианте 2, %': red[v2].mean(),
                    'Разность, п.п.': d.mean(), '±95% ДИ': ci_half(d),
                    'Размах разности, от': d.min(), 'Размах разности, до': d.max(),
                    't': stats.ttest_1samp(d, 0).statistic,
                    'p (t, одност.)': stats.ttest_1samp(d, 0, alternative='greater').pvalue,
                    'd Коэна': d.mean() / d.std(ddof=1),
                    # при малом числе прогонов эти проверки бессмысленны (при n = 3 Уилкоксон не даёт p < 0,125)
                    'p Шапиро–Уилка': stats.shapiro(d).pvalue
                    if len(d) >= sp.min_runs_for_distribution_tests else np.nan,
                    'p Уилкоксона (одност.)': stats.wilcoxon(d, alternative='greater').pvalue
                    if len(d) >= sp.min_runs_for_distribution_tests else np.nan,
                })
    table = pd.DataFrame(rows)
    # семейство проверок — одно сравнение сценариев: все его контрольные годы и показатели
    table['p Холма'] = table.groupby(['Вариант 1', 'Вариант 2'])['p (t, одност.)'].transform(holm)
    table['Вывод'] = np.where(table['p Холма'] < sp.alpha, 'H0 отклоняется', 'H0 не отклоняется')
    return table


def effect_by_year(runs: dict, sp: ScenarioStatsParams) -> pd.DataFrame:
    """
    Снижение относительно сценария 1 в каждом году (среднее за window лет до года), по прогонам:
    среднее, 95% ДИ и p (одностороннее, без поправки — описательно, а не как проверка).
    """
    rows = []
    for m, label in sp.metrics.items():
        wide = {name: df.pivot(index='year', columns='run_id', values=m).rolling(sp.window).mean()
                for name, df in runs.items()}
        for name in sp.scenarios[1:]:
            red = (1 - wide[name] / wide['scenario_1']) * 100
            for year in sp.effect_years:
                x = red.loc[year].to_numpy()
                rows.append({'Сценарий': sp.labels[name], 'Показатель': label, 'Год': year,
                             'Снижение относительно сценария 1, %': x.mean(), '±95% ДИ': ci_half(x),
                             'p (t, одност., без поправки)': stats.ttest_1samp(x, 0, alternative='greater').pvalue})
    return pd.DataFrame(rows)


def effect_onset(by_year: pd.DataFrame, sp: ScenarioStatsParams) -> pd.DataFrame:
    """С какого года эффект устойчиво отличим от нуля: p < alpha в этом и во всех последующих годах."""
    rows = []
    for (name, label), part in by_year.groupby(['Сценарий', 'Показатель'], sort=False):
        part = part.sort_values('Год')
        not_sig = part.loc[part['p (t, одност., без поправки)'] >= sp.alpha, 'Год']
        last_bad = not_sig.max() if len(not_sig) else part['Год'].min() - 1
        onset = part.loc[part['Год'] > last_bad, 'Год'].min()
        rows.append({'Сценарий': name, 'Показатель': label,
                     'Эффект устойчиво отличим от нуля с, г.': onset,
                     'Снижение в этом году, %': part.loc[part['Год'] == onset,
                                                         'Снижение относительно сценария 1, %'].mean()})
    return pd.DataFrame(rows)


def plot_effect_by_year(by_year: pd.DataFrame, sp: ScenarioStatsParams, output_path: str):
    """По графику на показатель: снижение относительно сценария 1 с 95% ДИ для сценариев 2 и 3."""
    ps.apply_style()
    n = len(sp.metrics)
    fig, axes = plt.subplots(n, 1, figsize=(ps.TEXT_WIDTH, 3.5 * n), sharex=True, squeeze=False)
    axes = axes[:, 0]
    for ax, label in zip(axes, sp.metrics.values()):
        for name in sp.scenarios[1:]:
            key = ps.SCENARIO_KEYS[name]
            part = by_year[(by_year['Сценарий'] == sp.labels[name]) & (by_year['Показатель'] == label)]
            mean, half = part['Снижение относительно сценария 1, %'], part['±95% ДИ']
            ps.plot_scenario(ax, part['Год'], mean, key, low=mean - half, high=mean + half)
        ax.axhline(0, color=ps.INK, lw=0.6)
        ps.add_timeline_marks(ax)
        # показатель — заголовком панели: две длинные подписи оси Y не помещаются по высоте
        ax.set_title(label[:1].upper() + label[1:], fontsize=ps.FONT_SIZE)
        ax.set_ylabel('Снижение относительно сценария 1, %' if len(axes) == 1 else 'Снижение, %')
        ax.set_xlim(sp.effect_years[0], sp.effect_years[-1])
    axes[-1].set_xlabel('Год')
    # полоса здесь — 95% ДИ среднего по прогонам, а не размах; легенда над графиками
    handles = [Line2D([0], [0], color=ps.SCENARIOS[ps.SCENARIO_KEYS[n]]['color'],
                      ls=ps.SCENARIOS[ps.SCENARIO_KEYS[n]]['linestyle'], lw=1.5,
                      label=ps.SCENARIOS[ps.SCENARIO_KEYS[n]]['label']) for n in sp.scenarios[1:]]
    right = [Patch(facecolor=ps.BAND_COLOR, lw=0, label='95% доверительный интервал')] + ps.timeline_handles()
    ps.legend_below(axes[-1], handles, right)
    ps.save(fig, output_path)


if __name__ == '__main__':
    sp = ScenarioStatsParams()
    if len(sys.argv) > 1:
        sp.output_dir = sys.argv[1]
    if len(sys.argv) > 2:
        sp.runs_root = sys.argv[2]
    os.makedirs(sp.output_dir, exist_ok=True)
    runs = load_runs(sp)

    by_year = effect_by_year(runs, sp)
    tables = {'scenario_pre_intervention_check': pre_intervention_check(runs, sp),
              'scenario_tests': scenario_tests(runs, sp),
              'scenario_effect_by_year': by_year,
              'scenario_effect_onset': effect_onset(by_year, sp)}
    for name, table in tables.items():
        save_table(table, os.path.join(sp.output_dir, f'{name}.csv'))

    plot_effect_by_year(by_year, sp, os.path.join(sp.output_dir, 'scenario_effect_by_year.png'))

    pd.set_option('display.width', 250, 'display.max_columns', 25, 'display.max_colwidth', 40)
    for name, table in tables.items():
        if name == 'scenario_effect_by_year':
            continue
        print(f'\n=== {name} ===\n' + table.round(4).to_string(index=False))
    print(f'\nСохранено в {sp.output_dir}')
