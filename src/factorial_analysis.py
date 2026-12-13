"""
Факторный эксперимент 2 × 2 × 2: прямая проверка гипотезы.

Гипотеза: генетический скрининг и консультирование (с ПГТ) в условиях снижения
ассортативности браков сильнее снижают частоту уязвимых генотипов FMF, чем
повышение доступности фармакотерапии.

В сценариях 2–3 все вмешательства меняются одновременно, и их вклад не разделить.
Здесь три фактора включаются по отдельности и во всех сочетаниях на фоне сценария 1:

  улучшенное лечение:        fertility_recovery 0,5 -> 0,95; биопрепараты 0 -> 0,15
  скрининг и ПГТ:            охват 0,8, чувствительность 0,8, согласие на ПГТ 0,85, успех ПГТ 0,85
  снижение ассортативности:  0,85 -> 0,55
  (значения «включено» — как в сценарии 3; всё включено = сценарий 3)

Показатели:
  * доля генотипов M/M (две мутации) — «уязвимые генотипы» из гипотезы;
  * превалентность FMF 0–49 лет (больные с симптомами).
Оба усредняются за 10 лет до целевого года (2070 и 2124). Эффект каждой ячейки — снижение
относительно сценария 1 с тем же сидом (метод общих случайных чисел), с 95% ДИ.

Проверка гипотезы: ячейка «скрининг и ПГТ + снижение ассортативности» против ячейки
«улучшенное лечение», разность парная по сиду.

Настройки (масштаб, годы, факторы) — FactorialParams в test_params.py.

Запуск:
    python factorial_analysis.py               # 50 000 агентов, 10 прогонов (~40–60 мин)
    python factorial_analysis.py 20000 2       # пробный
    python factorial_analysis.py plot          # перерисовать таблицы и графики из сохранённых прогонов
Результаты: thesis/factorial_analysis/
"""
import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy import stats
from tqdm import tqdm

import plot_style as ps
from ModelParams import ModelParams
from run_optimized import choose_workers, run_light_simulation
from test_params import FactorialParams
from verification import load_data, mean_ci


def cell_key(on: tuple, fp: FactorialParams) -> str:
    return '+'.join(f for f in fp.factors if f in on) or 'baseline'


def cell_label(on: tuple, fp: FactorialParams) -> str:
    label = ' + '.join(fp.factor_short[f] for f in fp.factors if f in on)
    return label[:1].upper() + label[1:] if label else fp.baseline_label


def all_cells(fp: FactorialParams) -> list:
    """Все 2^k сочетаний включённых факторов."""
    return [tuple(f for f, flag in zip(fp.factors, flags) if flag)
            for flags in itertools.product([False, True], repeat=len(fp.factors))]


def cell_params(on: tuple, fp: FactorialParams) -> ModelParams:
    """Сценарий 1 + включённые факторы со значениями сценария 3."""
    p = ModelParams.scenario_1()
    s3 = ModelParams.scenario_3()
    p.name = cell_key(on, fp)
    p.initial_population_size = fp.population
    if 'pharma' in on:
        p.fertility_recovery = s3.fertility_recovery
        p.bio_access_prob = s3.bio_access_prob
    if 'screening' in on:
        p.use_screening = True
        p.use_pgt = True
        p.screening_coverage = s3.screening_coverage
        p.screening_efficiency = s3.screening_efficiency
        p.pgt_uptake = s3.pgt_uptake
        p.pgt_efficiency = s3.pgt_efficiency
    if 'assortativity' in on:
        p.ethnic_assortativity = s3.ethnic_assortativity
    return p


def _run(task):
    on, run_id, fp, data = task
    rows = run_light_simulation(run_id, cell_params(on, fp), data, end_year=max(fp.target_years) + 1)
    result = {'cell': cell_key(on, fp), 'run_id': run_id}
    for year in fp.target_years:
        window = [r for r in rows if year - fp.window < r['year'] <= year]
        for m in fp.metrics:
            result[f'{m}_{year}'] = float(np.mean([r[m] for r in window]))
    return result


def run_factorial(fp: FactorialParams) -> pd.DataFrame:
    data = load_data()
    tasks = [(on, r, fp, data) for on in all_cells(fp) for r in range(fp.runs)]
    workers = choose_workers(len(tasks), fp.population)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_run, t) for t in tasks]
        for f in tqdm(as_completed(futures), total=len(futures), desc='Факторный эксперимент',
                      unit='прогон', ncols=90):
            rows.append(f.result())
    return pd.DataFrame(rows)


def reductions(raw: pd.DataFrame, metric: str, year: int) -> pd.DataFrame:
    """Снижение показателя каждой ячейки относительно S1 с тем же сидом, % (строки — прогоны)."""
    wide = raw.pivot(index='run_id', columns='cell', values=f'{metric}_{year}')
    return (1 - wide.div(wide['baseline'], axis=0)) * 100


def cells_table(raw: pd.DataFrame, fp: FactorialParams) -> pd.DataFrame:
    rows = []
    for on in all_cells(fp):
        key = cell_key(on, fp)
        row = {'Ячейка': cell_label(on, fp),
               **{label: ('да' if f in on else '—') for f, label in fp.factors.items()}}
        for year in fp.target_years:
            for m, label in fp.metrics.items():
                mean, half = mean_ci(reductions(raw, m, year)[key])
                row[f'Снижение: {label}, {year}, %'] = mean
                row[f'±95% ДИ ({label}, {year})'] = half
        rows.append(row)
    return pd.DataFrame(rows)


def main_effects_table(raw: pd.DataFrame, fp: FactorialParams) -> pd.DataFrame:
    """
    Все эффекты полного факторного плана 2^k: главные, парные взаимодействия и тройное.

    Эффект набора факторов S — разность |S|-го порядка, усреднённая по уровням остальных факторов:
      главный эффект A        = (A − 0), усреднённое по остальным;
      взаимодействие A × B    = (AB − A) − (B − 0): насколько B меняет эффект A;
      взаимодействие A × B × C = (A × B при C) − (A × B без C).
    Положительное взаимодействие — факторы усиливают друг друга (снижение больше суммы), отрицательное — ослабляют.
    Оценки парные по сиду, p — одновыборочный t-тест по прогонам.
    """
    factors = list(fp.factors)
    rows = []
    for year in fp.target_years:
        for m, label in fp.metrics.items():
            red = reductions(raw, m, year)
            effects = {}
            for order in range(1, len(factors) + 1):
                for subset in itertools.combinations(factors, order):
                    others = [f for f in factors if f not in subset]
                    levels = [tuple(f for f, flag in zip(others, flags) if flag)
                              for flags in itertools.product([False, True], repeat=len(others))]
                    contrasts = []
                    for rest in levels:
                        # знакопеременная сумма по всем подмножествам subset: Σ (−1)^(|S|−|T|) · ячейка(T ∪ rest)
                        contrast = 0
                        for k in range(len(subset) + 1):
                            for t in itertools.combinations(subset, k):
                                on = tuple(f for f in factors if f in t or f in rest)
                                contrast = contrast + (-1) ** (len(subset) - k) * red[cell_key(on, fp)]
                        contrasts.append(contrast)
                    series = sum(contrasts) / len(contrasts)
                    name = (fp.factors[subset[0]] if order == 1 else
                            'Взаимодействие: ' + ' × '.join(fp.factor_short[f] for f in subset))
                    effects[name] = series
            for name, series in effects.items():
                mean, half = mean_ci(series)
                p = stats.ttest_1samp(series, 0).pvalue if len(series) > 1 else np.nan
                rows.append({'Год': year, 'Показатель': label, 'Эффект': name,
                             'Снижение, п.п. (%)': mean, '±95% ДИ': half, 'p': p})
    return pd.DataFrame(rows)


def hypothesis_table(raw: pd.DataFrame, fp: FactorialParams) -> pd.DataFrame:
    """«Скрининг и ПГТ + снижение ассортативности» против «улучшенного лечения»: парная разность (по сиду), t-тест."""
    left, right = (cell_key(c, fp) for c in fp.hypothesis_cells)
    left_label, right_label = (cell_label(c, fp) for c in fp.hypothesis_cells)
    rows = []
    for year in fp.target_years:
        for m, label in fp.metrics.items():
            red = reductions(raw, m, year)
            diff = red[left] - red[right]
            mean, half = mean_ci(diff)
            p = stats.ttest_1samp(diff, 0).pvalue if len(diff) > 1 else np.nan
            rows.append({'Год': year, 'Показатель': label,
                         f'{left_label}, снижение %': red[left].mean(), f'{right_label}, снижение %': red[right].mean(),
                         'Разность, п.п.': mean, '±95% ДИ': half, 'p': p,
                         'Гипотеза': 'подтверждается' if mean - half > 0 else
                         ('не подтверждается' if mean + half < 0 else 'не различимо')})
    return pd.DataFrame(rows)


def plot_cells(table: pd.DataFrame, output_path: str, year: int, fp: FactorialParams):
    mm_label = fp.metrics['genetic_sick_pct']
    col = f'Снижение: {mm_label}, {year}, %'
    err = f'±95% ДИ ({mm_label}, {year})'
    data = table[table['Ячейка'] != fp.baseline_label].sort_values(col)
    hypothesis_labels = {cell_label(c, fp) for c in fp.hypothesis_cells}

    fig, ax = ps.new_figure(figsize=(ps.TEXT_WIDTH, 5))
    y = np.arange(len(data))
    colors = [ps.HIGHLIGHT if lbl in hypothesis_labels else ps.PLAIN for lbl in data['Ячейка']]
    ax.barh(y, data[col], xerr=data[err], height=0.6, color=colors, edgecolor=ps.INK, lw=0.6,
            error_kw={'ecolor': ps.INK, 'elinewidth': 0.8, 'capsize': 3})
    # подпись — то же снижение, что и по оси (отрицательное — рост доли M/M)
    for yi, (v, e) in enumerate(zip(data[col], data[err].fillna(0))):
        ax.text(max(v, 0) + e + 0.8, yi, f'{v:.1f}%'.replace('.', ',').replace('-', '−'), va='center',
                fontsize=10, color=ps.INK)
    ax.axvline(0, color=ps.INK, lw=0.8)
    # длинные названия вариантов — по одному фактору в строке
    ax.set_yticks(y, [lbl.replace(' + ', ' +\n') for lbl in data['Ячейка']], fontsize=10)
    ax.tick_params(axis='y', length=0)
    ax.set_xlim(right=float((data[col] + data[err].fillna(0)).max()) + 10)
    # период усреднения указывается в подписи к рисунку
    ax.set_xlabel('Снижение доли генотипов M/M относительно сценария 1, %')
    ps.save(fig, output_path)


if __name__ == '__main__':
    params = FactorialParams()
    if len(sys.argv) > 1 and sys.argv[1] == 'plot':
        # перерисовка таблиц и графиков из сохранённых прогонов, без новых симуляций
        if len(sys.argv) > 2:
            params.output_dir = os.path.abspath(sys.argv[2])
        raw = pd.read_csv(os.path.join(params.output_dir, 'factorial_raw_runs.csv'))
    else:
        if len(sys.argv) > 1:
            params.population = int(sys.argv[1])
        if len(sys.argv) > 2:
            params.runs = int(sys.argv[2])
        os.makedirs(params.output_dir, exist_ok=True)
        raw = run_factorial(params)
        raw.to_csv(os.path.join(params.output_dir, 'factorial_raw_runs.csv'), index=False)
    tables = {'factorial_cells': cells_table(raw, params),
              'factorial_main_effects': main_effects_table(raw, params),
              'factorial_hypothesis': hypothesis_table(raw, params)}
    for name, table in tables.items():
        table.round(3).to_csv(os.path.join(params.output_dir, f'{name}.csv'), index=False,
                              sep=';', decimal=',', encoding='utf-8-sig')
    for year in params.target_years:
        plot_cells(tables['factorial_cells'], os.path.join(params.output_dir, f'factorial_cells_{year}.png'),
                   year, params)
    pd.set_option('display.width', 250, 'display.max_columns', 20, 'display.max_colwidth', 40)
    for name in ('factorial_main_effects', 'factorial_hypothesis'):
        print('\n' + tables[name].round(3).to_string(index=False))
    print(f'\nСохранено в {params.output_dir}')
