"""
Факторный эксперимент 2 × 2 × 2: прямая проверка гипотезы.

Гипотеза: генетический скрининг и консультирование (с ПГТ) в условиях снижения
ассортативности браков сильнее снижают частоту уязвимых генотипов FMF, чем
повышение доступности фармакотерапии.

В сценариях 2–3 все вмешательства меняются одновременно, и их вклад не разделить.
Здесь три фактора включаются по отдельности и во всех сочетаниях на фоне сценария 1:

  Ф — фармакотерапия:         fertility_recovery 0,5 -> 0,95; биопрепараты 0 -> 0,15
  С — скрининг + ПГТ:         охват 0,8, чувствительность 0,8, согласие на ПГТ 0,85, успех ПГТ 0,85
  А — снижение ассортативности: 0,85 -> 0,55
  (значения «включено» — как в сценарии 3; всё включено = сценарий 3)

Показатели:
  * доля генотипов M/M (две мутации) — «уязвимые генотипы» из гипотезы;
  * превалентность FMF 0–49 лет (больные с симптомами).
Оба усредняются за WINDOW лет до TARGET_YEAR. Эффект каждой ячейки — снижение
относительно сценария 1 с тем же сидом (метод общих случайных чисел), с 95% ДИ.

Проверка гипотезы: ячейка «С + А» против ячейки «Ф», разность парная по сиду.

Запуск:
    python factorial_analysis.py               # 50 000 агентов, 10 прогонов (~40–60 мин)
    python factorial_analysis.py 20000 2       # пробный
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
from verification import load_data, mean_ci

THESIS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(THESIS_ROOT, 'factorial_analysis')

TARGET_YEARS = [2070, 2124]
WINDOW = 10                         # усреднение за 10 лет: 2061–2070 и 2115–2124
METRICS = {'genetic_sick_pct': 'доля генотипов M/M',
           'prevalence_total_pct': 'превалентность 0–49 лет'}

FACTORS = {
    'pharma': 'Ф: фармакотерапия',
    'screening': 'С: скрининг + ПГТ',
    'assortativity': 'А: снижение ассортативности',
}
HYPOTHESIS_CELLS = (('screening', 'assortativity'), ('pharma',))   # «С + А» против «Ф»


def cell_key(on: tuple) -> str:
    return '+'.join(f for f in FACTORS if f in on) or 'baseline'


def cell_label(on: tuple) -> str:
    short = {'pharma': 'Ф', 'screening': 'С', 'assortativity': 'А'}
    return ' + '.join(short[f] for f in FACTORS if f in on) or 'S1 (статус-кво)'


CELLS = [tuple(f for f, flag in zip(FACTORS, flags) if flag)
         for flags in itertools.product([False, True], repeat=len(FACTORS))]


def cell_params(on: tuple, population_size: int) -> ModelParams:
    """Сценарий 1 + включённые факторы со значениями сценария 3."""
    p = ModelParams.scenario_1()
    s3 = ModelParams.scenario_3()
    p.name = cell_key(on)
    p.initial_population_size = population_size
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
    on, run_id, size, data = task
    rows = run_light_simulation(run_id, cell_params(on, size), data, end_year=max(TARGET_YEARS) + 1)
    result = {'cell': cell_key(on), 'run_id': run_id}
    for year in TARGET_YEARS:
        window = [r for r in rows if year - WINDOW < r['year'] <= year]
        for m in METRICS:
            result[f'{m}_{year}'] = float(np.mean([r[m] for r in window]))
    return result


def run_factorial(population_size: int, num_runs: int) -> pd.DataFrame:
    data = load_data()
    tasks = [(on, r, population_size, data) for on in CELLS for r in range(num_runs)]
    workers = choose_workers(len(tasks), population_size)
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


def cells_table(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for on in CELLS:
        key = cell_key(on)
        row = {'Ячейка': cell_label(on),
               **{label: ('да' if f in on else '—') for f, label in FACTORS.items()}}
        for year in TARGET_YEARS:
            for m, label in METRICS.items():
                mean, half = mean_ci(reductions(raw, m, year)[key])
                row[f'Снижение: {label}, {year}, %'] = mean
                row[f'±95% ДИ ({label}, {year})'] = half
        rows.append(row)
    return pd.DataFrame(rows)


def main_effects_table(raw: pd.DataFrame) -> pd.DataFrame:
    """
    Главный эффект фактора = средняя разность «включён − выключен» по всем сочетаниям
    остальных факторов (классическая оценка для полного факторного плана 2^k).
    Взаимодействие С × А показывает, усиливает ли снижение ассортативности скрининг.
    """
    rows = []
    for year in TARGET_YEARS:
        for m, label in METRICS.items():
            red = reductions(raw, m, year)
            effects = {}
            for f in FACTORS:
                with_f = red[[cell_key(on) for on in CELLS if f in on]].mean(axis=1)
                without_f = red[[cell_key(on) for on in CELLS if f not in on]].mean(axis=1)
                effects[FACTORS[f]] = with_f - without_f
            # взаимодействие С × А: (СА − С) − (А − 0), усреднённое по Ф
            inter = []
            for pharma in ((), ('pharma',)):
                sa = red[cell_key(pharma + ('screening', 'assortativity'))]
                s = red[cell_key(pharma + ('screening',))]
                a = red[cell_key(pharma + ('assortativity',))]
                base = red[cell_key(pharma)]
                inter.append((sa - s) - (a - base))
            effects['Взаимодействие С × А'] = sum(inter) / len(inter)
            for name, series in effects.items():
                mean, half = mean_ci(series)
                p = stats.ttest_1samp(series, 0).pvalue if len(series) > 1 else np.nan
                rows.append({'Год': year, 'Показатель': label, 'Эффект': name,
                             'Снижение, п.п. (%)': mean, '±95% ДИ': half, 'p': p})
    return pd.DataFrame(rows)


def hypothesis_table(raw: pd.DataFrame) -> pd.DataFrame:
    """«С + А» против «Ф»: парная разность снижений (по сиду), t-тест."""
    left, right = (cell_key(c) for c in HYPOTHESIS_CELLS)
    rows = []
    for year in TARGET_YEARS:
        for m, label in METRICS.items():
            red = reductions(raw, m, year)
            diff = red[left] - red[right]
            mean, half = mean_ci(diff)
            p = stats.ttest_1samp(diff, 0).pvalue if len(diff) > 1 else np.nan
            rows.append({'Год': year, 'Показатель': label,
                         'С + А, снижение %': red[left].mean(), 'Ф, снижение %': red[right].mean(),
                         'Разность, п.п.': mean, '±95% ДИ': half, 'p': p,
                         'Гипотеза': 'подтверждается' if mean - half > 0 else
                         ('не подтверждается' if mean + half < 0 else 'не различимо')})
    return pd.DataFrame(rows)


def plot_cells(table: pd.DataFrame, output_path: str, year: int, runs: int, size: int):
    col = f'Снижение: {METRICS["genetic_sick_pct"]}, {year}, %'
    err = f'±95% ДИ ({METRICS["genetic_sick_pct"]}, {year})'
    data = table[table['Ячейка'] != 'S1 (статус-кво)'].sort_values(col)
    hypothesis_labels = {cell_label(c) for c in HYPOTHESIS_CELLS}

    fig, ax = ps.new_figure(figsize=(10, 6))
    ax.grid(axis='y', visible=False)
    ax.grid(axis='x', visible=True)
    ax.set_axisbelow(True)
    y = np.arange(len(data))
    colors = [ps.SCENARIOS['S2']['color'] if lbl in hypothesis_labels else ps.MUTED for lbl in data['Ячейка']]
    ax.barh(y, data[col], xerr=data[err], height=0.6, color=colors,
            error_kw={'ecolor': ps.INK_2, 'elinewidth': 1.2, 'capsize': 0})
    for yi, (v, e) in enumerate(zip(data[col], data[err].fillna(0))):
        ax.text(max(v, 0) + e + 0.8, yi, f'{-v:+.1f}%'.replace('.', ',').replace('-', '−'), va='center',
                fontsize=9.5, color=ps.INK_2)
    ax.axvline(0, color=ps.AXIS, lw=1)
    ax.set_yticks(y, data['Ячейка'])
    ax.tick_params(axis='y', length=0)
    ax.set_xlabel(f'Снижение доли генотипов M/M относительно S1, % (среднее за {year - WINDOW + 1}–{year})')
    ps.set_titles(ax, 'Вклад вмешательств в снижение доли уязвимых генотипов',
                  'Ф — фармакотерапия, С — скрининг + ПГТ, А — снижение ассортативности\n'
                  f'синим — ячейки, сравниваемые в гипотезе; прогонов: {runs} × '
                  + f'{size:,}'.replace(',', ' ') + ' агентов; усы — 95% ДИ')
    ps.save(fig, output_path)


if __name__ == '__main__':
    size = int(sys.argv[1]) if len(sys.argv) > 1 else 50_000
    runs = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    raw = run_factorial(size, runs)
    raw.to_csv(os.path.join(OUTPUT_DIR, 'factorial_raw_runs.csv'), index=False)
    tables = {'factorial_cells': cells_table(raw),
              'factorial_main_effects': main_effects_table(raw),
              'factorial_hypothesis': hypothesis_table(raw)}
    for name, table in tables.items():
        table.round(3).to_csv(os.path.join(OUTPUT_DIR, f'{name}.csv'), index=False,
                              sep=';', decimal=',', encoding='utf-8-sig')
    for year in TARGET_YEARS:
        plot_cells(tables['factorial_cells'], os.path.join(OUTPUT_DIR, f'factorial_cells_{year}.png'),
                   year, runs, size)
    pd.set_option('display.width', 250, 'display.max_columns', 20, 'display.max_colwidth', 40)
    for name in ('factorial_main_effects', 'factorial_hypothesis'):
        print('\n' + tables[name].round(3).to_string(index=False))
    print(f'\nСохранено в {OUTPUT_DIR}')
