"""
Двумерный анализ: охват скринингом × согласие пар на ПГТ.

Вопрос: какие сочетания двух управляемых параметров программы дают снижение
превалентности FMF (0–49 лет) на TARGET_REDUCTION_PCT к TARGET_YEAR по сравнению
со статус-кво (сценарий 1)?

Чтобы видеть эффект именно программы, всё остальное взято из сценария 1
(ассортативность, этнический состав, лечение). Качество технологий фиксировано
на уровне сценария 3: чувствительность скрининга 0,8, успех цикла ПГТ 0,85.

Эффект в каждом прогоне считается парно (метод общих случайных чисел): прогон k
ячейки сравнивается с прогоном k сценария 1 с тем же сидом. Превалентность
усредняется за TARGET_WINDOW лет, заканчивающихся TARGET_YEAR, — меньше шума.

Запуск:
    python two_way_analysis.py                # 50 000 агентов, 5 прогонов (~30–40 мин)
    # на 10 000 × 2 разброс между прогонами ±10–15 п.п. — карта неинформативна
    python two_way_analysis.py 20000 2        # пробный, быстрее
Результаты: thesis/two_way_analysis/
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from tqdm import tqdm

import plot_style as ps
from ModelParams import ModelParams
from run_optimized import choose_workers, run_light_simulation
from verification import load_data, mean_ci

THESIS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(THESIS_ROOT, 'two_way_analysis')

COVERAGE_VALUES = [0.2, 0.4, 0.6, 0.8, 1.0]
UPTAKE_VALUES = [0.2, 0.4, 0.6, 0.8, 1.0]
SCREENING_EFFICIENCY = 0.8      # как в сценарии 3
PGT_EFFICIENCY = 0.85           # как в сценарии 3

TARGET_YEAR = 2070
TARGET_WINDOW = 5               # 2066–2070
TARGET_REDUCTION_PCT = 25
METRIC = 'prevalence_total_pct'

# Последовательная шкала (один оттенок, светлый -> тёмный)
SEQUENTIAL_BLUE = ['#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b']


def cell_params(coverage: float, uptake: float, population_size: int) -> ModelParams:
    params = ModelParams.from_dictionary({
        'screening_coverage': coverage,
        'screening_efficiency': SCREENING_EFFICIENCY,
        'pgt_uptake': uptake,
        'pgt_efficiency': PGT_EFFICIENCY,
        'initial_population_size': population_size,
    })
    params.name = f'cov{coverage:g}_upt{uptake:g}'
    return params


def baseline_params(population_size: int) -> ModelParams:
    params = ModelParams.scenario_1()
    params.initial_population_size = population_size
    params.name = 'baseline'
    return params


def window_value(rows: list) -> float:
    """Средняя превалентность за окно TARGET_WINDOW лет до TARGET_YEAR включительно."""
    first = TARGET_YEAR - TARGET_WINDOW + 1
    return float(np.mean([r[METRIC] for r in rows if first <= r['year'] <= TARGET_YEAR]))


def _run_task(task):
    key, run_id, params, data = task
    rows = run_light_simulation(run_id, params, data, end_year=TARGET_YEAR + 1)
    return key, run_id, window_value(rows)


def run_grid(population_size: int, num_runs: int) -> pd.DataFrame:
    data = load_data()
    tasks = [(('baseline', None, None), r, baseline_params(population_size), data)
             for r in range(num_runs)]
    tasks += [(('cell', cov, upt), r, cell_params(cov, upt, population_size), data)
              for cov in COVERAGE_VALUES for upt in UPTAKE_VALUES for r in range(num_runs)]
    workers = choose_workers(len(tasks), population_size)
    print(f'{len(tasks)} прогонов, {workers} процессов')

    results = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_run_task, task) for task in tasks]
        # Счётчик готовых прогонов с оценкой оставшегося времени
        for f in tqdm(as_completed(futures), total=len(futures), desc='Сетка охват × ПГТ',
                      unit='прогон', ncols=90):
            key, run_id, value = f.result()
            results[(key, run_id)] = value

    rows = []
    for cov in COVERAGE_VALUES:
        for upt in UPTAKE_VALUES:
            # снижение относительно сценария 1 с тем же сидом, %
            reductions = [(1 - results[(('cell', cov, upt), r)] / results[(('baseline', None, None), r)]) * 100
                          for r in range(num_runs)]
            mean, half = mean_ci(reductions)
            rows.append({'screening_coverage': cov, 'pgt_uptake': upt,
                         'reduction_pct': mean, 'reduction_ci95': half,
                         'prevalence_pct': np.mean([results[(('cell', cov, upt), r)] for r in range(num_runs)]),
                         'baseline_prevalence_pct': np.mean([results[(('baseline', None, None), r)]
                                                             for r in range(num_runs)]),
                         'runs': num_runs, 'population_size': population_size})
    return pd.DataFrame(rows)


def minimal_coverage_table(df: pd.DataFrame, target: float = TARGET_REDUCTION_PCT) -> pd.DataFrame:
    """Для каждого уровня согласия на ПГТ — минимальный охват, при котором цель достигнута."""
    rows = []
    for upt in UPTAKE_VALUES:
        ok = df[(df['pgt_uptake'] == upt) & (df['reduction_pct'] >= target)]
        rows.append({'Согласие пар на ПГТ': upt,
                     f'Минимальный охват скринингом для снижения ≥{target}%':
                         ok['screening_coverage'].min() if len(ok) else 'не достигается'})
    return pd.DataFrame(rows)


def plot_heatmap(df: pd.DataFrame, output_path: str, target: float = TARGET_REDUCTION_PCT):
    grid = df.pivot(index='pgt_uptake', columns='screening_coverage', values='reduction_pct') \
        .reindex(index=UPTAKE_VALUES, columns=COVERAGE_VALUES)
    fig, ax = ps.new_figure(figsize=(9, 7.5))
    ax.grid(False)

    vmax = max(target * 2, np.nanmax(grid.values))
    cmap = LinearSegmentedColormap.from_list('seq_blue', SEQUENTIAL_BLUE)
    step = 0.2
    x_edges = np.array(COVERAGE_VALUES + [COVERAGE_VALUES[-1] + step]) - step / 2
    y_edges = np.array(UPTAKE_VALUES + [UPTAKE_VALUES[-1] + step]) - step / 2
    mesh = ax.pcolormesh(x_edges, y_edges, grid.values, cmap=cmap, vmin=0, vmax=vmax,
                         edgecolor=ps.SURFACE, linewidth=2)

    # Подписи в ячейках: тёмный текст на светлых ячейках, белый — на тёмных
    for i, upt in enumerate(UPTAKE_VALUES):
        for j, cov in enumerate(COVERAGE_VALUES):
            value = grid.values[i, j]
            dark_cell = value / vmax > 0.55
            ax.text(cov, upt, f'−{value:.0f}%' if value >= 0.5 else f'{-value:+.0f}%',
                    ha='center', va='center', fontsize=10.5,
                    color='white' if dark_cell else ps.INK,
                    fontweight='bold' if value >= target else 'normal')

    # Граница цели
    if np.nanmin(grid.values) < target < np.nanmax(grid.values):
        ax.contour(COVERAGE_VALUES, UPTAKE_VALUES, grid.values, levels=[target],
                   colors=ps.INK, linewidths=2, linestyles='--')

    ax.set_xticks(COVERAGE_VALUES, [f'{v:.0%}' for v in COVERAGE_VALUES])
    ax.set_yticks(UPTAKE_VALUES, [f'{v:.0%}' for v in UPTAKE_VALUES])
    ax.set_xlabel('Охват скринингом (доля пар, которым предложен тест)')
    ax.set_ylabel('Согласие выявленных пар высокого риска на ПГТ')
    ax.spines[['left', 'bottom']].set_visible(False)
    ax.tick_params(length=0)

    runs = int(df['runs'].iloc[0])
    size = int(df['population_size'].iloc[0])
    ps.set_titles(ax, f'Снижение превалентности FMF (0–49 лет) к {TARGET_YEAR} г. относительно S1',
                  f'Среднее за {TARGET_YEAR - TARGET_WINDOW + 1}–{TARGET_YEAR} гг.; '
                  f'чувствительность скрининга {SCREENING_EFFICIENCY:g}, успех ПГТ {PGT_EFFICIENCY:g}; '
                  .replace('.', ',') +
                  f'прогонов: {runs} × {size:,} агентов'.replace(',', ' '))
    cbar = fig.colorbar(mesh, ax=ax, fraction=0.04, pad=0.03)
    cbar.set_label('Снижение относительно статус-кво, %', color=ps.INK_2)
    cbar.outline.set_visible(False)
    legend = [Line2D([0], [0], color=ps.INK, lw=2, ls='--', label=f'граница цели: снижение на {target}%'),
              Line2D([0], [0], color='none', label='жирным — ячейки, где цель достигнута')]
    leg = ax.legend(handles=legend, loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=2)
    for t in leg.get_texts():
        t.set_color(ps.INK_2)
    ps.save(fig, output_path)


if __name__ == '__main__':
    size = int(sys.argv[1]) if len(sys.argv) > 1 else 50_000
    runs = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    result = run_grid(size, runs)
    result.to_csv(os.path.join(OUTPUT_DIR, 'two_way_grid.csv'), index=False)
    minimal = minimal_coverage_table(result)
    minimal.to_csv(os.path.join(OUTPUT_DIR, 'minimal_coverage.csv'), index=False,
                   sep=';', encoding='utf-8-sig')
    plot_heatmap(result, os.path.join(OUTPUT_DIR, 'two_way_heatmap.png'))
    print(result.pivot(index='pgt_uptake', columns='screening_coverage', values='reduction_pct').round(1))
    print(minimal.to_string(index=False))
    print(f'Сохранено в {OUTPUT_DIR}')
