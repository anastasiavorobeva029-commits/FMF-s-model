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
усредняется за WINDOW лет, заканчивающихся TARGET_YEAR, — меньше шума.

Настройки (масштаб, годы, сетка, цель) — TwoWayParams в test_params.py.

Запуск:
    python two_way_analysis.py                # 50 000 агентов, 5 прогонов (~30–40 мин)
    # на 10 000 × 2 разброс между прогонами ±10–15 п.п. — карта неинформативна
    python two_way_analysis.py 20000 2        # пробный, быстрее
Результаты: thesis/two_way_analysis/
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from tqdm import tqdm

import plot_style as ps
from ModelParams import ModelParams
from run_optimized import choose_workers, run_light_simulation
from test_params import TwoWayParams
from verification import load_data, mean_ci


def cell_params(coverage: float, uptake: float, tw: TwoWayParams) -> ModelParams:
    params = ModelParams.from_dictionary({
        'screening_coverage': coverage,
        'screening_efficiency': tw.screening_efficiency,
        'pgt_uptake': uptake,
        'pgt_efficiency': tw.pgt_efficiency,
        'initial_population_size': tw.population,
    })
    params.name = f'cov{coverage:g}_upt{uptake:g}'
    return params


def baseline_params(tw: TwoWayParams) -> ModelParams:
    params = ModelParams.scenario_1()
    params.initial_population_size = tw.population
    params.name = 'baseline'
    return params


def window_value(rows: list, tw: TwoWayParams) -> float:
    """Среднее значение показателя за окно tw.window лет до tw.target_year включительно."""
    first = tw.target_year - tw.window + 1
    return float(np.mean([r[tw.metric] for r in rows if first <= r['year'] <= tw.target_year]))


def _run_task(task):
    key, run_id, params, tw, data = task
    rows = run_light_simulation(run_id, params, data, end_year=tw.target_year + 1)
    return key, run_id, window_value(rows, tw)


def run_grid(tw: TwoWayParams) -> pd.DataFrame:
    data = load_data()
    runs = range(tw.runs)
    tasks = [(('baseline', None, None), r, baseline_params(tw), tw, data) for r in runs]
    tasks += [(('cell', cov, upt), r, cell_params(cov, upt, tw), tw, data)
              for cov in tw.coverage_values for upt in tw.uptake_values for r in runs]
    workers = choose_workers(len(tasks), tw.population)
    print(f'{len(tasks)} прогонов, {workers} процессов')

    results = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_run_task, task) for task in tasks]
        # Счётчик готовых прогонов с оценкой оставшегося времени
        for f in tqdm(as_completed(futures), total=len(futures), desc='Сетка охват × ПГТ',
                      unit='прогон', ncols=90):
            key, run_id, value = f.result()
            results[(key, run_id)] = value

    baseline = [results[(('baseline', None, None), r)] for r in runs]
    rows = []
    for cov in tw.coverage_values:
        for upt in tw.uptake_values:
            cell = [results[(('cell', cov, upt), r)] for r in runs]
            # снижение относительно сценария 1 с тем же сидом, %
            mean, half = mean_ci([(1 - c / b) * 100 for c, b in zip(cell, baseline)])
            rows.append({'screening_coverage': cov, 'pgt_uptake': upt,
                         'reduction_pct': mean, 'reduction_ci95': half,
                         'prevalence_pct': np.mean(cell), 'baseline_prevalence_pct': np.mean(baseline),
                         'runs': tw.runs, 'population_size': tw.population})
    return pd.DataFrame(rows)


def minimal_coverage_table(df: pd.DataFrame, tw: TwoWayParams) -> pd.DataFrame:
    """Для каждого уровня согласия на ПГТ — минимальный охват, при котором цель достигнута."""
    target = tw.target_reduction_pct
    rows = []
    for upt in tw.uptake_values:
        ok = df[(df['pgt_uptake'] == upt) & (df['reduction_pct'] >= target)]
        rows.append({'Согласие пар на ПГТ': upt,
                     f'Минимальный охват скринингом для снижения ≥{target:g}%':
                         ok['screening_coverage'].min() if len(ok) else 'не достигается'})
    return pd.DataFrame(rows)


def plot_heatmap(df: pd.DataFrame, output_path: str, tw: TwoWayParams):
    target = tw.target_reduction_pct
    coverage, uptake = list(tw.coverage_values), list(tw.uptake_values)
    grid = df.pivot(index='pgt_uptake', columns='screening_coverage', values='reduction_pct') \
        .reindex(index=uptake, columns=coverage)
    fig, ax = ps.new_figure(figsize=(9, 7.5))
    ax.grid(False)

    vmax = max(target * 2, np.nanmax(grid.values))
    cmap = LinearSegmentedColormap.from_list('seq_blue', ps.SEQUENTIAL_BLUE)
    step = coverage[1] - coverage[0]
    x_edges = np.array(coverage + [coverage[-1] + step]) - step / 2
    y_edges = np.array(uptake + [uptake[-1] + step]) - step / 2
    mesh = ax.pcolormesh(x_edges, y_edges, grid.values, cmap=cmap, vmin=0, vmax=vmax,
                         edgecolor=ps.SURFACE, linewidth=2)

    # Подписи в ячейках: тёмный текст на светлых ячейках, белый — на тёмных
    for i, upt in enumerate(uptake):
        for j, cov in enumerate(coverage):
            value = grid.values[i, j]
            dark_cell = value / vmax > 0.55
            label = f'−{value:.0f}%' if value >= 0.5 else (f'+{-value:.0f}%' if value <= -0.5 else '0%')
            ax.text(cov, upt, label, ha='center', va='center', fontsize=10.5,
                    color='white' if dark_cell else ps.INK,
                    fontweight='bold' if value >= target else 'normal')

    # Граница цели
    if np.nanmin(grid.values) < target < np.nanmax(grid.values):
        ax.contour(coverage, uptake, grid.values, levels=[target],
                   colors=ps.INK, linewidths=2, linestyles='--')

    ax.set_xticks(coverage, [f'{v:.0%}' for v in coverage])
    ax.set_yticks(uptake, [f'{v:.0%}' for v in uptake])
    ax.set_xlabel('Охват скринингом (доля пар, которым предложен тест)')
    ax.set_ylabel('Согласие выявленных пар высокого риска на ПГТ')
    ax.spines[['left', 'bottom']].set_visible(False)
    ax.tick_params(length=0)

    runs = int(df['runs'].iloc[0])
    size = int(df['population_size'].iloc[0])
    ps.set_titles(ax, f'Снижение превалентности FMF (0–49 лет) к {tw.target_year} г. относительно S1',
                  f'Среднее за {tw.target_year - tw.window + 1}–{tw.target_year} гг.; '
                  f'чувствительность скрининга {tw.screening_efficiency:g}, успех ПГТ {tw.pgt_efficiency:g}; '
                  .replace('0.', '0,') +
                  f'прогонов: {runs} × {size:,} агентов'.replace(',', ' '))
    cbar = fig.colorbar(mesh, ax=ax, fraction=0.04, pad=0.03)
    cbar.set_label('Снижение относительно статус-кво, %', color=ps.INK_2)
    cbar.outline.set_visible(False)
    legend = [Line2D([0], [0], color=ps.INK, lw=2, ls='--', label=f'граница цели: снижение на {target:g}%'),
              Line2D([0], [0], color='none', label='жирным — ячейки, где цель достигнута')]
    leg = ax.legend(handles=legend, loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=2)
    for t in leg.get_texts():
        t.set_color(ps.INK_2)
    ps.save(fig, output_path)


if __name__ == '__main__':
    params = TwoWayParams()
    grid_file = os.path.join(params.output_dir, 'two_way_grid.csv')
    heatmap_file = os.path.join(params.output_dir, 'two_way_heatmap.png')
    if sys.argv[1:] == ['plot']:
        # перерисовать карту по сохранённой сетке, без новых прогонов
        plot_heatmap(pd.read_csv(grid_file), heatmap_file, params)
    else:
        if len(sys.argv) > 1:
            params.population = int(sys.argv[1])
        if len(sys.argv) > 2:
            params.runs = int(sys.argv[2])
        os.makedirs(params.output_dir, exist_ok=True)
        result = run_grid(params)
        result.to_csv(grid_file, index=False)
        minimal = minimal_coverage_table(result, params)
        minimal.to_csv(os.path.join(params.output_dir, 'minimal_coverage.csv'), index=False,
                       sep=';', encoding='utf-8-sig')
        plot_heatmap(result, heatmap_file, params)
        print(result.pivot(index='pgt_uptake', columns='screening_coverage', values='reduction_pct').round(1))
        print(minimal.to_string(index=False))
        print(f'Сохранено в {params.output_dir}')
