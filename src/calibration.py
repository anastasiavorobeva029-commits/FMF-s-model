"""
Калибровка модели FMF: подбор неизвестных параметров по сетке значений.

Для каждой ячейки сетки модель (сценарий 1, статус-кво) прогоняется до 2024 г.
несколько раз с одними и теми же сидами (метод общих случайных чисел). Результат
сравнивается с целевыми значениями, ошибка ячейки — среднеквадратичная
относительная ошибка по всем целям. Выбирается ячейка с наименьшей ошибкой.

Этап 1 — появление болезни (onset_prob по генотипам):
  цели: превалентность FMF 0–49 лет в 2020–2024 гг. (0,51%) и доли генотипов среди
  больных 0–49 лет (Kriegshäuser et al., 2018, табл. 1: гетерозиготы 25,33%,
  компаунд-гетерозиготы 58,26%, гомозиготы M694V 11,12%).
  Другие гомозиготы (≈ 5% пациентов) не подбираются: onset_prob = 0,005 из ModelParams.

Этап 2 — диагностика (наклон системной диагностики и множитель лёгких форм):
  цели: состоящие на учёте, % населения, 2012–2024 (регистр МЗ РА, Registered_total) и
  доля гетерозигот среди диагностированных пациентов (25,33%: пациенты центра —
  диагностированные). Вероятность диагностики = slope × (год − DIAGNOSIS_ZERO_YEAR),
  то есть год начала роста фиксирован, подбирается только скорость роста.
  onset_prob — из ModelParams (результат этапа 1).

Ошибка ячейки:
  этап 1: sqrt(среднее (модель / цель − 1)² по 4 целям);
  этап 2: sqrt((RMS ошибки регистра по годам² + ошибка доли гетерозигот²) / 2).

Настройки (масштаб, годы, сетки, пороги) — в calibration_params.py.

Запуск:
    python calibration.py                  # оба этапа, 50 000 агентов, 3 прогона на ячейку
    python calibration.py diagnosis        # только этап 2
    python calibration.py onset 20000 2    # только этап 1, пробный масштаб
Результаты: thesis/calibration/
"""
import itertools
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from tqdm import tqdm

import plot_style as ps
from GenerationSimulation import GenerationSimulation
from ModelParams import ModelParams
from run_optimized import choose_workers, seed_for_run
from verification import load_data
import calibration_params as P

TARGET_SHARES = {g: P.KRIEGSHAUSER_SHARES[g] for g in P.FITTED_GENOTYPES}   # %, цели подбора

GENOTYPE_LABELS = {'heterozygous': 'гетерозиготы', 'compound_heterozygous': 'компаунд',
                   'M694V_homozygous': 'гомозиготы M694V'}


# ---------------- Один прогон ----------------
def cell_params(cell: dict, population_size: int) -> ModelParams:
    p = ModelParams.scenario_1()
    p.initial_population_size = population_size
    if 'onset' in cell:
        p.onset_prob = dict(p.onset_prob, **cell['onset'])
    if 'slope' in cell:
        p.diagnosis_slope = cell['slope']
        p.diagnosis_intercept = -cell['slope'] * P.DIAGNOSIS_ZERO_YEAR
        p.diagnosis_severity_multiplier = dict(p.diagnosis_severity_multiplier, mild=cell['mild'])
    return p


def shares(agents: list) -> dict:
    n = len(agents)
    return {g: (sum(a.mutation_type == g for a in agents) / n * 100 if n else np.nan) for g in TARGET_SHARES}


def run_cell(task) -> dict:
    cell_id, cell, run_id, population_size, data = task
    seed = seed_for_run(run_id)
    random.seed(seed)
    np.random.seed(seed)
    sim = GenerationSimulation(cell_params(cell, population_size), *data, keep_dead_agents=False)
    rows = sim.run_simulation_with_calibration(run_id=run_id, fast_test=True, end_year=P.END_YEAR + 1)
    by_year = {r['year']: r for r in rows}
    sick = [a for a in sim.living.values() if a.clinical_status == 'symptomatic']
    result = {'cell_id': cell_id, 'run_id': run_id,
              'prevalence': float(np.mean([by_year[y]['prevalence_total_pct'] for y in P.PREVALENCE_WINDOW]))}
    for g, v in shares([a for a in sick if a.age < 50]).items():
        result[f'sick_share_{g}'] = v
    for g, v in shares([a for a in sick if a.is_diagnosed]).items():
        result[f'diagnosed_share_{g}'] = v
    for y in P.REGISTRY_YEARS:
        result[f'registered_{y}'] = by_year[y]['diagnosed_all_ages_pct']
    return result


def run_grid(cells: list, population_size: int, num_runs: int, desc: str) -> pd.DataFrame:
    data = load_data()
    tasks = [(i, cell, r, population_size, data) for i, cell in enumerate(cells) for r in range(num_runs)]
    rows = []
    with ProcessPoolExecutor(max_workers=choose_workers(len(tasks), population_size)) as ex:
        futures = [ex.submit(run_cell, t) for t in tasks]
        for f in tqdm(as_completed(futures), total=len(futures), desc=desc, unit='прогон', ncols=90):
            rows.append(f.result())
    return pd.DataFrame(rows).sort_values(['cell_id', 'run_id'])


def registry_targets() -> dict:
    real = pd.read_csv(P.REGISTRY_FILE)
    pct = real['Registered_total'] / real['Total population_Total'] * 100
    return {int(y): float(v) for y, v in zip(real['years'], pct) if int(y) in P.REGISTRY_YEARS}


# ---------------- Этап 1: появление болезни ----------------
def onset_cells() -> list:
    keys = list(P.ONSET_GRID)
    return [{'onset': dict(zip(keys, values))} for values in itertools.product(*P.ONSET_GRID.values())]


def onset_table(raw: pd.DataFrame, cells: list) -> pd.DataFrame:
    mean = raw.groupby('cell_id').mean(numeric_only=True)
    rows = []
    for i, cell in enumerate(cells):
        m = mean.loc[i]
        errors = [m['prevalence'] / P.TARGET_PREVALENCE - 1] + \
                 [m[f'sick_share_{g}'] / t - 1 for g, t in TARGET_SHARES.items()]
        row = {f'onset_prob {GENOTYPE_LABELS[g]}': v for g, v in cell['onset'].items()}
        row['Превалентность 0–49, %'] = m['prevalence']
        for g in TARGET_SHARES:
            row[f'Доля среди больных: {GENOTYPE_LABELS[g]}, %'] = m[f'sick_share_{g}']
        row['Ошибка, %'] = float(np.sqrt(np.mean(np.square(errors))) * 100)
        rows.append(row)
    return pd.DataFrame(rows).sort_values('Ошибка, %').reset_index(drop=True)


# ---------------- Этап 2: диагностика ----------------
def diagnosis_cells() -> list:
    return [{'slope': s, 'mild': m} for m in P.MILD_GRID for s in P.SLOPE_GRID]


def diagnosis_table(raw: pd.DataFrame, cells: list) -> pd.DataFrame:
    target = registry_targets()
    mean = raw.groupby('cell_id').mean(numeric_only=True)
    rows = []
    for i, cell in enumerate(cells):
        m = mean.loc[i]
        reg_errors = [m[f'registered_{y}'] / target[y] - 1 for y in P.REGISTRY_YEARS]
        reg_rms = float(np.sqrt(np.mean(np.square(reg_errors))))
        het_err = m['diagnosed_share_heterozygous'] / TARGET_SHARES['heterozygous'] - 1
        rows.append({
            'Наклон диагностики (slope)': cell['slope'],
            'Множитель лёгких форм': cell['mild'],
            'На учёте 2012, %': m['registered_2012'], 'На учёте 2024, %': m['registered_2024'],
            'Ошибка регистра (RMS), %': reg_rms * 100,
            **{f'Доля среди диагностированных: {GENOTYPE_LABELS[g]}, %': m[f'diagnosed_share_{g}']
               for g in TARGET_SHARES},
            'Ошибка доли гетерозигот, %': het_err * 100,
            'Ошибка, %': float(np.sqrt((reg_rms ** 2 + het_err ** 2) / 2) * 100),
        })
    return pd.DataFrame(rows).sort_values('Ошибка, %').reset_index(drop=True)


# ---------------- График поверхности ошибки ----------------
def plot_error_surface(table: pd.DataFrame, x: str, y: str, output_path: str, title: str, subtitle: str):
    grid = table.pivot(index=y, columns=x, values='Ошибка, %').sort_index()
    best = table.iloc[0]
    fig, ax = ps.new_figure(figsize=(10, 6.5))
    ax.grid(False)
    cmap = LinearSegmentedColormap.from_list('err', ['#0d366b', '#2a78d6', '#cfe1f7'])
    xs, ys = list(range(len(grid.columns))), list(range(len(grid.index)))
    mesh = ax.pcolormesh(xs + [len(xs)], ys + [len(ys)], grid.values, cmap=cmap, shading='flat',
                         edgecolors=ps.SURFACE, linewidth=2)
    vmax = np.nanmax(grid.values)
    for i, yv in enumerate(grid.index):
        for j, xv in enumerate(grid.columns):
            v = grid.values[i, j]
            is_best = xv == best[x] and yv == best[y]
            ax.text(j + 0.5, i + 0.5, f'{v:.1f}'.replace('.', ','), ha='center', va='center', fontsize=10,
                    color='white' if v / vmax < 0.45 else ps.INK, fontweight='bold' if is_best else 'normal')
            if is_best:
                ax.add_patch(Rectangle((j + 0.04, i + 0.04), 0.92, 0.92, fill=False, ec=ps.INK, lw=2))
    ax.set_xticks([j + 0.5 for j in xs], [f'{v:g}'.replace('.', ',') for v in grid.columns])
    ax.set_yticks([i + 0.5 for i in ys], [f'{v:g}'.replace('.', ',') for v in grid.index])
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ps.set_titles(ax, title, subtitle)
    cbar = fig.colorbar(mesh, ax=ax, fraction=0.04, pad=0.03)
    cbar.set_label('Ошибка относительно целей, % (меньше — лучше)', color=ps.INK_2)
    cbar.outline.set_visible(False)
    ps.save(fig, output_path)


def save_table(table: pd.DataFrame, name: str):
    table.round(6).to_csv(os.path.join(P.OUTPUT_DIR, f'{name}.csv'), index=False,
                          sep=';', decimal=',', encoding='utf-8-sig')


def scale_note(runs: int, size: int) -> str:
    return f'прогонов на ячейку: {runs} × ' + f'{size:,}'.replace(',', ' ') + ' агентов; рамка — лучшая ячейка'


def calibrate_onset(size: int, runs: int):
    cells = onset_cells()
    raw = run_grid(cells, size, runs, 'Этап 1: onset_prob')
    raw.to_csv(os.path.join(P.OUTPUT_DIR, 'onset_raw_runs.csv'), index=False)
    table = onset_table(raw, cells)
    save_table(table, 'onset_grid')
    # поверхность ошибки при лучшем значении для гетерозигот
    het_col = f'onset_prob {GENOTYPE_LABELS["heterozygous"]}'
    best_het = table.iloc[0][het_col]
    plot_error_surface(table[table[het_col] == best_het],
                       f'onset_prob {GENOTYPE_LABELS["compound_heterozygous"]}',
                       f'onset_prob {GENOTYPE_LABELS["M694V_homozygous"]}',
                       os.path.join(P.OUTPUT_DIR, 'onset_error_surface.png'),
                       'Калибровка появления симптомов: ошибка относительно целей',
                       f'Цели: превалентность 0–49 лет 0,51% и доли генотипов (Kriegshäuser 2018); '
                       f'onset_prob гетерозигот = {best_het:g}\n'.replace('.', ',') + scale_note(runs, size))
    print('\nЭтап 1, лучшие ячейки:\n' + table.head(5).round(6).to_string(index=False))
    print('Текущие значения ModelParams.onset_prob:', ModelParams.scenario_1().onset_prob)


def calibrate_diagnosis(size: int, runs: int):
    cells = diagnosis_cells()
    raw = run_grid(cells, size, runs, 'Этап 2: диагностика')
    raw.to_csv(os.path.join(P.OUTPUT_DIR, 'diagnosis_raw_runs.csv'), index=False)
    table = diagnosis_table(raw, cells)
    save_table(table, 'diagnosis_grid')
    plot_error_surface(table, 'Наклон диагностики (slope)', 'Множитель лёгких форм',
                       os.path.join(P.OUTPUT_DIR, 'diagnosis_error_surface.png'),
                       'Калибровка диагностики: ошибка относительно целей',
                       'Цели: регистр МЗ РА 2012–2024 и доля гетерозигот среди диагностированных (25,3%)\n'
                       + scale_note(runs, size))
    print('\nЭтап 2, лучшие ячейки:\n' + table.head(5).round(6).to_string(index=False))
    p = ModelParams.scenario_1()
    print(f'Текущие значения ModelParams: slope {p.diagnosis_slope}, '
          f'mild {p.diagnosis_severity_multiplier["mild"]}')


if __name__ == '__main__':
    args = sys.argv[1:]
    stages = [args.pop(0)] if args and args[0] in ('onset', 'diagnosis') else ['onset', 'diagnosis']
    size = int(args[0]) if len(args) > 0 else P.POPULATION
    runs = int(args[1]) if len(args) > 1 else P.RUNS
    os.makedirs(P.OUTPUT_DIR, exist_ok=True)
    pd.set_option('display.width', 250, 'display.max_columns', 20)
    if 'onset' in stages:
        calibrate_onset(size, runs)
    if 'diagnosis' in stages:
        calibrate_diagnosis(size, runs)
    print(f'\nСохранено в {P.OUTPUT_DIR}')
