"""
Калибровка модели FMF: подбор неизвестных параметров по сетке значений.

Для каждой ячейки сетки модель (сценарий 1, статус-кво) прогоняется до 2024 г.
несколько раз с одними и теми же сидами (метод общих случайных чисел). Результат
сравнивается с целевыми значениями, ошибка ячейки — среднеквадратичная
относительная ошибка по всем целям. Выбирается ячейка с наименьшей ошибкой.

Этап 1 — появление болезни (onset_prob по генотипам):
  цели: превалентность FMF 0–49 лет в 2020–2024 гг. (0,51%) и доли генотипов среди
  больных 0–49 лет (Kriegshäuser et al., 2018, табл. 1: гетерозиготы 25,33%,
  компаунд-гетерозиготы 58,26%, гомозиготы M694V 11,12%, другие гомозиготы 5,13%).

  Сетка грубая, а у ячейки всего несколько прогонов, поэтому значения выбираются по
  поверхности отклика: каждый показатель приближается квадратичной регрессией по всем
  ячейкам, и оптимум ищется на мелкой сетке внутри диапазона (onset_surface_optimum.csv).

Этап 2 — диагностика (наклон системной диагностики и множитель лёгких форм):
  цели: состоящие на учёте, % населения, 2012–2024 (регистр МЗ РА, Registered_total) и
  доля гетерозигот среди диагностированных пациентов (25,33%: пациенты центра —
  диагностированные). Вероятность диагностики = slope × (год − diagnosis_zero_year),
  то есть год начала роста фиксирован, подбирается только скорость роста.
  onset_prob — из ModelParams (результат этапа 1).

Этап 2, уточнение — мелкий шаг наклона в найденном минимуме (множитель 0,6) и больше
  прогонов на ячейку: грубая сетка дала плоский минимум, где различия ячеек меньше шума.
  График: ошибка каждого прогона (точки) и ошибка среднего (линия) против наклона.

Ошибка ячейки:
  этап 1: sqrt(среднее (модель / цель − 1)² по 5 целям);
  этап 2: sqrt((RMS ошибки регистра по годам² + ошибка доли гетерозигот²) / 2).

Настройки (масштаб, годы, сетки, цели) — CalibrationParams в calibration_params.py.

Запуск:
    python calibration.py                  # оба этапа, 50 000 агентов, 3 прогона на ячейку
    python calibration.py diagnosis        # только этап 2
    python calibration.py surface          # оптимум этапа 1 по сохранённой сетке, без прогонов
    python calibration.py refine           # уточнение этапа 2 (20 прогонов на ячейку, ~20–30 мин)
    python calibration.py onset 20000 2    # только этап 1, пробный масштаб
Результаты: thesis/calibration/
"""
import dataclasses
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
from calibration_params import CalibrationParams
from run_optimized import choose_workers, seed_for_run
from verification import load_data


# ---------------- Один прогон ----------------
def cell_params(cell: dict, cp: CalibrationParams) -> ModelParams:
    p = ModelParams.scenario_1()
    p.initial_population_size = cp.population
    if 'onset' in cell:
        p.onset_prob = dict(p.onset_prob, **cell['onset'])
    if 'slope' in cell:
        p.diagnosis_slope = cell['slope']
        p.diagnosis_intercept = -cell['slope'] * cp.diagnosis_zero_year
        p.diagnosis_severity_multiplier = dict(p.diagnosis_severity_multiplier, mild=cell['mild'])
    return p


def shares(agents: list, genotypes) -> dict:
    n = len(agents)
    return {g: (sum(a.mutation_type == g for a in agents) / n * 100 if n else np.nan) for g in genotypes}


def run_cell(task) -> dict:
    cell_id, cell, run_id, cp, data = task
    seed = seed_for_run(run_id)
    random.seed(seed)
    np.random.seed(seed)
    sim = GenerationSimulation(cell_params(cell, cp), *data, keep_dead_agents=False)
    rows = sim.run_simulation_with_calibration(run_id=run_id, fast_test=True, end_year=cp.end_year + 1)
    by_year = {r['year']: r for r in rows}
    sick = [a for a in sim.living.values() if a.clinical_status == 'symptomatic']
    result = {'cell_id': cell_id, 'run_id': run_id,
              'prevalence': float(np.mean([by_year[y]['prevalence_total_pct'] for y in cp.prevalence_years]))}
    for g, v in shares([a for a in sick if a.age < 50], cp.fitted_genotypes).items():
        result[f'sick_share_{g}'] = v
    for g, v in shares([a for a in sick if a.is_diagnosed], cp.fitted_genotypes).items():
        result[f'diagnosed_share_{g}'] = v
    for y in cp.registry_years:
        result[f'registered_{y}'] = by_year[y]['diagnosed_all_ages_pct']
    return result


def run_grid(cells: list, cp: CalibrationParams, desc: str) -> pd.DataFrame:
    data = load_data()
    tasks = [(i, cell, r, cp, data) for i, cell in enumerate(cells) for r in range(cp.runs)]
    rows = []
    with ProcessPoolExecutor(max_workers=choose_workers(len(tasks), cp.population)) as ex:
        futures = [ex.submit(run_cell, t) for t in tasks]
        for f in tqdm(as_completed(futures), total=len(futures), desc=desc, unit='прогон', ncols=90):
            rows.append(f.result())
    return pd.DataFrame(rows).sort_values(['cell_id', 'run_id'])


def registry_targets(cp: CalibrationParams) -> dict:
    real = pd.read_csv(cp.registry_file)
    pct = real['Registered_total'] / real['Total population_Total'] * 100
    return {int(y): float(v) for y, v in zip(real['years'], pct) if int(y) in cp.registry_years}


# ---------------- Этап 1: появление болезни ----------------
def onset_cells(cp: CalibrationParams) -> list:
    keys = list(cp.onset_grid)
    return [{'onset': dict(zip(keys, values))} for values in itertools.product(*cp.onset_grid.values())]


def onset_table(raw: pd.DataFrame, cells: list, cp: CalibrationParams) -> pd.DataFrame:
    labels = cp.genotype_labels
    mean = raw.groupby('cell_id').mean(numeric_only=True)
    rows = []
    for i, cell in enumerate(cells):
        m = mean.loc[i]
        errors = [m['prevalence'] / cp.target_prevalence - 1] + \
                 [m[f'sick_share_{g}'] / t - 1 for g, t in cp.target_shares.items()]
        row = {f'onset_prob {labels[g]}': v for g, v in cell['onset'].items()}
        row['Превалентность 0–49, %'] = m['prevalence']
        for g in cp.target_shares:
            row[f'Доля среди больных: {labels[g]}, %'] = m[f'sick_share_{g}']
        row['Ошибка, %'] = float(np.sqrt(np.mean(np.square(errors))) * 100)
        rows.append(row)
    return pd.DataFrame(rows).sort_values('Ошибка, %').reset_index(drop=True)


def quadratic_features(x: np.ndarray) -> np.ndarray:
    """Свободный член, параметры, их квадраты и попарные произведения."""
    n = x.shape[1]
    return np.column_stack([np.ones(len(x))] + [x[:, i] for i in range(n)]
                           + [x[:, i] * x[:, j] for i in range(n) for j in range(i, n)])


def onset_surface(table: pd.DataFrame, cp: CalibrationParams) -> tuple:
    """
    Поверхность отклика: каждый показатель (превалентность, доли генотипов) приближается
    квадратичной регрессией по средним всех ячеек сетки. Так используются все прогоны сразу,
    и шум отдельной ячейки сглаживается. Оптимум ищется на мелкой сетке внутри диапазона
    исходной сетки (без экстраполяции). Возвращает (оптимум, качество приближения).
    """
    labels = cp.genotype_labels
    pcols = [f'onset_prob {labels[g]}' for g in cp.onset_grid]
    ycols = ['Превалентность 0–49, %'] + [f'Доля среди больных: {labels[g]}, %' for g in cp.target_shares]
    targets = np.array([cp.target_prevalence] + list(cp.target_shares.values()))
    features = quadratic_features(table[pcols].to_numpy())
    coef = np.linalg.lstsq(features, table[ycols].to_numpy(), rcond=None)[0]
    resid = table[ycols].to_numpy() - features @ coef
    fit = pd.DataFrame({'Показатель': ycols,
                        'R²': 1 - resid.var(axis=0) / table[ycols].to_numpy().var(axis=0),
                        'Остаточное SD': resid.std(axis=0)})
    fine = np.array(list(itertools.product(
        *[np.linspace(min(v), max(v), cp.surface_steps) for v in cp.onset_grid.values()])))
    pred = quadratic_features(fine) @ coef
    error = np.sqrt(np.mean(np.square(pred / targets - 1), axis=1)) * 100
    best = int(np.argmin(error))
    optimum = pd.DataFrame([{**dict(zip(pcols, fine[best])), **dict(zip(ycols, pred[best])),
                             'Ошибка, %': error[best]}])
    return optimum, fit


# ---------------- Этап 2: диагностика ----------------
def diagnosis_cells(cp: CalibrationParams) -> list:
    return [{'slope': s, 'mild': m} for m in cp.mild_grid for s in cp.slope_grid]


def diagnosis_table(raw: pd.DataFrame, cells: list, cp: CalibrationParams) -> pd.DataFrame:
    target = registry_targets(cp)
    first, last = cp.registry_years[0], cp.registry_years[-1]
    mean = raw.groupby('cell_id').mean(numeric_only=True)
    rows = []
    for i, cell in enumerate(cells):
        m = mean.loc[i]
        reg_errors = [m[f'registered_{y}'] / target[y] - 1 for y in cp.registry_years]
        reg_rms = float(np.sqrt(np.mean(np.square(reg_errors))))
        het_err = m['diagnosed_share_heterozygous'] / cp.target_shares['heterozygous'] - 1
        rows.append({
            'Наклон диагностики (slope)': cell['slope'],
            'Множитель лёгких форм': cell['mild'],
            f'На учёте {first}, %': m[f'registered_{first}'], f'На учёте {last}, %': m[f'registered_{last}'],
            'Ошибка регистра (RMS), %': reg_rms * 100,
            **{f'Доля среди диагностированных: {cp.genotype_labels[g]}, %': m[f'diagnosed_share_{g}']
               for g in cp.target_shares},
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


def save_table(table: pd.DataFrame, name: str, cp: CalibrationParams):
    table.round(6).to_csv(os.path.join(cp.output_dir, f'{name}.csv'), index=False,
                          sep=';', decimal=',', encoding='utf-8-sig')


def scale_note(cp: CalibrationParams) -> str:
    return f'прогонов на ячейку: {cp.runs} × ' + f'{cp.population:,}'.replace(',', ' ') + \
        ' агентов; рамка — лучшая ячейка'


def calibrate_onset(cp: CalibrationParams):
    labels = cp.genotype_labels
    cells = onset_cells(cp)
    raw = run_grid(cells, cp, 'Этап 1: onset_prob')
    raw.to_csv(os.path.join(cp.output_dir, 'onset_raw_runs.csv'), index=False)
    table = onset_table(raw, cells, cp)
    save_table(table, 'onset_grid', cp)
    # поверхность ошибки при лучших значениях для гетерозигот и других гомозигот
    het_col = f'onset_prob {labels["heterozygous"]}'
    other_col = f'onset_prob {labels["other_homozygous"]}'
    best_het, best_other = table.iloc[0][het_col], table.iloc[0][other_col]
    plot_error_surface(table[(table[het_col] == best_het) & (table[other_col] == best_other)],
                       f'onset_prob {labels["compound_heterozygous"]}',
                       f'onset_prob {labels["M694V_homozygous"]}',
                       os.path.join(cp.output_dir, 'onset_error_surface.png'),
                       'Калибровка появления симптомов: ошибка относительно целей',
                       f'Цели: превалентность 0–49 лет {cp.target_prevalence:g}% и доли генотипов '
                       f'(Kriegshäuser 2018); onset_prob гетерозигот = {best_het:g}, '
                       f'других гомозигот = {best_other:g}\n'.replace('.', ',')
                       + scale_note(cp))
    print('\nЭтап 1, лучшие ячейки:\n' + table.head(5).round(6).to_string(index=False))
    report_onset_surface(table, cp)


def report_onset_surface(table: pd.DataFrame, cp: CalibrationParams):
    optimum, fit = onset_surface(table, cp)
    save_table(optimum, 'onset_surface_optimum', cp)
    save_table(fit, 'onset_surface_fit', cp)
    print('\nПоверхность отклика (квадратичная регрессия по всем ячейкам):\n' + fit.round(3).to_string(index=False))
    print('\nОптимум поверхности (предсказанные значения):\n' + optimum.round(6).to_string(index=False))
    print('Текущие значения ModelParams.onset_prob:', ModelParams.scenario_1().onset_prob)


def plot_refine(raw: pd.DataFrame, table: pd.DataFrame, cells: list, cp: CalibrationParams, output_path: str):
    """Уточнение: ошибка против наклона — каждый прогон (точки) и среднее по прогонам (линия)."""
    x = 'Наклон диагностики (slope)'
    per_run = pd.concat([diagnosis_table(raw[raw['run_id'] == r], cells, cp) for r in sorted(raw['run_id'].unique())])
    mean = table.sort_values(x)
    current = ModelParams.scenario_1().diagnosis_slope
    fig, ax = ps.new_figure(figsize=(10, 6))
    ax.scatter(per_run[x], per_run['Ошибка, %'], s=14, color=ps.AXIS, zorder=2, label='отдельные прогоны')
    ax.plot(mean[x], mean['Ошибка, %'], color=ps.SEQUENTIAL_BLUE[-1], lw=2.2, marker='o', zorder=3,
            label='среднее по прогонам')
    ax.plot(mean[x], mean['Ошибка регистра (RMS), %'], color=ps.SEQUENTIAL_BLUE[3], lw=1.5, ls='--', zorder=3,
            label='в т.ч. ошибка регистра')
    ax.axvline(current, color=ps.INK, lw=1, ls=':', zorder=1)
    ax.text(current, ax.get_ylim()[1], f' ModelParams: {current:g}'.replace('.', ','), va='top', ha='left',
            fontsize=9, color=ps.INK_2)
    ax.set_xticks(mean[x], [f'{v:g}'.replace('.', ',') for v in mean[x]])
    ax.set_xlabel(x)
    ax.set_ylabel('Ошибка относительно целей, %')
    ax.legend(frameon=False, loc='upper right')
    mild = ', '.join(f'{v:g}' for v in cp.mild_grid).replace('.', ',')
    ps.set_titles(ax, 'Уточнение калибровки диагностики',
                  f'Множитель лёгких форм {mild}; прогонов на ячейку: {cp.runs} × '
                  + f'{cp.population:,}'.replace(',', ' ') + ' агентов')
    ps.save(fig, output_path)


def calibrate_diagnosis(cp: CalibrationParams, name: str = 'diagnosis'):
    cells = diagnosis_cells(cp)
    raw = run_grid(cells, cp, 'Этап 2: диагностика')
    raw.to_csv(os.path.join(cp.output_dir, f'{name}_raw_runs.csv'), index=False)
    table = diagnosis_table(raw, cells, cp)
    save_table(table, f'{name}_grid', cp)
    if len(cp.mild_grid) == 1:
        plot_refine(raw, table, cells, cp, os.path.join(cp.output_dir, f'{name}_error.png'))
    else:
        plot_error_surface(table, 'Наклон диагностики (slope)', 'Множитель лёгких форм',
                           os.path.join(cp.output_dir, f'{name}_error_surface.png'),
                           'Калибровка диагностики: ошибка относительно целей',
                           f'Цели: регистр МЗ РА {cp.registry_years[0]}–{cp.registry_years[-1]} и доля гетерозигот '
                           f'среди диагностированных ({cp.target_shares["heterozygous"]:g}%)\n'.replace('.', ',')
                           + scale_note(cp))
    print('\nЭтап 2, лучшие ячейки:\n' + table.head(5).round(6).to_string(index=False))
    p = ModelParams.scenario_1()
    print(f'Текущие значения ModelParams: slope {p.diagnosis_slope}, '
          f'mild {p.diagnosis_severity_multiplier["mild"]}')


if __name__ == '__main__':
    args = sys.argv[1:]
    stages = [args.pop(0)] if args and args[0] in ('onset', 'surface', 'diagnosis', 'refine') \
        else ['onset', 'diagnosis']
    params = CalibrationParams()
    if 'refine' in stages:
        params = dataclasses.replace(params, slope_grid=params.refine_slope_grid,
                                     mild_grid=params.refine_mild_grid, runs=params.refine_runs)
    if len(args) > 0:
        params.population = int(args[0])
    if len(args) > 1:
        params.runs = int(args[1])
    os.makedirs(params.output_dir, exist_ok=True)
    pd.set_option('display.width', 250, 'display.max_columns', 20)
    if 'onset' in stages:
        calibrate_onset(params)
    if 'surface' in stages:
        # оптимум по сохранённой сетке этапа 1, без новых прогонов
        report_onset_surface(pd.read_csv(os.path.join(params.output_dir, 'onset_grid.csv'),
                                         sep=';', decimal=','), params)
    if 'diagnosis' in stages:
        calibrate_diagnosis(params)
    if 'refine' in stages:
        calibrate_diagnosis(params, 'diagnosis_refined')
    print(f'\nСохранено в {params.output_dir}')
