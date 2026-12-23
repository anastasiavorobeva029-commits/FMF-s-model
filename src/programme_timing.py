"""
Время программы: что даёт задержка старта, что будет после остановки и что происходит с носителями.

1. Болезнь и носители (carriers) — по готовым прогонам сценариев 1 и 3, без новых расчётов:
   распространённость снижается, а доля носителей почти нет.
2. Цена промедления — сценарий 3 целиком (скрининг, ПГТ, лечение, ассортативность) начинается
   в разные годы; скрининг и ПГТ стартуют одновременно. Сравнение — со сценарием 1.
3. Остановка — программа работает 30 лет, затем скрининг и ПГТ прекращаются
   (ModelParams.programme_end_year). Остальное из сценария 3 (лечение, ассортативность) остаётся.

Эффект считается парно: прогон k варианта сравнивается с прогоном k сценария 1 с тем же сидом.
Предотвращённые рождения — дети с двумя мутациями (генотип M/M; заболевают не все), счётчик модели,
пересчитанный на население Армении. В основном сценарии 3 скрининг идёт с 2010 г., ПГТ — с 2018 г.,
поэтому там предотвращённых рождений больше, чем при старте в 2027 г.
Настройки — ProgrammeTimingParams в test_params.py.

Запуск:
    python programme_timing.py             # 50 000 агентов, 20 прогонов на вариант
    python programme_timing.py 10000 4     # пробный, для выводов слишком шумный
    python programme_timing.py carriers    # только график «болезнь и носители»
    python programme_timing.py plot        # перерисовать по сохранённым прогонам
Результаты: thesis/programme_timing/
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from tqdm import tqdm

import plot_style as ps
from ModelParams import ModelParams
from run_optimized import choose_workers, run_light_simulation
from test_params import ProgrammeTimingParams
from verification import load_data, mean_ci

KEEP = ['year', 'scenario', 'seed', 'total_population', 'population_0_49', 'prevalence_total_pct',
        'genetic_sick_pct', 'carrier_frequency_pct', 'prevented_births_total', 'pgt_births']
BASELINE = 'Без программы'


def variants(tp: ProgrammeTimingParams) -> dict:
    """{название: параметры}: сценарий 1, сценарий 3 с разным стартом и с остановкой."""
    def programme(start, end=None):
        p = ModelParams.scenario_3()
        p.intervention_start_year = p.screening_start_year = p.pgt_start_year = start
        p.programme_end_year = end
        return p

    result = {BASELINE: ModelParams.scenario_1()}
    result.update({f'Старт в {y} г.': programme(y) for y in tp.start_years})
    end = tp.stop_start_year + tp.stop_after
    result[stop_name(tp)] = programme(tp.stop_start_year, end)
    for name, p in result.items():
        p.name, p.initial_population_size = name, tp.population
    return result


def stop_name(tp: ProgrammeTimingParams) -> str:
    return f'{tp.stop_start_year}–{tp.stop_start_year + tp.stop_after - 1} гг., затем остановка'


def _run_task(task):
    run_id, params, data, end_year = task
    return [{k: r[k] for k in KEEP} for r in run_light_simulation(run_id, params, data, end_year=end_year)]


def run_variants(tp: ProgrammeTimingParams) -> pd.DataFrame:
    data = load_data()
    tasks = [(r, p, data, tp.target_year + 1) for r in range(tp.runs) for p in variants(tp).values()]
    workers = choose_workers(len(tasks), tp.population)
    print(f'{len(tasks)} прогонов, {workers} процессов')
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_run_task, t) for t in tasks]
        for f in tqdm(as_completed(futures), total=len(futures), desc='Старт и остановка', unit='прогон', ncols=90):
            rows += f.result()
    df = pd.DataFrame(rows).sort_values(['scenario', 'seed', 'year'])
    df['population_size'] = tp.population
    return df


def summary_table(df: pd.DataFrame, tp: ProgrammeTimingParams) -> pd.DataFrame:
    """Снижение к target_year и предотвращённые рождения (среднее ± 95% ДИ по парам прогонов)."""
    scale = ModelParams.scenario_1().initial_population_size / df['population_size'].iloc[0]
    last = df[df['year'].between(tp.target_year - tp.window + 1, tp.target_year)]
    prevalence = last.groupby(['scenario', 'seed'])['prevalence_total_pct'].mean().unstack('scenario')
    prevented = (df[df['year'] == tp.target_year].set_index(['seed', 'scenario'])['prevented_births_total']
                 .unstack('scenario') * scale)
    first = f'Старт в {tp.start_years[0]} г.'
    rows = []
    for name in list(variants(tp))[1:]:
        reduction, reduction_ci = mean_ci((1 - prevalence[name] / prevalence[BASELINE]) * 100)
        cases, cases_ci = mean_ci(prevented[name])
        lost, lost_ci = mean_ci(prevented[first] - prevented[name])
        rows.append({'Вариант': name,
                     f'Снижение распространённости к {tp.target_year} г., %': round(reduction, 1),
                     '± ДИ, п.п.': round(reduction_ci, 1),
                     'Предотвращено рождений с двумя мутациями': round(cases), '± ДИ': round(cases_ci, 0),
                     f'Упущено по сравнению со стартом в {tp.start_years[0]} г.': round(lost),
                     '± ДИ (упущено)': round(lost_ci, 0)})
    return pd.DataFrame(rows)


def _plot(df, names, styles, path, marks=()):
    """Средняя по прогонам распространённость, 0–49 лет, скользящее среднее за 5 лет."""
    mean = df.groupby(['scenario', 'year'])['prevalence_total_pct'].mean().unstack('scenario').rolling(5).mean()
    mean = mean.loc[2010:]
    fig, ax = ps.new_figure()
    handles = []
    for name, (color, ls) in zip(names, styles):
        ax.plot(mean.index, mean[name], color=color, ls=ls, lw=1.5)
        handles.append(Line2D([0], [0], color=color, ls=ls, lw=1.5, label=name))
    for year, label in marks:
        ax.axvline(year, color=ps.MUTED, lw=0.9, ls=(0, (1, 2)), zorder=1)
        handles.append(Line2D([0], [0], color=ps.MUTED, lw=0.9, ls=(0, (1, 2)), label=label))
    ax.set_xlim(2010, mean.index.max())
    ax.set_ylim(0, None)
    ax.set_xlabel('Год')
    ax.set_ylabel(ps.metric_label('prevalence_total_pct'))
    ps.legend_below(ax, handles, ncol=2)
    ps.save(fig, path)


def plot_timing(df: pd.DataFrame, tp: ProgrammeTimingParams):
    grey, black = '#7f7f7f', ps.INK
    starts = [f'Старт в {y} г.' for y in tp.start_years]
    _plot(df, [BASELINE] + starts, [(grey, '-'), (black, '-'), (black, (0, (6, 3))), (black, (0, (1, 1.5)))],
          os.path.join(tp.output_dir, 'delay_prevalence.png'))
    end = tp.stop_start_year + tp.stop_after
    _plot(df, [BASELINE, f'Старт в {tp.stop_start_year} г.', stop_name(tp)],
          [(grey, '-'), (black, '-'), (black, (0, (6, 3)))],
          os.path.join(tp.output_dir, 'stop_prevalence.png'), marks=[(end, f'остановка ({end} г.)')])


def carriers_figure(tp: ProgrammeTimingParams) -> pd.DataFrame:
    """Распространённость и доля носителей в сценариях 1 и 3: рисунок и таблица за последние годы."""
    metrics = {'prevalence_total_pct': 'Больные, 0–49 лет, %', 'carrier_frequency_pct': 'Носители, все возрасты, %'}
    runs = {key: pd.read_csv(os.path.join(tp.scenarios_root, folder, 'monte_carlo_all_runs.csv'),
                             usecols=['year', 'run_id', *metrics])
            for folder, key in (('scenario_1', 'S1'), ('scenario_3', 'S3'))}
    # запас сверху, чтобы линии не сливались с рамкой
    ticks = {'prevalence_total_pct': [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6], 'carrier_frequency_pct': [0, 5, 10, 15, 20]}
    ps.apply_style()
    fig, axes = ps.plt.subplots(1, 2, figsize=(ps.TEXT_WIDTH, 3.4))
    rows = []
    for ax, (metric, label) in zip(axes, metrics.items()):
        ends = {}
        for key, data in runs.items():
            by_year = data.groupby('year')[metric].mean().loc[ps.PLOT_START:]
            style = ps.SCENARIOS[key]
            ax.plot(by_year.index, by_year, color=style['color'], ls=style['linestyle'], lw=1.5)
            ends[key] = by_year.loc[tp.target_year - tp.window + 1:tp.target_year].mean()
        ax.set_yticks(ticks[metric])
        ax.set_ylim(0, ticks[metric][-1])
        ax.set_xlim(ps.PLOT_START, tp.target_year)
        ax.set_xticks([2000, 2050, 2100])
        ax.set_xlabel('Год')
        ax.set_ylabel(label)
        rows.append({'Показатель': label, 'Сценарий 1': round(ends['S1'], 3), 'Сценарий 3': round(ends['S3'], 3),
                     'Изменение, %': round((ends['S3'] / ends['S1'] - 1) * 100, 1)})
    handles = [Line2D([0], [0], color=ps.SCENARIOS[k]['color'], ls=ps.SCENARIOS[k]['linestyle'], lw=1.5,
                      label=ps.SCENARIOS[k]['label']) for k in runs]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.02), ncol=2, frameon=False)
    ps.save(fig, os.path.join(tp.output_dir, 'carriers_vs_patients.png'))
    return pd.DataFrame(rows)


def save_table(table: pd.DataFrame, name: str, tp: ProgrammeTimingParams):
    table.to_csv(os.path.join(tp.output_dir, name), index=False, sep=';', encoding='utf-8-sig')
    print(table.to_string(index=False))


if __name__ == '__main__':
    params = ProgrammeTimingParams()
    raw_file = os.path.join(params.output_dir, 'programme_timing_raw_runs.csv')
    mode = sys.argv[1] if len(sys.argv) > 1 else ''
    if mode.isdigit():
        params.population = int(mode)
        params.runs = int(sys.argv[2]) if len(sys.argv) > 2 else params.runs
        # пробный запуск не затирает основные результаты
        params.output_dir += '_test'
        raw_file = os.path.join(params.output_dir, 'programme_timing_raw_runs.csv')
    os.makedirs(params.output_dir, exist_ok=True)
    save_table(carriers_figure(params), 'carriers_vs_patients.csv', params)
    if mode != 'carriers':
        if mode == 'plot':
            raw = pd.read_csv(raw_file)
        else:
            raw = run_variants(params)
            raw.to_csv(raw_file, index=False)
        save_table(summary_table(raw, params), 'programme_timing.csv', params)
        plot_timing(raw, params)
    print(f'Сохранено в {params.output_dir}')
