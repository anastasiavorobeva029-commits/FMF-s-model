"""
Рисунки динамики каждого сценария (глава 3, раздел 3.2): четыре панели —
А численность населения, Б распространённость FMF (0–49 лет), В доля генотипов M/M,
Г суммарная частота мутантных аллелей MEFV. Линия — среднее по прогонам, полоса — размах
между прогонами; для Б–Г — центрированное скользящее среднее за 5 лет (не через 2010 и 2018 гг.).

Новых прогонов не делает: читает scenario_N/monte_carlo_all_runs.csv.

Запуск (из папки src):
    python scenario_dynamics_figures.py              # прогоны 1:1 из thesis/scenario_1..3
    python scenario_dynamics_figures.py <папка>      # прогоны из другой папки (scenario_1..3)
Результат: <папка>/comparison_all_scenarios/dynamics_scenario_N.png
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import plot_style as ps
from FMFmodel import _centered_mean

THESIS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WINDOW = 5

PANELS = [
    ('А — численность населения, млн', 'population_m', False),
    ('Б — распространённость FMF, 0–49 лет, %', 'prevalence_total_pct', True),
    ('В — доля генотипов M/M, %', 'true_prevalence_genetic', True),
    ('Г — частота мутантных аллелей, %', 'mutant_allele_pct', True),
]


def load_runs(root: str, scenario: str) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(root, scenario, 'monte_carlo_all_runs.csv'))
    df = df[['run_id', 'year', 'population_total', 'prevalence_total_pct',
             'true_prevalence_genetic', 'carrier_frequency_pct']].copy()
    df['population_m'] = df['population_total'] / 1e6
    # частота аллеля: у гетерозиготы один мутантный аллель, у генотипа M/M — два
    df['mutant_allele_pct'] = (df['carrier_frequency_pct'] + 2 * df['true_prevalence_genetic']) / 2
    return df


def smooth(series: pd.Series) -> pd.Series:
    """Скользящее среднее по годам, не переходящее через начало скрининга и ПГТ."""
    period = np.searchsorted([ps.INTERVENTION_YEAR, ps.PGT_YEAR], series.index, side='right')
    return series.groupby(period).transform(lambda s: _centered_mean(s, WINDOW))


def plot_dynamics(df: pd.DataFrame, scenario: str, path: str):
    ps.apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(ps.TEXT_WIDTH, 5.6), sharex=True)
    key = ps.SCENARIO_KEYS[scenario]
    pgt = scenario != 'scenario_1'
    for ax, (title, col, smoothed) in zip(axes.flat, PANELS):
        wide = df.pivot(index='year', columns='run_id', values=col).sort_index()
        mean, low, high = wide.mean(axis=1), wide.min(axis=1), wide.max(axis=1)
        if smoothed:
            mean, low, high = smooth(mean), smooth(low), smooth(high)
        ps.plot_scenario(ax, wide.index, mean, key, low, high)
        ps.add_timeline_marks(ax, pgt=pgt)
        ax.set_title(title, loc='left', fontsize=ps.FONT_SIZE_SMALL)
        ax.set_xlim(1950, ps.PLOT_END)
        if col in ('prevalence_total_pct', 'true_prevalence_genetic'):
            ax.set_ylim(bottom=0)
    for ax in axes[1]:
        ax.set_xlabel('Год')
    ps.save(fig, path)


if __name__ == '__main__':
    root = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else THESIS_ROOT
    out_dir = os.path.join(root, 'comparison_all_scenarios')
    os.makedirs(out_dir, exist_ok=True)
    for scenario in ('scenario_1', 'scenario_2', 'scenario_3'):
        path = os.path.join(out_dir, f'dynamics_{scenario}.png')
        plot_dynamics(load_runs(root, scenario), scenario, path)
        print(f'Сохранено: {path}')
