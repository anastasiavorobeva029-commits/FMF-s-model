"""
Почему ассортативность браков почти не влияет на FMF в Армении: доказательство.

1. ТЕОРИЯ (эффект Валунда). Ассортативные браки не меняют частоту мутаций,
   они меняют только долю гомозигот. Если меньшинство (доля w) не несёт мутаций,
   а у большинства частота q, то
       при браках только внутри групп:  M/M = (1 - w) · q²
       при полном перемешивании:        M/M = ((1 - w) · q)²
   Максимально возможное снижение доли генотипов M/M = 1 - (1 - w) = w.
   То есть снижение ассортативности не может уменьшить долю уязвимых генотипов
   больше, чем на долю меньшинства в населении. В Армении это ~12% (перепись 1959 г.)
   и ~2% (переписи 2001 и 2011 гг.).

2. СКОЛЬКО БРАКОВ РЕАЛЬНО СМЕШАННЫЕ. Ассортативность a — это доля людей,
   целенаправленно ищущих партнёра своего этноса; остальные выбирают случайно.
   Доля смешанных браков у большинства = (1 - a) · w. При w = 10%:
   a = 0,85 -> 1,5%; a = 0,55 -> 4,5%; a = 0 -> 10%.

3. МОДЕЛЬ. Доля меньшинства в 1950 г. w × ассортативность после 2010 г. (0,85 и 0),
   остальное — сценарий 1. Эффект считается парно (один сид для обоих вариантов):
   снижение доли M/M в TARGET_YEAR при переходе от 0,85 к 0. Если механизм
   реализован верно, эффект растёт с w и не превышает теоретический потолок.

Запуск:
    python assortativity_analysis.py               # 50 000 агентов, 10 прогонов (~1 ч)
    python assortativity_analysis.py 20000 2       # пробный (ДИ слишком широкие для выводов)
Эффект при малой доле меньшинства — единицы процентов, а разброс доли M/M между
прогонами на 50 000 агентов ~5%, поэтому нужно не меньше 10 прогонов.
Результаты: thesis/assortativity_analysis/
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
from verification import load_data, mean_ci

THESIS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(THESIS_ROOT, 'assortativity_analysis')

MINORITY_SHARES = [0.02, 0.05, 0.10, 0.20, 0.30, 0.50]
HIGH_ASSORTATIVITY = 0.85      # статус-кво
LOW_ASSORTATIVITY = 0.0        # полное перемешивание — максимально возможный эффект
SCENARIO_3_ASSORTATIVITY = 0.55
YEARS = [2010, 2050, 2124]
TARGET_YEAR = 2124
METRICS = ['genetic_sick_pct', 'prevalence_total_pct']

# Реальная доля неармян по переписям (таблица «Национальные меньшинства», сумма основных групп)
CENSUS_MINORITY = {1959: 0.12, 1989: 0.07, 2011: 0.02}


def mixed_marriage_share(assortativity: float, minority_share: float) -> float:
    """Доля смешанных браков у большинства: (1 - a) · w."""
    return (1 - assortativity) * minority_share


def wahlund_ceiling(minority_share: float) -> float:
    """Максимальное снижение доли M/M при полном перемешивании, если меньшинство без мутаций."""
    return minority_share


def params_for(minority_share: float, assortativity: float, population_size: int) -> ModelParams:
    p = ModelParams.scenario_1()
    p.name = f'w{minority_share:g}_a{assortativity:g}'
    p.initial_population_size = population_size
    p.ethnic_assortativity = assortativity
    p.founder_ethnic_distribution = {'Armenian': 1 - minority_share, 'Other': minority_share}
    return p


def _run(task):
    w, a, run_id, size, data = task
    rows = run_light_simulation(run_id, params_for(w, a, size), data, end_year=TARGET_YEAR + 1)
    keep = []
    for r in rows:
        if r['year'] in YEARS:
            keep.append({'minority_share': w, 'assortativity': a, 'run_id': run_id, 'year': r['year'],
                         **{m: r[m] for m in METRICS},
                         'other_share_pct': r['other_share_pct'],
                         'mutant_freq_armenian': r['mutant_freq_armenian'],
                         'mutant_freq_other': r['mutant_freq_other']})
    return keep


def run_grid(population_size: int, num_runs: int, shares=MINORITY_SHARES) -> pd.DataFrame:
    data = load_data()
    tasks = [(w, a, r, population_size, data) for w in shares
             for a in (HIGH_ASSORTATIVITY, LOW_ASSORTATIVITY) for r in range(num_runs)]
    workers = choose_workers(len(tasks), population_size)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_run, t) for t in tasks]
        for f in tqdm(as_completed(futures), total=len(futures), desc='Доля меньшинства × ассортативность',
                      unit='прогон', ncols=90):
            rows.extend(f.result())
    return pd.DataFrame(rows)


def effect_table(raw: pd.DataFrame, year: int = TARGET_YEAR) -> pd.DataFrame:
    """Снижение доли M/M и превалентности при переходе 0,85 -> 0 (парно по сиду), с 95% ДИ."""
    sel = raw[raw['year'] == year]
    high = sel[sel['assortativity'] == HIGH_ASSORTATIVITY].set_index(['minority_share', 'run_id'])
    low = sel[sel['assortativity'] == LOW_ASSORTATIVITY].set_index(['minority_share', 'run_id'])
    rows = []
    for w in sorted(sel['minority_share'].unique()):
        row = {'Доля меньшинства в 1950 г., %': w * 100,
               'Смешанные браки у большинства при a = 0,85, %': mixed_marriage_share(HIGH_ASSORTATIVITY, w) * 100,
               'при a = 0,55 (S3), %': mixed_marriage_share(SCENARIO_3_ASSORTATIVITY, w) * 100,
               'при a = 0, %': mixed_marriage_share(LOW_ASSORTATIVITY, w) * 100,
               'Теоретический потолок снижения M/M, %': wahlund_ceiling(w) * 100}
        for m, label in [('genetic_sick_pct', 'M/M'), ('prevalence_total_pct', 'превалентности 0–49')]:
            reduction = (1 - low.loc[w, m] / high.loc[w, m]) * 100
            mean, half = mean_ci(reduction)
            row[f'Снижение {label} в модели, %'] = mean
            row[f'Снижение {label}, ±95% ДИ'] = half
        # потолок для фактически сложившихся частот (с учётом смешанных браков до 2010 г.)
        h = high.loc[w]
        share_o = h['other_share_pct'] / 100
        var = share_o * (1 - share_o) * (h['mutant_freq_armenian'] - h['mutant_freq_other']) ** 2
        q_mean = (1 - share_o) * h['mutant_freq_armenian'] + share_o * h['mutant_freq_other']
        row[f'Потолок при частотах групп {year} г., %'] = float((var / (q_mean ** 2 + var)).mean() * 100)
        rows.append(row)
    return pd.DataFrame(rows)


def plot_effect(table: pd.DataFrame, output_path: str, runs: int, size: int):
    fig, ax = ps.new_figure(figsize=(10, 6.5))
    w = table['Доля меньшинства в 1950 г., %']
    grid = np.linspace(0, w.max(), 100)

    ax.plot(grid, grid, color=ps.MUTED, lw=2, ls=(0, (5, 3)), zorder=2)
    ax.annotate('потолок в 1950 г.:\nснижение = доле меньшинства', (grid[70], grid[70]),
                xytext=(-12, 14), textcoords='offset points', ha='right', fontsize=9, color=ps.INK_2)
    # потолок при частотах, сложившихся к TARGET_YEAR (мутации уже проникли в меньшинство)
    realized = table[f'Потолок при частотах групп {TARGET_YEAR} г., %']
    ax.plot(w, realized, color=ps.MUTED, lw=1.5, ls=(0, (1, 2)), zorder=2)

    color = ps.SCENARIOS['S2']['color']
    y = table['Снижение M/M в модели, %']
    err = table['Снижение M/M, ±95% ДИ']
    ax.errorbar(w, y, yerr=err, fmt='o', ms=8, color=color, mec=ps.SURFACE, mew=2, lw=2,
                capsize=0, zorder=4)
    ax.plot(w, y, color=color, lw=2, zorder=3)
    for xi, yi in zip(w, y):
        ax.annotate(f'−{yi:.0f}%' if yi >= 0.5 else f'{-yi:+.0f}%', (xi, yi), xytext=(8, -12),
                    textcoords='offset points', fontsize=9, color=ps.INK_2)

    for i, (year, share) in enumerate(CENSUS_MINORITY.items()):
        ax.axvline(share * 100, color=ps.AXIS, lw=1, zorder=1)
        ax.text(share * 100 + 0.4, 0.97 - 0.08 * i, f'Армения {year}: {share:.0%}',
                transform=ax.get_xaxis_transform(), fontsize=8.5, color=ps.INK_2, va='top')

    ax.set_xlim(0, w.max() + 2)
    # масштаб — по точкам и теории; очень широкие ДИ (мало прогонов) обрезаются краем графика
    ax.set_ylim(min(0.0, float(y.min())) - 8, max(float(w.max()), float(y.max())) + 6)
    ax.set_xlabel('Доля этнического меньшинства без мутаций MEFV, %')
    ax.set_ylabel(f'Снижение доли генотипов M/M к {TARGET_YEAR} г., %')
    ps.set_titles(ax, 'Эффект межнациональных браков ограничен долей меньшинства',
                  'Ассортативность после 2010 г.: 0,85 → 0 (полное перемешивание); '
                  f'прогонов: {runs} × {size:,} агентов; усы — 95% ДИ'.replace(f'{size:,}', f'{size:,}'.replace(',', ' ')))
    legend = [Line2D([0], [0], color=color, lw=2, marker='o', ms=7, label='модель'),
              Line2D([0], [0], color=ps.MUTED, lw=2, ls=(0, (5, 3)),
                     label='теория: потолок при группах 1950 г.'),
              Line2D([0], [0], color=ps.MUTED, lw=1.5, ls=(0, (1, 2)),
                     label=f'теория: потолок при частотах групп {TARGET_YEAR} г.')]
    leg = ax.legend(handles=legend, loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=3)
    for t in leg.get_texts():
        t.set_color(ps.INK_2)
    ps.save(fig, output_path)


if __name__ == '__main__':
    size = int(sys.argv[1]) if len(sys.argv) > 1 else 50_000
    runs = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    raw = run_grid(size, runs)
    raw.to_csv(os.path.join(OUTPUT_DIR, 'assortativity_raw_runs.csv'), index=False)
    table = effect_table(raw)
    table.round(2).to_csv(os.path.join(OUTPUT_DIR, 'assortativity_effect.csv'), index=False,
                          sep=';', decimal=',', encoding='utf-8-sig')
    plot_effect(table, os.path.join(OUTPUT_DIR, 'assortativity_effect.png'), runs, size)
    pd.set_option('display.width', 250, 'display.max_columns', 20)
    print(table.round(2).to_string(index=False))
    print(f'Сохранено в {OUTPUT_DIR}')
