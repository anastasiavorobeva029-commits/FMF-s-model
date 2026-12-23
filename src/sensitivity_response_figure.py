"""
Торнадо-диаграмма анализа чувствительности сценария 3 с подписями для слайда:
у каждого параметра — диапазон, который он проходит, у каждого столбца — значение S.
Читает sensitivity_scenario_3/sensitivity_indices.csv и sensitivity_metadata.json; новых расчётов не делает.

Запуск: python src/sensitivity_response_figure.py
"""
import json
import os

import numpy as np
import pandas as pd
from matplotlib.patches import Patch

import plot_style as ps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FOLDER = os.path.join(ROOT, 'sensitivity_scenario_3')
METRIC = 'prevalence_total_pct'


def fmt(x: float) -> str:
    return f'{x:g}'.replace('.', ',')


def main():
    idx = pd.read_csv(os.path.join(FOLDER, 'sensitivity_indices.csv'))
    df = idx[idx.metric == METRIC].assign(abs_index=lambda d: d.sensitivity_index.abs()).sort_values('abs_index')

    fig, ax = ps.new_figure((ps.TEXT_WIDTH, 1.4 + 0.45 * len(df)))
    values = df.sensitivity_index.to_numpy() * 100
    errors = df.sensitivity_index_ci95.to_numpy() * 100
    labels = [f'{ps.param_label(p)}\n{fmt(lo)} → {fmt(hi)}'
              for p, lo, hi in zip(df.parameter, df.tested_min, df.tested_max)]
    y = np.arange(len(df))

    ax.barh(y, values, height=0.5, color=[ps.POSITIVE if v >= 0 else ps.NEGATIVE for v in values],
            edgecolor=ps.INK, lw=0.6, zorder=3)
    ax.errorbar(values, y, xerr=errors, fmt='none', ecolor=ps.INK, elinewidth=0.8, capsize=3, zorder=4)
    ax.axvline(0, color=ps.INK, lw=0.8, zorder=2)
    ax.set_yticks(y, labels)

    # значение S за концом уса; * — значимо с поправкой Холма
    for yi, v, e, p in zip(y, values, errors, df.p_holm):
        text = f'{v:+.0f}%'.replace('-', '−') + ('*' if p < 0.05 else '')
        if v <= -20:      # длинный тёмный столбец: подпись внутри, у нуля, белым
            ax.text(-2, yi, text, va='center', ha='right', fontsize=ps.FONT_SIZE, color='white', zorder=5)
        elif v >= 0:
            ax.text(v + e + 2, yi, text, va='center', ha='left', fontsize=ps.FONT_SIZE_SMALL)
        else:
            ax.text(v - e - 2, yi, text, va='center', ha='right', fontsize=ps.FONT_SIZE_SMALL)

    ax.set_xlim(-90, 35)
    ax.set_xlabel('Изменение распространённости при росте параметра\nот минимума до максимума, % от сценария 3')
    ps.legend_below(ax, [Patch(facecolor=ps.NEGATIVE, edgecolor=ps.INK, lw=0.6, label='больных меньше'),
                         Patch(facecolor=ps.POSITIVE, edgecolor=ps.INK, lw=0.6, label='больных больше')],
                    ncol=2)
    out = os.path.join(FOLDER, 'tornado_prevalence_total_pct_labeled.png')
    ps.save(fig, out)
    print(out)


if __name__ == '__main__':
    main()
