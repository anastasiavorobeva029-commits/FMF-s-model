import os
import shutil
import time
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))
import plot_style as ps  # noqa: E402  (единые цвета и подписи сценариев)

# Отключаем интерактивный режим matplotlib
plt.ioff()


def clear_results_folder(base_folder, force_clear=True):
    """Очищает папку с результатами перед записью новых данных"""
    if force_clear and os.path.exists(base_folder):
        shutil.rmtree(base_folder, ignore_errors=True)
        time.sleep(0.2)
    os.makedirs(base_folder, exist_ok=True)
    return base_folder


def results_of_scenarios(scenario_name, force_recreate=True):
    base_folder = f'results_{scenario_name}'
    subfolders = ['tables', 'figures', 'statistics']

    if force_recreate:
        base_folder = clear_results_folder(base_folder, force_clear=True)
    else:
        os.makedirs(base_folder, exist_ok=True)

    for subfolder in subfolders:
        os.makedirs(os.path.join(base_folder, subfolder), exist_ok=True)

    return base_folder

def _find_file(possible_paths):
    for p in possible_paths:
        if os.path.exists(p):
            return p
    return None


def load_data_from_files(scenario_path):
    """Возвращает DataFrame с накопленными случаями (превалентность)"""
    # --- реальные данные ---
    x_path = _find_file(['FMF_data2.csv', os.path.join('..', 'FMF_data2.csv')])
    x = pd.read_csv(x_path)
    x = x.rename(columns={'years': 'year'})
    x['year'] = x['year'].astype(int)

    # --- модельные данные ---
    y_path = _find_file([
        os.path.join(scenario_path, 'yearly_median_1950_2125.csv'),
        'yearly_median_1950_2125.csv',
        os.path.join('..', scenario_path, 'yearly_median_1950_2125.csv'),
    ])
    y = pd.read_csv(y_path)
    y['year'] = y['year'].astype(int)

    common = sorted(set(x['year']).intersection(set(y['year'])))
    x_f = x[x['year'].isin(common)].sort_values('year').reset_index(drop=True)
    y_f = y[y['year'].isin(common)].sort_values('year').reset_index(drop=True)

    # Все показатели — по ВСЕМ возрастам: числитель и знаменатель из одной группы,
    # как в данных МЗ РА (Registered_total и Total first time — все возрасты).
    data = pd.DataFrame({
        'year': y_f['year'].values,

        # Модель: все больные (с симптомами), все возрасты / всё население
        'model_affected_pct': y_f['prevalence_all_ages_pct_median'].values,

        # Модель: все диагностированные (состоят на учёте), все возрасты / всё население
        'model_diagnosed_pct': y_f['diagnosed_all_ages_pct_median'].values,
        'model_diagnosed_ci_low': y_f['diagnosed_all_ages_pct_ci_low'].values,
        'model_diagnosed_ci_high': y_f['diagnosed_all_ages_pct_ci_high'].values,

        # Модель: впервые диагностированные за год / всё население
        'model_new_pct': y_f['new_diagnoses_pct_median'].values,
        'model_new_ci_low': y_f['new_diagnoses_pct_ci_low'].values,
        'model_new_ci_high': y_f['new_diagnoses_pct_ci_high'].values,

        # Реальность: все состоящие на учёте (накопленный показатель)
        'real_registered_pct': (x_f['Registered_total'] / x_f['Total population_Total'] * 100).values,
        # Реальность: впервые зарегистрированные за год
        'real_first_time_pct': (x_f['Total first time_Total'] / x_f['Total population_Total'] * 100).values,
        'real_population_abs': x_f['Total population_Total'].values,
    })

    print(f"  Загружено {len(data)} лет: {data['year'].min()}–{data['year'].max()}")
    return data


def _bar_pair(ax, years, model_vals, real_vals, model_color, model_label, real_label,
              model_err=None):
    """Пара столбиков по годам: модель (светло-серый) и МЗ РА (чёрный)."""
    x = np.arange(len(years))
    width = 0.38
    ax.bar(x - width / 2, model_vals, width, color=model_color, edgecolor=ps.INK, lw=0.6,
           label=model_label, zorder=3)
    if model_err is not None:
        ax.errorbar(x - width / 2, model_vals, yerr=model_err, fmt='none', ecolor=ps.INK,
                    elinewidth=0.8, capsize=2, zorder=4)
    ax.bar(x + width / 2, real_vals, width, color=ps.REAL_COLOR, label=real_label, zorder=3)
    ax.set_xticks(x, [str(int(y)) for y in years])
    ax.set_xlim(-0.6, len(years) - 0.4)
    ax.set_xlabel('Год')
    ax.set_ylabel('Доля от населения, %')
    ax.set_ylim(bottom=0)
    # легенда над областью графика: не закрывает столбики
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=1, borderaxespad=0)


def underdiagnosis_analysis(data, scenario_name, results_folder):
    print(f"\n{'=' * 60}\nНЕДОДИАГНОСТИКА: {scenario_name}\n{'=' * 60}")
    df = data.copy()
    df['undiagnosed_pct'] = df['model_affected_pct'] - df['real_registered_pct']

    years = df['year'].values
    affected = df['model_affected_pct'].values
    real = df['real_registered_pct'].values
    diagnosed = df['model_diagnosed_pct'].values

    fig, ax = ps.new_figure(figsize=(ps.TEXT_WIDTH, 4.5))
    ax.fill_between(years, real, affected, color=ps.BAND_COLOR, lw=0, zorder=2,
                    label='невыявленные больные')
    ax.plot(years, affected, color=ps.INK, lw=1.2, marker='o', ms=5, mfc=ps.SURFACE, zorder=3,
            label='модель: все больные с симптомами')
    ax.plot(years, diagnosed, color=ps.INK, lw=1, ls=(0, (6, 3)), zorder=3,
            label='модель: диагностированные')
    ax.plot(years, real, color=ps.REAL_COLOR, lw=1.2, marker='D', ms=4.5, zorder=4,
            label='МЗ РА: состоят на учёте')

    last = len(years) - 1
    # та же величина, что и серая полоса: больные по модели, не состоящие на учёте по данным МЗ РА
    share = (affected[last] - real[last]) / affected[last] * 100
    # подпись — посередине серой полосы, левее последнего года; высота берётся из данных,
    # поэтому после пересчёта подпись не наезжает на линии
    text_i = max(last - 3, 0)
    ax.annotate(f'≈{share:.0f}% больных\nне состоят на учёте\nв {int(years[last])} г.',
                xy=(years[last], (affected[last] + real[last]) / 2),
                xytext=(years[text_i], (affected[text_i] + max(real[text_i], diagnosed[text_i])) / 2),
                fontsize=ps.FONT_SIZE_SMALL, color=ps.INK, ha='center', va='center',
                arrowprops=dict(arrowstyle='-', color=ps.INK, lw=0.6, shrinkA=4))

    ax.set_xticks(years, [str(int(y)) for y in years])
    ax.set_xlim(years[0] - 0.5, years[last] + 0.5)
    ax.set_ylim(0, max(affected.max(), real.max()) * 1.12)
    ax.set_xlabel('Год')
    ax.set_ylabel('Доля от населения, %')
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=2, borderaxespad=0)

    figures_folder = os.path.join(results_folder, 'figures')
    ps.save(fig, os.path.join(figures_folder, f'underdiagnosis_{scenario_name}.png'))

    print(f"  Средняя доля невыявленных: {df['undiagnosed_pct'].mean():.3f}% от населения")
    return df


# ============================================================
# ВАЛИДАЦИЯ МОДЕЛИ
# ============================================================
def _fit_metrics(model_vals, real_vals):
    """Метрики согласия модели и реальных данных."""
    model_vals = np.asarray(model_vals, dtype=float)
    real_vals = np.asarray(real_vals, dtype=float)
    mape = np.mean(np.abs(model_vals - real_vals) / real_vals) * 100
    mean_ratio = np.mean(model_vals / real_vals)
    r, p = pearsonr(model_vals, real_vals) if len(real_vals) > 2 else (np.nan, np.nan)
    return {'MAPE_%': mape, 'mean_model_to_real': mean_ratio, 'pearson_r': r, 'pearson_p': p}


def _validation_bar_plot(df, model_col, ci_low_col, ci_high_col, real_col,
                         model_label, real_label, path):
    model = df[model_col].values
    yerr = np.vstack([model - df[ci_low_col].values, df[ci_high_col].values - model])
    fig, ax = ps.new_figure(figsize=(ps.TEXT_WIDTH, 4.5))
    _bar_pair(ax, df['year'], model, df[real_col], ps.PLAIN,
              model_label=model_label, real_label=real_label, model_err=yerr)
    ps.save(fig, path)


def model_validation(data, scenario_name, results_folder):
    """
    Две независимые валидации по данным МЗ РА (все возрасты, всё население):
    1) накопленная: все диагностированные в модели vs Registered_total (состоят на учёте);
    2) годовая: впервые диагностированные за год в модели vs Total first time.
    Усы на столбиках модели — размах между прогонами Монте-Карло.
    """
    print(f"\n{'=' * 60}\nВАЛИДАЦИЯ: {scenario_name}\n{'=' * 60}")
    df = data.copy()
    figures_folder = os.path.join(results_folder, 'figures')

    # 1. Накопленная: состоящие на учёте
    _validation_bar_plot(
        df, 'model_diagnosed_pct', 'model_diagnosed_ci_low', 'model_diagnosed_ci_high',
        'real_registered_pct',
        model_label='модель: диагностированные',
        real_label='МЗ РА: состоят на учёте',
        path=os.path.join(figures_folder, f'model_validation_{scenario_name}.png'),
    )

    # 2. Годовая: впервые выявленные
    _validation_bar_plot(
        df, 'model_new_pct', 'model_new_ci_low', 'model_new_ci_high',
        'real_first_time_pct',
        model_label='модель: впервые диагностированные',
        real_label='МЗ РА: впервые зарегистрированные',
        path=os.path.join(figures_folder, f'model_validation_new_cases_{scenario_name}.png'),
    )

    rows = []
    for name, model_col, real_col in [
        ('Накопленная: диагностированные vs Registered_total', 'model_diagnosed_pct', 'real_registered_pct'),
        ('Годовая: впервые диагностированные vs Total first time', 'model_new_pct', 'real_first_time_pct'),
    ]:
        m = _fit_metrics(df[model_col], df[real_col])
        rows.append({'scenario': scenario_name, 'validation': name, **m})
        print(f"  {name}:")
        print(f"    MAPE = {m['MAPE_%']:.1f}% | модель/реальность = {m['mean_model_to_real']:.2f} "
              f"| r = {m['pearson_r']:.2f} (p = {m['pearson_p']:.3g})")

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(os.path.join(results_folder, 'statistics', f'validation_metrics_{scenario_name}.csv'),
                      index=False, encoding='utf-8-sig')
    df.to_csv(os.path.join(results_folder, 'tables', f'validation_table_{scenario_name}.csv'),
              index=False, encoding='utf-8-sig')
    return df


# ============================================================
# ОБЩИЙ ГРАФИК ВСЕХ СЦЕНАРИЕВ
# ============================================================
def plot_underdiagnosis_panels(scenarios_data, base_output_folder='validation_all_scenarios'):
    """
    Три панели (по сценарию) одна под другой во всю ширину полосы, общая ось лет и
    легенда над панелями: все больные в модели и зарегистрированные в МЗ РА;
    заливка между линиями — невыявленные больные.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    os.makedirs(base_output_folder, exist_ok=True)
    ps.apply_style()

    first_sc = list(scenarios_data.keys())[0]
    years = scenarios_data[first_sc]['year'].values
    real_vals = scenarios_data[first_sc]['real_registered_pct'].values
    y_top = max(max(df['model_affected_pct'].max() for df in scenarios_data.values()), real_vals.max()) * 1.12

    fig, axes = plt.subplots(len(scenarios_data), 1, figsize=(ps.TEXT_WIDTH, 8.5), sharex=True, sharey=True)

    for ax, (sc, df) in zip(axes, scenarios_data.items()):
        key = ps.SCENARIO_KEYS[sc]
        model_vals = df['model_affected_pct'].values
        ax.fill_between(years, real_vals, model_vals, color=ps.BAND_COLOR, lw=0, zorder=2)
        ax.plot(years, model_vals, color=ps.INK, lw=1.2, marker='o', ms=5, mfc=ps.SURFACE, zorder=3)
        ax.plot(years, real_vals, color=ps.REAL_COLOR, lw=1.2, marker='D', ms=4.5, zorder=4)
        ax.set_title(ps.SCENARIOS[key]['label'], fontsize=ps.FONT_SIZE)
        ax.set_xticks(years, [str(int(y)) for y in years])
        ax.set_xlim(years[0] - 0.5, years[-1] + 0.5)
        ax.set_ylim(0, y_top)
    axes[-1].set_xlabel('Год')
    fig.supylabel('Доля от населения, %', fontsize=ps.FONT_SIZE)

    handles = [Line2D([0], [0], color=ps.REAL_COLOR, lw=1.2, marker='D', ms=4.5,
                      label='МЗ РА: зарегистрированные больные'),
               Line2D([0], [0], color=ps.INK, lw=1.2, marker='o', ms=5, mfc=ps.SURFACE,
                      label='модель: все больные с симптомами'),
               Patch(facecolor=ps.BAND_COLOR, lw=0, label='невыявленные больные')]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)

    path = os.path.join(base_output_folder, 'underdiagnosis_panels_2x2_final.png')
    ps.save(fig, path)

    print(f"\n[OK] Финальный график сохранен: {path}")

# ============================================================
# MAIN
# ============================================================
if __name__ == '__main__':
    scenarios = ['scenario_1', 'scenario_2', 'scenario_3']
    scenarios_data = {}

    for sc in scenarios:
        print(f"\n{'=' * 60}")
        print(f">>> ОБРАБОТКА: {sc} <<<")
        print(f"Время: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'=' * 60}")

        results_folder = results_of_scenarios(sc, force_recreate=True)
        data = load_data_from_files(sc)
        scenarios_data[sc] = data

        underdiagnosis_analysis(data, sc, results_folder)
        model_validation(data, sc, results_folder)

        print(f"\n  Результаты для {sc}: {results_folder}")

    print(f"\n{'=' * 60}")
    print("ОБЩИЕ ГРАФИКИ ВСЕХ СЦЕНАРИЕВ")
    print(f"{'=' * 60}")
    plot_underdiagnosis_panels(scenarios_data)
