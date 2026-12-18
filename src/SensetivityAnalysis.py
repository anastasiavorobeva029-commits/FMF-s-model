from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from typing import Dict, List, Optional, Tuple, cast
from matplotlib.axes import Axes
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from scipy import stats
from tqdm import tqdm
import os
import json
import shutil

from ModelParams import ModelParams
from run_optimized import run_single_simulation_optimized, choose_workers
import plot_style as ps
from hypothesis_statistics import holm


def _bin_values(values: pd.Series, n_bins: int = 5) -> pd.Series:
    """
    Делит значения на 5 групп по квантилям. Если различных значений слишком мало
    для квантилей (меньше 5), делит диапазон на 5 равных интервалов.
    """
    if values.nunique() >= n_bins:
        return pd.qcut(values, q=n_bins, duplicates='drop')
    return pd.cut(values, bins=n_bins)


def _sse(design: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, float]:
    """Коэффициенты и остаточная сумма квадратов МНК."""
    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    resid = y - design @ beta
    return beta, float(resid @ resid)


def block_regression(x: np.ndarray, y: np.ndarray, run: np.ndarray) -> Dict:
    """
    Регрессия  y = a_прогон + b·x + e  с блоками по прогонам (общие случайные числа:
    прогон k при всех значениях параметра имеет один сид, поэтому межпрогонный разброс
    уходит в a_прогон и не мешает оценке b).

    Возвращает наклон, его стандартную ошибку, двусторонний p, долю внутрипрогонной
    дисперсии, объяснённую параметром, и проверку линейности (lack-of-fit):
    сравнение прямой с моделью, где у каждого значения параметра своё среднее.
    """
    runs = np.unique(run)
    blocks = (run[:, None] == runs[None, :]).astype(float)
    levels = np.unique(x)
    n, r, k = len(y), len(runs), len(levels)

    _, sse_blocks = _sse(blocks, y)
    lin = np.column_stack([blocks, x])
    beta, sse_lin = _sse(lin, y)
    df_lin = n - r - 1
    cov = np.linalg.pinv(lin.T @ lin) * sse_lin / df_lin
    slope, se = beta[-1], float(np.sqrt(cov[-1, -1]))
    t = slope / se if se > 0 else np.inf * np.sign(slope)

    full = np.column_stack([blocks, (x[:, None] == levels[None, 1:]).astype(float)])
    _, sse_full = _sse(full, y)
    df_full = n - r - (k - 1)
    if k >= 3 and df_full > 0 and sse_full > 0:
        f_lof = ((sse_lin - sse_full) / (k - 2)) / (sse_full / df_full)
        p_lof = float(stats.f.sf(f_lof, k - 2, df_full))
    else:
        p_lof = np.nan

    level_means = pd.Series(y).groupby(x).mean()
    return {'slope': slope, 'se': se, 'df': df_lin,
            'p_value': float(2 * stats.t.sf(abs(t), df_lin)),
            'r_squared': 1 - sse_lin / sse_blocks if sse_blocks > 0 else np.nan,
            'p_linearity': p_lof,
            'range_of_means': float(level_means.max() - level_means.min())}


def lambda_free_call(func, run_id):
    """Вызов func(run_id=...) — функция уровня модуля, чтобы её можно было передать в процесс."""
    return func(run_id=run_id)


class SensitivityAnalysis:
    """
    Класс для проведения анализа чувствительности агент-ориентированной модели FMF
    Оптимизированная версия

    Parameters
    ----------
    base_params : Dict
        Базовые параметры модели
    birth_rate_df : pd.DataFrame
        Данные по рождаемости
    death_rate_df : pd.DataFrame
        Данные по смертности
    tfr_df : pd.DataFrame
        Данные по коэффициенту рождаемости
    age_structure_df : pd.DataFrame
        Структура населения по возрастам
    fertility_factors_df : pd.DataFrame
        Факторы фертильности
    target_year : int
        Год, на который сравниваются результаты (и базового варианта, и вариантов
        с изменённым параметром). По умолчанию 2124 — конец горизонта: эффект
        скрининга (с 2010) и PGT (с 2018) накапливается через поколения.
    """

    def __init__(self, base_params: Dict, birth_rate_df, death_rate_df, tfr_df,
                 age_structure_df, fertility_factors_df, target_year: int = 2124):
        self.target_year = target_year
        self.base_params = base_params
        self.birth_rate = birth_rate_df
        self.death_rate = death_rate_df
        self.tfr_data = tfr_df
        self.age_structure = age_structure_df
        self.fert_factors = fertility_factors_df

        # Ключевые метрики (унифицированные названия)
        self.key_metrics = [
            'prevalence_total_pct',
            'm694v_homo_in_affected_pct',
            'compound_in_affected_pct',
            'hetero_in_affected_pct',
            'total_population',
            'avg_model_birth_rate',
            'avg_model_death_rate',
        ]

    def run_one_factor_at_a_time(self, param_ranges: Dict[str, List[float]],
                                 num_runs_per_scenario: int = 3,
                                 max_workers: Optional[int] = None) -> List[Dict]:
        """
        Одномерный анализ чувствительности (OFAT)

        Parameters
        ----------
        param_ranges : Dict[str, List[float]]
            Словарь с диапазонами значений для каждого параметра
        num_runs_per_scenario : int
            Количество прогонов для каждого сценария
        max_workers : Optional[int]
            Максимальное количество параллельных процессов

        Returns
        -------
        List[Dict]
            Список результатов симуляций
        """
        # Базовый сценарий
        base_result = self._run_multiple_scenarios({}, num_runs_per_scenario,
                                                   scenario_name='baseline')

        # Собираем все сценарии
        all_scenario_params = []

        for param_name, values in param_ranges.items():
            base_value = self.base_params.get(param_name, 1.0)
            for value in values:
                if value == base_value:
                    continue
                params = {param_name: value}
                scenario_name = f"{param_name}={value}"

                for run in range(num_runs_per_scenario):
                    all_scenario_params.append({
                        'params': params,
                        'run': run,
                        'scenario_name': scenario_name,
                        'param_name': param_name,
                        'param_value': value
                    })

        # Параллельный запуск
        results = base_result.copy() if base_result else []

        if not all_scenario_params:
            return results

        max_workers = min(max_workers or len(all_scenario_params),
                          choose_workers(len(all_scenario_params), self._population_size()))
        print(f" OFAT: {len(all_scenario_params)} прогонов, параллельных процессов: {max_workers}")

        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_to_params = {
                executor.submit(
                    self._run_single_simulation_wrapper,
                    params_data['params'],
                    # общие случайные числа: прогон k при любом значении параметра
                    # (и в базовом варианте) получает один и тот же сид k
                    params_data['run']
                ): params_data
                for params_data in all_scenario_params
            }

            for future in tqdm(as_completed(future_to_params),
                               total=len(all_scenario_params),
                               desc="OFAT прогоны"):
                params_data = future_to_params[future]
                yearly_results = future.result()

                if yearly_results is None:
                    continue

                # Обработка списка результатов
                if isinstance(yearly_results, list):
                    for year_result in yearly_results:
                        if year_result and year_result.get('status') == 'success':
                            result_copy = year_result.copy()
                            result_copy['scenario'] = params_data['scenario_name']
                            result_copy['run'] = params_data['run']
                            result_copy[f'param_{params_data["param_name"]}'] = params_data['param_value']
                            results.append(result_copy)

                # Обработка словаря
                elif isinstance(yearly_results, dict) and yearly_results.get('status') == 'success':
                    result_copy = yearly_results.copy()
                    result_copy['scenario'] = params_data['scenario_name']
                    result_copy['run'] = params_data['run']
                    result_copy[f'param_{params_data["param_name"]}'] = params_data['param_value']
                    results.append(result_copy)

        return results

    def _population_size(self) -> int:
        return int(self.base_params.get('initial_population_size', 100_000))

    def _run_single_simulation_wrapper(self, params: Dict, run_id: int) -> Optional[Dict]:
        """Обертка для запуска симуляции с кэшированием"""
        sim_params = self.base_params.copy()
        sim_params.update(params)

        yearly_results = run_single_simulation_optimized(
            run_id=run_id,
            params=ModelParams.from_dictionary(sim_params),
            birth_rate_df=self.birth_rate,
            death_rate_df=self.death_rate,
            tfr_df=self.tfr_data,
            age_structure_df=self.age_structure,
            fertility_factors_df=self.fert_factors,
            verbose=False,
        )

        if yearly_results is None:
            return None

        if isinstance(yearly_results, list):
            by_year = {result['year']: result for result in yearly_results}
            return by_year[self.target_year]

        elif isinstance(yearly_results, dict):
            return yearly_results

        return None

    def _run_multiple_scenarios(self, params: Dict, num_runs: int, scenario_name: str) -> List[Dict]:
        """Запускает несколько прогонов для одного сценария"""
        results = []
        sim_params = self.base_params.copy()
        sim_params.update(params)

        run_func = partial(
            run_single_simulation_optimized,
            params=ModelParams.from_dictionary(sim_params),
            birth_rate_df=self.birth_rate,
            death_rate_df=self.death_rate,
            tfr_df=self.tfr_data,
            age_structure_df=self.age_structure,
            fertility_factors_df=self.fert_factors,
            verbose=False,
        )

        workers = choose_workers(num_runs, self._population_size())
        with ProcessPoolExecutor(max_workers=workers) as executor:
            all_runs = list(executor.map(
                lambda_free_call, [run_func] * num_runs,
                list(range(num_runs))   # сид k, как у прогона k вариантов OFAT
            ))

        for run, yearly_results in enumerate(all_runs):

            # Пропускаем None результаты
            if yearly_results is None:
                continue

            # Обработка списка результатов (по годам)
            if isinstance(yearly_results, list):
                for year_result in yearly_results:
                    # сравниваем с вариантами OFAT на том же году
                    if year_result.get('year') != self.target_year:
                        continue
                    if year_result and year_result.get('status') == 'success':
                        # Создаем КОПИЮ словаря, чтобы не изменять оригинал
                        result_copy = year_result.copy()
                        result_copy['scenario'] = scenario_name
                        result_copy['run'] = run

                        for param_name, param_value in params.items():
                            result_copy[f'param_{param_name}'] = param_value

                        results.append(result_copy)

            # Обработка словаря (один результат) - для обратной совместимости
            elif isinstance(yearly_results, dict) and yearly_results.get('status') == 'success':
                # Создаем КОПИЮ словаря
                result_copy = yearly_results.copy()
                result_copy['scenario'] = scenario_name
                result_copy['run'] = run

                for param_name, param_value in params.items():
                    result_copy[f'param_{param_name}'] = param_value

                results.append(result_copy)

            # Логирование неожиданного формата
            else:
                print(
                    f"Предупреждение: Неожиданный формат результата для {scenario_name}_{run}: {type(yearly_results)}")

        return results

    def calculate_sensitivity_indices(self, results_df: pd.DataFrame,
                                      metrics: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Индексы чувствительности по линейной регрессии (одна строка на пару метрика × параметр).

        Для каждого параметра берутся ВСЕ прогоны, где менялся этот параметр, плюс
        базовые прогоны (как точки при базовом значении параметра), и строится
        линейная регрессия  метрика = a + b · параметр.

        Индексы:
        - sensitivity_index — на сколько (в долях от базового значения метрики)
          меняется метрика, когда параметр проходит весь тестируемый диапазон:
              S = b · (x_max − x_min) / y_base
          Считается для любого параметра, в том числе с нулевым базовым значением,
          поэтому сопоставим между параметрами и сценариями. Используется в торнадо.
        - elasticity — классическая эластичность в базовой точке:
              E = b · x_base / y_base
          Не определена (NaN), если базовое значение параметра равно 0.

        Наклон b оценивается регрессией с блоками по прогонам (block_regression):
        прогон k во всех вариантах имеет один сид (общие случайные числа).
        - p_value — двусторонний t-тест наклона; p_holm — с поправкой Холма по всем
          параметрам этой метрики (звёздочки на торнадо ставятся по p_holm).
        - p_linearity — проверка линейности отклика (lack-of-fit F-тест); при
          p_linearity < 0,05 прямая плохо описывает отклик, и мерой влияния лучше
          служит range_index — размах средних по значениям параметра в долях от базы.
        """
        if results_df.empty:
            print("DataFrame результатов пуст")
            return pd.DataFrame()

        if metrics is None:
            metrics = self.key_metrics

        param_cols = [col for col in results_df.columns if col.startswith('param_')]
        if not param_cols:
            return pd.DataFrame()

        baseline_data = results_df[results_df['scenario'] == 'baseline']
        if baseline_data.empty:
            print("Нет базовых прогонов — индексы не рассчитать")
            return pd.DataFrame()

        rows = []
        for metric in metrics:
            if metric not in results_df.columns:
                continue

            y_base = baseline_data[metric].mean()
            if y_base == 0 or pd.isna(y_base):
                print(f"  {metric}: базовое значение = 0, относительные индексы не определены — пропуск")
                continue

            for param_col in param_cols:
                param = param_col.replace('param_', '')
                x_base = float(self.base_params[param])

                varied = results_df[results_df[param_col].notna()]
                if varied.empty:
                    continue

                x = np.concatenate([varied[param_col].to_numpy(dtype=float),
                                    np.full(len(baseline_data), x_base)])
                y = np.concatenate([varied[metric].to_numpy(dtype=float),
                                    baseline_data[metric].to_numpy(dtype=float)])
                run = np.concatenate([varied['run'].to_numpy(), baseline_data['run'].to_numpy()])
                ok = ~np.isnan(y)
                x, y, run = x[ok], y[ok], run[ok]
                if np.unique(x).size < 2:
                    continue

                fit = block_regression(x, y, run)
                x_range = x.max() - x.min()
                t_crit = stats.t.ppf(0.975, fit['df'])

                rows.append({
                    'metric': metric,
                    'parameter': param,
                    'base_value': x_base,
                    'tested_min': x.min(),
                    'tested_max': x.max(),
                    'baseline': y_base,
                    'slope': fit['slope'],
                    'slope_ci95': t_crit * fit['se'],
                    'p_value': fit['p_value'],
                    'r_squared': fit['r_squared'],
                    'sensitivity_index': fit['slope'] * x_range / y_base,
                    'sensitivity_index_ci95': t_crit * fit['se'] * x_range / abs(y_base),
                    'p_linearity': fit['p_linearity'],
                    'range_index': fit['range_of_means'] / abs(y_base),
                    'elasticity': fit['slope'] * x_base / y_base if x_base != 0 else np.nan,
                    'n_points': len(x),
                })

        out = pd.DataFrame(rows)
        if not out.empty:
            out['p_holm'] = out.groupby('metric')['p_value'].transform(holm)
        return out

    def plot_tornado_diagram(self, sensitivity_df: pd.DataFrame, metric: str,
                             top_n: int = 10, figsize: Optional[Tuple[float, float]] = None) -> Optional[plt.Figure]:
        """
        Строит торнадо-диаграмму

        Parameters
        ----------
        sensitivity_df : pd.DataFrame
            DataFrame с индексами чувствительности
        metric : str
            Метрика для построения диаграммы
        top_n : int
            Количество отображаемых параметров
        figsize : Tuple[int, int]
            Размер фигуры

        Returns
        -------
        Optional[plt.Figure]
            Объект фигуры или None при ошибке
        """
        metric_df = sensitivity_df[sensitivity_df['metric'] == metric]

        if metric_df.empty:
            print(f"Нет данных для метрики {metric}")
            return None

        effects_df = (metric_df.assign(abs_index=metric_df['sensitivity_index'].abs())
                      .nlargest(top_n, 'abs_index')
                      .sort_values('abs_index'))

        # высота — по числу параметров (в сценарии 1 их всего два)
        fig, ax = ps.new_figure(figsize=figsize or (ps.TEXT_WIDTH, max(2.6, 1.4 + 0.45 * len(effects_df))))

        values = effects_df['sensitivity_index'] * 100
        errors = effects_df['sensitivity_index_ci95'] * 100
        labels = [ps.param_label(p) for p in effects_df['parameter']]
        colors = [ps.POSITIVE if v >= 0 else ps.NEGATIVE for v in values]
        y = np.arange(len(effects_df))

        ax.barh(y, values, height=0.5, color=colors, edgecolor=ps.INK, lw=0.6, zorder=3)
        ax.errorbar(values, y, xerr=errors, fmt='none', ecolor=ps.INK, elinewidth=0.8,
                    capsize=3, zorder=4)
        ax.axvline(0, color=ps.INK, lw=0.8, zorder=2)
        ax.set_yticks(y, labels)
        ax.margins(x=0.08)   # место для звёздочек значимости

        # * — эффект значим после поправки Холма (p < 0.05); ставится за концом уса
        for yi, v, e, p_val in zip(y, values, errors, effects_df['p_holm']):
            if p_val < 0.05:
                end_x = v + e if v >= 0 else v - e
                ax.text(end_x, yi, '   *' if v >= 0 else '*   ', va='center',
                        ha='left' if v >= 0 else 'right', fontsize=12, color=ps.INK)

        ax.set_xlabel('Изменение показателя, % от базового значения')
        from matplotlib.patches import Patch
        ps.legend_below(ax, [Patch(facecolor=ps.NEGATIVE, edgecolor=ps.INK, lw=0.6, label='уменьшает показатель'),
                             Patch(facecolor=ps.POSITIVE, edgecolor=ps.INK, lw=0.6, label='увеличивает показатель')],
                        ncol=2)
        return fig

    def plot_parameter_response(self, results_df: pd.DataFrame, parameter: str,
                                metrics: Optional[List[str]] = None,
                                figsize: Tuple[int, int] = (12, 8)) -> Optional[plt.Figure]:
        """
        Строит графики зависимости метрик от параметра

        Parameters
        ----------
        results_df : pd.DataFrame
            DataFrame с результатами симуляций
        parameter : str
            Имя параметра для анализа
        metrics : Optional[List[str]]
            Список метрик для построения
        figsize : Tuple[int, int]
            Размер фигуры

        Returns
        -------
        Optional[plt.Figure]
            Объект фигуры или None при ошибке
        """
        if metrics is None:
            metrics = self.key_metrics[:4]

        param_col = f'param_{parameter}'
        if param_col not in results_df.columns:
            print(f"Параметр {parameter} не найден в колонках: {results_df.columns.tolist()}")
            return None

        param_data = results_df[results_df[param_col].notna()].copy()

        # Конвертация в числовой тип (все параметры OFAT — числа)
        param_data[param_col] = pd.to_numeric(param_data[param_col])

        if param_data.empty:
            print(f"Нет данных для параметра {parameter}")
            return None

        metrics_found = [m for m in metrics if m in param_data.columns]
        if not metrics_found:
            print(f"Ни одна из метрик {metrics} не найдена в данных")
            return None

        n_metrics = len(metrics_found)
        n_cols = min(2, n_metrics)
        n_rows = (n_metrics + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)

        # Обработка случая с одним графиком
        if n_metrics == 1:
            axes = np.array([axes])
        axes_flat = axes.flatten()

        for i, metric in enumerate(metrics_found):
            ax = cast(Axes, axes_flat[i])

            grouped = (param_data.groupby(param_col, sort=True)[metric]
                       .agg(['mean', 'std', 'count'])
                       .reset_index())

            # Сортировка по значению параметра
            grouped = grouped.sort_values(by=param_col)

            # Расчет доверительных интервалов
            ci = np.zeros(len(grouped))
            mask = grouped['count'] > 1
            # 95% ДИ по прогонам: квантиль t с n − 1 степенями свободы (при 5 прогонах 2,78, а не 1,96)
            n_runs = grouped.loc[mask, 'count']
            ci[mask] = (stats.t.ppf(0.975, n_runs - 1) * grouped.loc[mask, 'std'] / np.sqrt(n_runs))

            x_values = grouped[param_col].to_numpy()
            y_values = grouped['mean'].to_numpy()

            # Проверка на числовой тип
            is_numeric = pd.api.types.is_numeric_dtype(grouped[param_col])

            if is_numeric:
                ax.errorbar(x_values, y_values, yerr=ci,
                            marker='o', capsize=5, capthick=1, elinewidth=1,
                            linestyle='-', linewidth=1.5)
            else:
                x_indices = list(range(len(x_values)))
                ax.errorbar(x_indices, y_values, yerr=ci,
                            marker='o', capsize=5, capthick=1, elinewidth=1,
                            linestyle='-', linewidth=1.5)
                ax.set_xticks(x_indices)
                ax.set_xticklabels(x_values, rotation=45, ha='right')

            ax.set_xlabel(parameter, fontsize=11)
            y_label = metric.replace('_pct', ' (%)').replace('_', ' ').title()
            ax.set_ylabel(y_label, fontsize=11)
            ax.set_title(f'Зависимость {y_label} от {parameter}', fontsize=12)
            ax.grid(True, alpha=0.3)

            # Добавление baseline
            if 'scenario' in results_df.columns:
                baseline_mask = results_df['scenario'] == 'baseline'
                if baseline_mask.any() and metric in results_df.columns:
                    baseline_value = results_df.loc[baseline_mask, metric].mean()
                    if pd.notna(baseline_value):
                        ax.axhline(y=baseline_value, color='red', linestyle='--',
                                   alpha=0.5, label=f'Baseline: {baseline_value:.2f}')
                        ax.legend(fontsize=9)

        # Скрытие неиспользуемых подграфиков
        for j in range(len(metrics_found), len(axes_flat)):
            cast(Axes, axes_flat[j]).set_visible(False)

        plt.tight_layout()
        return fig

    def calculate_global_sensitivity(self, param_distributions: Dict,
                                     num_samples: int = 100,
                                     num_runs_per_sample: int = 2,
                                     max_workers: Optional[int] = None,
                                     random_seed: int = 42) -> pd.DataFrame:
        """
        Глобальный анализ чувствительности методом Монте-Карло

        Parameters
        ----------
        param_distributions : Dict
            Словарь с распределениями параметров
        num_samples : int
            Количество семплов
        num_runs_per_sample : int
            Количество прогонов на семпл
        max_workers : Optional[int]
            Максимальное количество параллельных потоков
        random_seed : int
            Seed для генератора случайных чисел

        Returns
        -------
        pd.DataFrame
            DataFrame с результатами глобального анализа
        """
        results = []

        # Генерация выборок
        samples = {}
        rng = np.random.RandomState(random_seed)

        for param, dist_info in param_distributions.items():
            if dist_info['dist'] == 'uniform':
                samples[param] = rng.uniform(
                    dist_info['low'], dist_info['high'], num_samples
                )
            elif dist_info['dist'] == 'normal':
                samples[param] = rng.normal(
                    dist_info['mean'], dist_info['std'], num_samples
                )

        # Подготовка задач
        all_tasks = []
        for i in range(num_samples):
            params = {param: samples[param][i] for param in param_distributions.keys()}
            for run in range(num_runs_per_sample):
                all_tasks.append({
                    'params': params,
                    'sample_id': i,
                    'run': run,
                    'run_id': f"global_{i}_{run}"
                })

        # Параллельный запуск
        max_workers = min(max_workers or len(all_tasks),
                          choose_workers(len(all_tasks), self._population_size()))

        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_to_task = {
                executor.submit(
                    self._run_single_simulation_wrapper,
                    task['params'],
                    task['run_id']
                ): task
                for task in all_tasks
            }

            for future in tqdm(as_completed(future_to_task),
                               total=len(all_tasks),
                               desc="Глобальный анализ"):
                task = future_to_task[future]
                result = future.result()
                if result and result.get('status') == 'success':
                    for param, value in task['params'].items():
                        result[f'param_{param}'] = value

                    result['sample_id'] = task['sample_id']
                    result['run'] = task['run']
                    results.append(result)

        return pd.DataFrame(results)

    def analyze_parameter_interactions(self, global_results: pd.DataFrame,
                                       param_pairs: List[Tuple[str, str]],
                                       metric: str) -> Optional[plt.Figure]:
        """
        Анализирует взаимодействия между парами параметров

        Parameters
        ----------
        global_results : pd.DataFrame
            DataFrame с результатами глобального анализа
        param_pairs : List[Tuple[str, str]]
            Список пар параметров для анализа
        metric : str
            Метрика для анализа

        Returns
        -------
        Optional[plt.Figure]
            Объект фигуры или None при ошибке
        """
        if global_results.empty or metric not in global_results.columns:
            print(f"Нет данных для метрики {metric}")
            return None

        n_pairs = len(param_pairs)
        if n_pairs == 0:
            print("Нет пар параметров для анализа")
            return None

        fig, axes = plt.subplots(1, n_pairs, figsize=(6 * n_pairs, 5))
        if n_pairs == 1:
            axes = [axes]

        for idx, (param1, param2) in enumerate(param_pairs):
            ax = axes[idx]

            param1_col = f'param_{param1}'
            param2_col = f'param_{param2}'

            if param1_col not in global_results.columns or param2_col not in global_results.columns:
                ax.text(0.5, 0.5, f"Параметры не найдены", ha='center', va='center')
                continue

            data_subset = global_results[[param1_col, param2_col, metric]].dropna()

            if len(data_subset) < 10:
                ax.text(0.5, 0.5, "Недостаточно данных", ha='center', va='center')
                continue

            data_subset['param1_bin'] = _bin_values(data_subset[param1_col])
            data_subset['param2_bin'] = _bin_values(data_subset[param2_col])

            pivot = data_subset.pivot_table(
                values=metric,
                index='param1_bin',
                columns='param2_bin',
                aggfunc='mean'
            )

            sns.heatmap(pivot, annot=True, fmt='.2f', cmap='coolwarm',
                        center=pivot.values.mean() if not pivot.empty else 0,
                        ax=ax)

            ax.set_title(f'Взаимодействие {param1} и {param2}\n({metric})')
            ax.set_xlabel(param2)
            ax.set_ylabel(param1)

        plt.tight_layout()
        return fig

    def save_results(self, results_df: pd.DataFrame, output_dir: str = "sensitivity_results",
                     overwrite: bool = True) -> None:
        """
        Сохраняет результаты анализа чувствительности

        Parameters
        ----------
        results_df : pd.DataFrame
            DataFrame с результатами для сохранения
        output_dir : str
            Директория для сохранения результатов
        overwrite : bool
            Перезаписывать ли существующую директорию
        """
        if results_df.empty:
            print("Нет результатов для сохранения")
            return


        # Если нужно перезаписать и директория существует - удаляем её
        if overwrite and os.path.exists(output_dir):
            shutil.rmtree(output_dir)
            print(f"Старая директория {output_dir} удалена")

        os.makedirs(output_dir, exist_ok=True)

        # Сохраняем DataFrame
        results_df.to_csv(f"{output_dir}/sensitivity_results.csv", index=False)

        # Сохраняем метаданные
        metadata = {
            'base_params': self.base_params,
            'key_metrics': self.key_metrics,
            'num_results': len(results_df),
            'columns': list(results_df.columns)
        }

        with open(f"{output_dir}/sensitivity_metadata.json", 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, default=str)

        print(f"Результаты сохранены в {output_dir}/")

    @classmethod
    def load_results(cls, results_dir: str = "sensitivity_results") -> Tuple[pd.DataFrame, Dict]:
        """
        Загружает ранее сохраненные результаты

        Parameters
        ----------
        results_dir : str
            Директория с сохраненными результатами

        Returns
        -------
        Tuple[pd.DataFrame, Dict]
            DataFrame с результатами и словарь с метаданными
        """
        import json
        import os

        results_df = pd.read_csv(f"{results_dir}/sensitivity_results.csv")

        with open(f"{results_dir}/sensitivity_metadata.json", 'r', encoding='utf-8') as f:
            metadata = json.load(f)

        print(f"Загружено {len(results_df)} результатов")
        print(f"Базовые параметры: {metadata['base_params']}")

        return results_df, metadata

    def generate_summary_report(self, sensitivity_df: pd.DataFrame,
                                results_df: pd.DataFrame,
                                output_dir: str = "sensitivity_results") -> None:
        """
        Генерирует сводный отчет по анализу чувствительности

        Parameters
        ----------
        sensitivity_df : pd.DataFrame
            DataFrame с индексами чувствительности
        results_df : pd.DataFrame
            DataFrame с результатами симуляций
        output_dir : str
            Директория для сохранения отчета
        """
        import os

        os.makedirs(output_dir, exist_ok=True)

        with open(f"{output_dir}/sensitivity_report.txt", 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("ОТЧЕТ ПО АНАЛИЗУ ЧУВСТВИТЕЛЬНОСТИ\n")
            f.write("=" * 80 + "\n\n")

            # Основная статистика
            f.write(f"Базовых параметров: {len(self.base_params)}\n")
            f.write(f"Всего результатов: {len(results_df)}\n")
            if 'scenario' in results_df.columns:
                f.write(f"Уникальных сценариев: {results_df['scenario'].nunique()}\n")
            f.write("\n")

            # Самые чувствительные параметры для каждой метрики
            f.write("НАИБОЛЕЕ ЧУВСТВИТЕЛЬНЫЕ ПАРАМЕТРЫ\n")
            f.write("-" * 80 + "\n")

            f.write(f"Год сравнения: {self.target_year}\n")
            f.write("Индекс S = изменение метрики (доля от базы) при проходе параметра по всему\n"
                    "тестируемому диапазону; оценка — регрессия с блоками по прогонам\n"
                    "(общие случайные числа). p — с поправкой Холма по параметрам метрики;\n"
                    "линейность — lack-of-fit F-тест (p < 0,05: отклик нелинейный, см. размах средних).\n")

            for metric in self.key_metrics:
                metric_df = sensitivity_df[sensitivity_df['metric'] == metric]
                if not metric_df.empty:
                    top_params = (metric_df.assign(abs_index=metric_df['sensitivity_index'].abs())
                                  .nlargest(3, 'abs_index'))
                    f.write(f"\n{metric}:\n")
                    for _, row in top_params.iterrows():
                        sig = "значим" if row['p_holm'] < 0.05 else "не значим"
                        lin = ("нелинейный, размах средних "
                               f"{row['range_index']:.3f}" if row['p_linearity'] < 0.05 else "линейный")
                        f.write(f"  - {row['parameter']}: S = {row['sensitivity_index']:+.3f} "
                                f"± {row['sensitivity_index_ci95']:.3f} (p Холма = {row['p_holm']:.3g}, "
                                f"{sig}; отклик {lin}, p = {row['p_linearity']:.3g})\n")

            f.write("\n" + "=" * 80 + "\n")
            f.write(f"Отчет сгенерирован автоматически\n")

        print(f"Отчет сохранен в {output_dir}/sensitivity_report.txt")

