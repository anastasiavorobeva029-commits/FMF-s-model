from contextlib import redirect_stdout
import pandas as pd
import random
import numpy as np
from scipy.stats import t as t_dist
from typing import Any, Union, Dict, List, Tuple, Optional
from rich.panel import Panel
from tqdm import tqdm
import warnings
from GenerationSimulation import GenerationSimulation
from ModelParams import ModelParams
from calibration_params import KRIEGSHAUSER_SHARES, CalibrationParams

# Распространённость FMF среди всего населения, % (Amaryan et al., 2024) — цель калибровки
TARGET_PREVALENCE_ALL_AGES = CalibrationParams().target_prevalence
from run_optimized import (DETAILED_RUN_PROCESSES, choose_workers, run_memory_bytes,
                           run_single_simulation_optimized, seed_for_run)
from SensetivityAnalysis import SensitivityAnalysis
import plot_style as ps
import glob
import shutil

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", message="main thread is not in main loop")
import matplotlib.pyplot as plt
import time
import psutil
from rich.console import Console
import matplotlib
from functools import partial
from concurrent.futures import ProcessPoolExecutor, as_completed
import os


def load_demographic_data(project_root=None):
    """
    Загружает демографические данные из корневой директории проекта
    """
    if project_root is None:
        current_file_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(current_file_dir)

    files = {
        'birth_rate': os.path.join(project_root, 'birth_rate_full_1950_2125.csv'),
        'death_rate': os.path.join(project_root, 'death_rate_full_1950_2125.csv'),
        'fertility_rate': os.path.join(project_root, 'fertility_rate_full_1950_2125.csv'),
        'age_structure_1950': os.path.join(project_root, 'age_structure_1950.csv'),
        'age_fertility_dist': os.path.join(project_root, 'age_fertility_dist.csv')
    }

    data = {}
    for name, filename in files.items():
        df = pd.read_csv(filename, sep=';', skipinitialspace=True, decimal='.')

        for col in df.columns:
            if df[col].dtype == 'object':
                df[col] = pd.to_numeric(df[col].astype(str).str.replace(',', '.'), errors='coerce')

        if name in ['age_structure_1950', 'age_fertility_dist']:
            df.set_index(df.columns[0], inplace=True)
            df.index.name = 'Age_Group'
        else:
            df.set_index(df.columns[0], inplace=True)
            df.index.name = 'Year'
            df.columns = [name]

        data[name] = df
        print(f"  ✓ Загружен {os.path.basename(filename)}: {df.shape}")

    return (
        data['birth_rate'],
        data['death_rate'],
        data['fertility_rate'],
        data['age_structure_1950'],
        data['age_fertility_dist']
    )

def print_final_validation_average(all_startup_stats, target_metrics):
    """Валидирует стартовые параметры популяции (1950 г.) по нескольким итерациям."""

    labels = {
        'arm_count': 'Армяне (N)',
        'oth_count': 'Другие (N)',
        'carrier_count': 'Носители FMF',
        'm694v_freq': 'Частота M694V'
    }

    df_startup = pd.DataFrame(all_startup_stats)
    df_startup['total_pop'] = df_startup['arm_count'] + df_startup['oth_count']

    avg_total = df_startup['total_pop'].mean()

    print("\n" + "═" * 85)
    print(f" Валидация стартовой популяции (1950 г.) | N = {len(df_startup)} итераций")
    print(f"    Средний размер выборки: {avg_total:.1f} чел.")
    print("═" * 85)
    print(f"{'Параметр':<18} | {'Среднее % (±std)':<18} | {'Цель %':>8} | {'Ошибка':>10} | {'Статус'}")
    print("-" * 85)

    for key, target_pct in target_metrics.items():
        if key not in df_startup.columns:
            continue

        per_run_pct = (df_startup[key] / df_startup['total_pop']) * 100

        avg_pct = per_run_pct.mean()
        std_pct = per_run_pct.std()
        diff = avg_pct - target_pct

        abs_diff = abs(diff)
        if abs_diff < 1.5:
            status = "✅ MATCH"
        elif abs_diff < 4.0:
            status = "TOLERANT"
        else:
            status = "RE-CALIBRATE"

        label = labels.get(key, key)
        print(f"{label:<18} | {avg_pct:>7.2f}% (±{std_pct:>4.2f}) | {target_pct:>7.2f}% | {diff:>+7.2f}% | {status}")


def aggregate_multiple_runs(results_list: List[Dict], target_values: Dict = None,
                            summary_year: int = 2024) -> pd.DataFrame:
    """
    Сводка ансамбля на один год (summary_year): среднее и 95% ДИ по прогонам.
    Цели калибровки заданы для современности, поэтому сравнение идёт на 2024 г.
    """

    df = pd.DataFrame(results_list)
    df = df[df['year'] == summary_year]

    metrics = [
        'prevalence_total_pct',
        'm694v_homo_in_affected_pct', 'compound_in_affected_pct',
        'hetero_in_affected_pct', 'other_homo_in_affected_pct',
        'prevented_births_total',
        'diagnosed_pct',
        'avg_model_birth_rate', 'avg_model_death_rate'
    ]

    available_metrics = [m for m in metrics if m in df.columns]

    n_runs = len(df['run_id'].unique()) if 'run_id' in df.columns else len(results_list)
    print(f" Итоговая агрегация {n_runs} прогонов Монте-Карло...")

    summary = []
    for metric in available_metrics:
        values = df[metric].dropna()
        n = len(values)
        if n == 0:
            continue

        mean_val = values.mean()
        std_val = values.std()
        sem = std_val / np.sqrt(n) if n > 1 else 0
        # единица наблюдения — прогон, их мало (3–20), поэтому квантиль t, а не z = 1,96
        ci_95 = t_dist.ppf(0.975, n - 1) * sem if n > 1 else np.nan

        p025 = values.quantile(0.025)
        p975 = values.quantile(0.975)

        result = {
            'Метрика': metric,
            'Среднее': round(mean_val, 3),
            '95% ДИ (±)': round(ci_95, 3),
            'Диапазон (2.5-97.5%)': f"[{p025:.2f} - {p975:.2f}]",
            'Std_Dev': round(std_val, 3),
            'N_прогонов': n
        }

        if target_values and metric in target_values:
            target = target_values[metric]
            diff = mean_val - target
            result['Эталон'] = target
            result['Отклонение'] = round(diff, 3)
            result['Валидность'] = " OK" if abs(diff) <= ci_95 else " Bias"

        summary.append(result)

    summary_df = pd.DataFrame(summary)

    print("\n" + "─" * 95)
    print(f"{f'Валидация модели на {summary_year} г. (среднее по прогонам)':^95}")
    print("─" * 95)
    print(summary_df.to_string(index=False))
    print("─" * 95 + "\n")

    return summary_df


def prepare_results_for_analysis(results_list):
    flattened_data = []

    for run_data in results_list:
        current_run = run_data if isinstance(run_data, list) else [run_data]

        for entry in current_run:
            if not isinstance(entry, dict):
                continue

            row = {}

            year_val = entry.get('year')
            if year_val is None:
                continue

            row['year'] = int(year_val)
            for key, value in entry.items():
                if key != 'year':
                    row[key] = value

            flattened_data.append(row)

    df = pd.DataFrame(flattened_data)
    return df


def analyze_yearly_median_across_runs(results_list: List[Dict],
                                      years_range: range = range(1950, 2126),
                                      output_file: str = 'yearly_median_analysis.csv'):
    df_all = prepare_results_for_analysis(results_list)

    key_metrics = [
        'total_population', 'total_affected', 'prevalence_total_pct',
        'on_colchicine', 'diagnosed', 'undiagnosed_symptomatic',
        'prevented_births_total',
        'total_screened',
        'm694v_homo_in_affected_pct',
        'compound_in_affected_pct',
        'hetero_in_affected_pct',
        'other_homo_in_affected_pct', 'm694v_homo_absolute',
        'm694v_homo_prevalence_pct',
        'carriers_all_ages', 'hetero_affected_absolute', 'diagnostic_coverage',
        'population_0_49',
        'allele_freq_M694V', 'allele_freq_N', 'total_births', 'total_deaths',
        # показатели по всем возрастам — для валидации по данным МЗ РА
        'affected_all_ages', 'diagnosed_all_ages',
        'prevalence_all_ages_pct', 'diagnosed_all_ages_pct',
        'new_diagnoses', 'new_diagnoses_50plus', 'new_diagnoses_pct',
        'age_50_plus_pct',
    ]

    df_filtered = df_all[df_all['year'].isin(years_range)].copy()

    if df_filtered.empty:
        print(f" Нет данных за годы {min(years_range)}-{max(years_range)}")
        return pd.DataFrame()

    yearly_stats = []

    for year in sorted(df_filtered['year'].unique()):
        year_data = df_filtered[df_filtered['year'] == year]
        stats = {'year': year, 'n_runs': len(year_data)}

        for metric in key_metrics:
            if metric in year_data.columns:
                values = year_data[metric].dropna()
                if len(values) > 0:
                    stats[f'{metric}_median'] = values.median()
                    stats[f'{metric}_ci_low'] = values.quantile(0.025)
                    stats[f'{metric}_ci_high'] = values.quantile(0.975)
                    stats[f'{metric}_q25'] = values.quantile(0.25)
                    stats[f'{metric}_q75'] = values.quantile(0.75)

        yearly_stats.append(stats)

    result_df = pd.DataFrame(yearly_stats)
    result_df.to_csv(output_file, index=False)

    print(f" Обработано показателей: {len(key_metrics)} для каждого из {len(result_df)} лет.")

    return result_df


def print_yearly_analysis_summary(yearly_df, metrics_to_show=None, targets=None,
                                  verbose=True, save_to_file=None, scenario_name=None):
    if metrics_to_show is None:
        metrics_to_show = [
            'population_0_49', 'prevalence_total_pct',
            'on_colchicine', 'diagnosed_pct',
            'm694v_homo_in_affected_pct', 'compound_in_affected_pct'
        ]

    def generate_report_lines():
        lines = []

        lines.append("═" * 110)
        lines.append(
            f"Динамика медианных показателей (Калибровка {int(yearly_df['year'].min())}-{int(yearly_df['year'].max())})")
        lines.append("═" * 110)

        for metric in metrics_to_show:
            if f'{metric}_median' not in yearly_df.columns:
                continue

            lines.append(f"\n🔹 Метрика: {get_metric_label(metric)}  [{metric}]")
            lines.append("-" * 110)
            lines.append(
                f"{'Год':<6} | {'Медиана':>12} | {'Δ к прошл.':>12} | {'IQR (75-25)':>15} | {'[2.5% - 97.5%]':>26} | {'N runs':>6}")
            lines.append("-" * 110)

            prev_median = None
            for i, row in yearly_df.iterrows():
                curr_median = row[f'{metric}_median']
                q25 = row.get(f'{metric}_q25', 0)
                q75 = row.get(f'{metric}_q75', 0)
                iqr = q75 - q25

                if prev_median is not None and prev_median != 0:
                    trend = curr_median - prev_median
                    trend_str = f"{trend:>+11.2f}"
                    if 'pct' in metric:
                        trend_str += "%"
                else:
                    trend_str = f"{'-':>12}"

                is_pct = 'pct' in metric or 'freq' in metric
                fmt = ">11.2f%" if is_pct else ">12,.0f" if ('agents' in metric or 'abs' in metric) else ">12.3f"

                if '%' in fmt:
                    clean_fmt = fmt.replace('%', '')
                    val_str = f"{curr_median:{clean_fmt}}%"
                    iqr_str = f"{iqr:{clean_fmt}}%"
                else:
                    val_str = f"{curr_median:{fmt}}"
                    iqr_str = f"{iqr:{fmt}}"

                # перцентили 2,5 и 97,5 по прогонам (analyze_yearly_median_across_runs)
                digits = 2 if is_pct else 0
                range_str = f"[{row[f'{metric}_ci_low']:.{digits}f} - {row[f'{metric}_ci_high']:.{digits}f}]"

                lines.append(
                    f"{int(row['year']):<6} | {val_str} | {trend_str} | {iqr_str} | {range_str:>26} | {int(row['n_runs']):>6}")
                prev_median = curr_median

        lines.append("\n" + "═" * 110)
        return lines

    report_lines = generate_report_lines()

    if verbose:
        for line in report_lines:
            print(line)

    if save_to_file:
        with open(save_to_file, 'w', encoding='utf-8') as f:
            if scenario_name:
                f.write("=" * 110 + "\n")
                f.write(f" Медианный анализ по годам\n")
                f.write(f" Сценарий: {scenario_name} | Дата: {time.strftime('%Y-%m-%d %H:%M')}\n")
                f.write("=" * 110 + "\n\n")

            for line in report_lines:
                f.write(line + "\n")

    return report_lines


def run_multiple_simulations(params: ModelParams,
                             data_files: Tuple,
                             parallel: bool = True,
                             show_progress: bool = True,
                             years_to_keep: Union[List[int], range, None] = None,
                             console: Optional[Console] = None,
                             work_while_running=None):
    """
    Запускает ансамбль симуляций (Monte Carlo) и валидирует стартовые условия.

    Прогоны идут в отдельных процессах (ProcessPoolExecutor): потоки из-за GIL
    не дают ускорения для вычислений на чистом Python.

    work_while_running — необязательная функция без аргументов, которая выполняется
    в главном процессе, пока прогоны считаются в фоне (например, детальная симуляция).
    Если передана, возвращается кортеж (results, её_результат).
    """

    if console is None:
        console = Console()

    birth_rate, death_rate, tfr_data, age_structure, fert_factors = data_files

    # Детальный прогон в главном процессе хранит умерших и занимает памяти
    # примерно как два прогона ансамбля
    reserve = DETAILED_RUN_PROCESSES if work_while_running is not None else 0
    max_workers = choose_workers(params.num_runs, params.initial_population_size,
                                 reserve_processes=reserve) if parallel else 1
    if show_progress:
        console.print(f" Параллельных процессов: {max_workers} "
                      f"(популяция {params.initial_population_size:,}, прогонов {params.num_runs})",
                      style="dim")
    extra_result = None

    results = []
    all_startup_stats = []

    years_set = set(years_to_keep) if years_to_keep is not None else None

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        run_func = partial(
            run_single_simulation_optimized,
            params=params,
            birth_rate_df=birth_rate,
            death_rate_df=death_rate,
            tfr_df=tfr_data,
            age_structure_df=age_structure,
            fertility_factors_df=fert_factors,
            verbose=False,
        )

        future_to_run = {executor.submit(run_func, run_id=i): i for i in range(params.num_runs)}

        if work_while_running is not None:
            extra_result = work_while_running()

        iterator = as_completed(future_to_run)
        if show_progress:
            iterator = tqdm(iterator, total=params.num_runs, desc=" Monte Carlo Ensemble", unit="sim")

        for future in iterator:
            run_result = future.result()
            if not run_result:
                continue

            first_year_data = run_result[0] if isinstance(run_result, list) else run_result
            if 'startup_validation' in first_year_data:
                all_startup_stats.append(first_year_data['startup_validation'])

            if isinstance(run_result, list):
                for yearly_res in run_result:
                    if years_set is None or yearly_res.get('year') in years_set:
                        results.append(yearly_res)
            else:
                if years_set is None or run_result.get('year') in years_set:
                    results.append(run_result)

    if all_startup_stats:
        def to_pct(val):
            return val * 100 if val <= 1.0 else val

        target_metrics = {
            'arm_count': to_pct(params.founder_ethnic_distribution['Armenian']),
            'oth_count': to_pct(params.founder_ethnic_distribution['Other']),
        }

        print_final_validation_average(all_startup_stats, target_metrics)

    console.print(f"Успешно завершено: {params.num_runs} прогонов. Собрано {len(results)} точек данных.", style="green")
    if work_while_running is not None:
        return results, extra_result
    return results


def run_model(model_params: ModelParams, console: Optional[Console] = None):
    if console is None:
        console = Console()

    for f in glob.glob("*.csv") + glob.glob("*.txt"):
        os.remove(f)

    start_time = time.time()

    cpu_count = psutil.cpu_count(logical=True)
    available_memory = psutil.virtual_memory().available / (1024 ** 3)

    quick_mode = available_memory < 4 or model_params.num_runs > 20
    max_workers = min(16, cpu_count) if cpu_count else 4

    data_files = load_demographic_data()
    birth_rate, death_rate, tfr_data, age_structure, fert_factors = data_files

    console.print(f"\n{'=' * 70}", style="bold blue")
    console.print(f"  ЧАСТЬ 1: Симуляции ({model_params.num_runs} прогонов)", style="bold blue")
    console.print(f" {'=' * 70}", style="bold blue")

    def run_detailed_simulation():
        # Детальная симуляция для отчётов (часть 2). Считается в главном процессе
        # одновременно с ансамблем, а не после него. Умершие агенты хранятся —
        # они нужны отчётам по наследованию, PGT и скринингу.
        # Сид 0 = сид прогона №0 ансамбля: отчёты воспроизводимы и описывают этот прогон.
        random.seed(seed_for_run(0))
        np.random.seed(seed_for_run(0))
        detailed = GenerationSimulation(
            params=model_params,
            birth_rate_df=birth_rate,
            death_rate_df=death_rate,
            fertility_rate_df=tfr_data,
            age_structure_df=age_structure,
            fertility_factors_df=fert_factors
        )
        detailed.run_simulation_with_calibration()
        return detailed

    # Детальный прогон идёт одновременно с ансамблем, если в памяти помещаются он и хотя бы
    # один прогон ансамбля; иначе — после ансамбля (дольше, но без нехватки памяти)
    per_run = run_memory_bytes(model_params.initial_population_size)
    need = (DETAILED_RUN_PROCESSES + 1) * per_run
    together = psutil.virtual_memory().available >= need
    console.print(f" Память: один прогон ≈ {per_run / 2 ** 30:.1f} ГБ, детальный ≈ "
                  f"{DETAILED_RUN_PROCESSES * per_run / 2 ** 30:.1f} ГБ, свободно "
                  f"{psutil.virtual_memory().available / 2 ** 30:.1f} ГБ -> детальный прогон "
                  + ("одновременно с ансамблем" if together else "после ансамбля"), style="dim")
    run_kwargs = dict(params=model_params, data_files=data_files, parallel=True, show_progress=True,
                      years_to_keep=list(range(1950, 2126)), console=console)
    if together:
        all_results, sim = run_multiple_simulations(**run_kwargs, work_while_running=run_detailed_simulation)
    else:
        all_results = run_multiple_simulations(**run_kwargs)
        sim = run_detailed_simulation()

    df = pd.DataFrame(all_results)
    df.to_csv("monte_carlo_all_runs.csv", index=False)
    console.print(f"Сохранено {len(all_results)} результатов в monte_carlo_all_runs.csv", style="green")

    target_values = {
        'm694v_homo_in_affected_pct': KRIEGSHAUSER_SHARES['M694V_homozygous'],
        'compound_in_affected_pct': KRIEGSHAUSER_SHARES['compound_heterozygous'],
        'hetero_in_affected_pct': KRIEGSHAUSER_SHARES['heterozygous'],
        'other_homo_in_affected_pct': KRIEGSHAUSER_SHARES['other_homozygous'],
        'late_onset_pct': 3.40
    }

    summary_df = aggregate_multiple_runs(all_results, target_values)

    for _, row in summary_df.iterrows():
        metric_name = row['Метрика'].replace('_', ' ').title()
        ci_val = row.get('95% ДИ (±)', 0)
        mean_val = row['Среднее']
        status = row.get('Валидность', "")

        if 'population' in row['Метрика'] or 'agents' in row['Метрика']:
            console.print(f"{metric_name:<35} | {mean_val:>8.0f} ± {ci_val:>4.0f} | {status}")
        else:
            console.print(f"{metric_name:<35} | {mean_val:>6.2f}% ± {ci_val:>4.2f}% | {status}")

    summary_df.to_csv("monte_carlo_summary.csv", index=False)

    console.print(f"\n{'=' * 80}", style="bold magenta")
    console.print("ЧАСТЬ 2: Детальная валидация", style="bold magenta")
    console.print(f"{'=' * 80}", style="bold magenta")

    # sim уже посчитан в run_detailed_simulation параллельно с ансамблем

    console.print("\n Теоритический анализ менделевского наследования")
    sim._print_detailed_inheritance_stats()

    current_path = os.getcwd()
    if "scenario_1" in current_path:
        scenario_name = "scenario_1"
    elif "scenario_2" in current_path:
        scenario_name = "scenario_2"
    elif "scenario_3" in current_path:
        scenario_name = "scenario_3"
    else:
        scenario_name = "general"

    sim.print_population_stats(scenario_name)

    reports_to_save = [
        ('calibration_check.txt', sim.log_calibration_status, "ПРОВЕРКА КАЛИБРОВКИ ГЕНОТИПОВ"),
        ('allele_report_calibration.txt', sim.print_allele_report, "ОТЧЕТ ПО АЛЛЕЛЯМ"),
        ('final_report_detailed.txt', sim._print_final_summary, "ПОЛНЫЙ ФИНАЛЬНЫЙ ОТЧЕТ"),
        ('fertility_impact.txt', sim.print_fertility_report, "АНАЛИЗ ВЛИЯНИЯ НА ФЕРТИЛЬНОСТЬ"),
    ]

    for filename, method, title in reports_to_save:
        with open(f"{scenario_name}_{filename}", 'w', encoding='utf-8') as f:
            with redirect_stdout(f):
                print("\n" + "=" * 75)
                print(f" {title}")
                print(f" Сценарий: {scenario_name} | Дата: {time.strftime('%Y-%m-%d %H:%M')}")
                print("=" * 75)
                method()
        console.print(f"   {title:<30} -> [bold]{scenario_name}_{filename}[/bold]")

    if scenario_name == "scenario_3":
        with open(f"{scenario_name}_pgt_detailed_report.txt", 'w', encoding='utf-8') as f:
            with redirect_stdout(f):
                print("\n" + "=" * 75)
                print(" Детальный отчет по эффективности PGT")
                print(f" Сценарий: {scenario_name} | Дата: {time.strftime('%Y-%m-%d %H:%M')}")
                print("=" * 75)
                sim.print_pgt_detailed_report()
        console.print(f"    Детальный PGT отчет -> [bold]{scenario_name}_pgt_detailed_report.txt[/bold]")
        console.print("\n Детальный отчет по PGT (вывод в консоль):")
        sim.print_pgt_detailed_report()

    if scenario_name in ("scenario_2", "scenario_3"):
        with open(f"{scenario_name}_screening_efficiency.txt", 'w', encoding='utf-8') as f:
            with redirect_stdout(f):
                sim.print_screening_report()
        console.print(f"    Отчет по скринингу -> {scenario_name}_screening_efficiency.txt")

    if scenario_name == "scenario_3":
        with open(f"{scenario_name}_biologics_report.txt", 'w', encoding='utf-8') as f:
            with redirect_stdout(f):
                print("\n" + "=" * 75)
                print(" Отчет по биопрепаратам (Антитела К ИЛ-1)")
                print(f" Сценарий: {scenario_name} | Дата: {time.strftime('%Y-%m-%d %H:%M')}")
                print("=" * 75)
                living_agents = [a for a in sim.agents.values() if a.alive]
                # резистентность проявляется только у лечащихся, т.е. диагностированных
                diagnosed = [a for a in living_agents if a.is_diagnosed]
                resistant = [a for a in diagnosed if a.is_colchicine_resistant]
                on_antibodies = [a for a in resistant if a.on_antibodies]
                print(f"\nДиагностированных: {len(diagnosed)}")
                print(f"Резистентных к колхицину: {len(resistant)}"
                      f" ({len(resistant) / len(diagnosed) * 100 if diagnosed else 0:.1f}% от диагностированных)")
                print(f"Из них получают биопрепараты: {len(on_antibodies)}")
                if resistant:
                    print(f"Охват биопрепаратами: {len(on_antibodies) / len(resistant) * 100:.1f}%")
        console.print(f"   Отчет по биопрепаратам -> {scenario_name}_biologics_report.txt")

    if all_results:
        console.print(f"\n{'=' * 85}", style="bold cyan")
        console.print(f" Медианный анализ (1950-2125)", style="bold cyan")
        console.print(f"{'=' * 85}", style="bold cyan")

        yearly_median_df = analyze_yearly_median_across_runs(
            results_list=all_results,
            years_range=range(1950, 2126),
            output_file='yearly_median_1950_2125.csv'
        )

        if not yearly_median_df.empty:
            calibration_targets = {
                'm694v_homo_in_affected_pct': KRIEGSHAUSER_SHARES['M694V_homozygous'],
                'compound_in_affected_pct': KRIEGSHAUSER_SHARES['compound_heterozygous'],
                'hetero_in_affected_pct': KRIEGSHAUSER_SHARES['heterozygous'],
                'other_homo_in_affected_pct': KRIEGSHAUSER_SHARES['other_homozygous'],
                'prevalence_all_ages_pct': TARGET_PREVALENCE_ALL_AGES
            }

            print_yearly_analysis_summary(
                yearly_median_df,
                targets=calibration_targets,
                verbose=False,
                save_to_file=f"{scenario_name}_yearly_analysis_summary.txt",
                scenario_name=scenario_name
            )
            console.print(f"   Медианный анализ -> {scenario_name}_yearly_analysis_summary.txt")

            final_year_row = yearly_median_df[yearly_median_df['year'] == 2024]
            if not final_year_row.empty:
                # цель калибровки — распространённость среди всего населения (Amaryan et al., 2024)
                model_val = final_year_row['prevalence_all_ages_pct_median'].values[0]
                target_val = calibration_targets['prevalence_all_ages_pct']
                error = abs(model_val - target_val)

                status_color = "green" if error < 0.05 else "yellow" if error < 0.1 else "red"
                console.print(f"\n[bold {status_color}] вердикт калибровки (2024 г.):[/bold {status_color}]")
                console.print(f"   Модель: {model_val:.3f}% | Цель: {target_val:.3f}% | Ошибка: {error:.3f}%")

            console.print(f"\n Полная статистика по годам (медиана и размах по прогонам): yearly_median_1950_2125.csv")

    total_time = time.time() - start_time
    minutes = int(total_time // 60)
    seconds = total_time % 60
    avg_time_per_run = total_time / model_params.num_runs if model_params.num_runs > 0 else 0

    if all_results:
        output_dir = os.getcwd()
        console.print(f"\n [bold white]Статистика ансамбля ({model_params.num_runs} прогонов):[/bold white]")
        console.print(f"   • База данных: [dim]{output_dir}/[/dim][cyan]monte_carlo_all_runs.csv[/cyan]")
        console.print(f"   • Сводка ДИ:   [dim]{output_dir}/[/dim][cyan]monte_carlo_summary.csv[/cyan]")
        console.print(f"   • Калибровка:  [dim]{output_dir}/[/dim][cyan]yearly_median_1950_2125.csv[/cyan]")

    console.print(f"\n [bold white]Эффективность системы:[/bold white]")
    console.print(f"   ⚡ Общее время: {minutes} мин {seconds:.1f} сек")
    console.print(f"   ⚡ Скорость: {avg_time_per_run:.2f} сек / 1 прогон (симуляция 1950-2125)")


def _load_smoothed(file_path, metric_key, window):
    """
    Медиана и размах по прогонам (2,5–97,5 перцентили), сглаженные скользящим средним.

    Окно не переходит через 2010 г. (начало скрининга) и 2018 г. (начало ПГТ): иначе
    центрированное среднее «растаскивает» скачок на годы до вмешательства (например, число
    пациентов на колхицине в сценарии 3 в 2009 г. получалось ≈5 500 вместо 3 003, как в
    сценарии 1). До 2010 г. все сценарии совпадают и после сглаживания.
    """
    if not os.path.exists(file_path):
        return None
    df = pd.read_csv(file_path)
    med = f"{metric_key}_median"
    if med not in df.columns or df[med].isna().all():
        return None
    cols = [med] + [c for c in (f"{metric_key}_ci_low", f"{metric_key}_ci_high") if c in df.columns]
    data = df[['year'] + cols].dropna(subset=[med]).set_index('year')
    if window > 1:
        period = np.searchsorted([ps.INTERVENTION_YEAR, ps.PGT_YEAR], data.index, side='right')
        data = data.groupby(period).transform(lambda s: _centered_mean(s, window))
    return data


def _centered_mean(s: pd.Series, window: int) -> pd.Series:
    """
    Центрированное скользящее среднее; у краёв окно сужается симметрично (крайняя точка
    не сглаживается), чтобы на границах периодов не было ступенек и сдвига.
    """
    values = s.to_numpy(dtype=float)
    half, n = window // 2, len(values)
    out = np.empty(n)
    for i in range(n):
        h = min(half, i, n - 1 - i)
        out[i] = np.nanmean(values[i - h:i + h + 1])
    return pd.Series(out, index=s.index)


def _plot_from_file(ax, file_path, metric_key, scenario_key, window, band=True, start_year=None):
    data = _load_smoothed(file_path, metric_key, window)
    if data is None:
        return False
    low = data.get(f"{metric_key}_ci_low") if band else None
    high = data.get(f"{metric_key}_ci_high") if band else None
    ps.plot_scenario(ax, data.index, data[f"{metric_key}_median"], scenario_key, low=low, high=high,
                     start_year=start_year)
    return True


def _plot_scenarios(ax, items, metric_key, window, band=True):
    """
    Рисует сценарии; до 2010 г. они одинаковы, поэтому общую историю показывает только
    первый сценарий, а остальные начинаются с года перед вмешательствами.
    """
    drawn = []
    for key, file_path in items:
        start = None if not drawn else ps.INTERVENTION_YEAR - 1
        if _plot_from_file(ax, file_path, metric_key, key, window, band=band, start_year=start):
            drawn.append(key)
    return drawn


def compare_scenarios(file1, file2, output_dir="comparison_results",
                      key1="S1", key2="S2", console=None):
    """Попарное сравнение сценариев (key1, key2 — 'S1' / 'S2' / 'S3')."""

    if console is None:
        from rich.console import Console
        console = Console()

    os.makedirs(output_dir, exist_ok=True)   # графики перезаписываются; statistics/ не трогаем

    name1, name2 = ps.SCENARIOS[key1]['label'], ps.SCENARIOS[key2]['label']
    metrics = ['prevalence_total_pct', 'on_colchicine', 'prevented_births_total', 'm694v_homo_in_affected_pct']

    for metric_key in metrics:
        window = 10 if 'm694v' in metric_key else 5
        fig, ax = ps.new_figure()
        items = [(key1, file1), (key2, file2)]
        if metric_key == 'prevented_births_total':
            items = [(k, f) for k, f in items if k != 'S1']   # в S1 ПГТ нет — линия на нуле не нужна
        drawn = _plot_scenarios(ax, items, metric_key, window)
        if not drawn:
            plt.close(fig)
            continue
        ps.add_timeline_marks(ax)
        ax.set_xlabel('Год')
        ax.set_ylabel(ps.metric_label(metric_key))
        # предотвращённые рождения до ПГТ равны нулю — показываем с 2000 г.
        ax.set_xlim(2000 if metric_key == 'prevented_births_total' else ps.PLOT_START, ps.PLOT_END)
        ax.set_ylim(bottom=0)
        ps.scenario_legend(ax, drawn)
        filename = f"{output_dir}/comparison_{metric_key}.png"
        ps.save(fig, filename)
        console.print(f" График сохранен: {filename}", style="green")

    df1, df2 = pd.read_csv(file1), pd.read_csv(file2)
    last_year = min(df1['year'].max(), df2['year'].max())
    analysis_window = 5

    prev_col = 'prevalence_total_pct_median'
    if prev_col in df1.columns and prev_col in df2.columns:
        prev1_data = df1[df1['year'] > (last_year - analysis_window)][prev_col].dropna()
        prev2_data = df2[df2['year'] > (last_year - analysis_window)][prev_col].dropna()

        if len(prev1_data) > 0 and len(prev2_data) > 0:
            prev1 = prev1_data.mean()
            prev2 = prev2_data.mean()

            console.print(f"\n Анализ эффективности (Среднее за {analysis_window} лет):")
            console.print(f"• Превалентность (0–49 лет) {name1}: [bold]{prev1:.3f}%[/bold]")
            console.print(f"• Превалентность (0–49 лет) {name2}: [bold]{prev2:.3f}%[/bold]")

            if prev1 > 0:
                reduction = ((prev1 - prev2) / prev1 * 100)
                console.print(f"• [green]Снижение превалентности:[/green] [bold]{reduction:.1f}%[/bold]")
        else:
            console.print(f" Недостаточно данных для расчета эффективности", style="yellow")

    prevented_col = 'prevented_births_total_median'
    if prevented_col in df2.columns:
        prevented_val = df2[df2['year'] == last_year][prevented_col].values
        if len(prevented_val) > 0 and not pd.isna(prevented_val[0]):
            console.print(f"• [green]Предотвращено рождений больных детей ({name2}):[/green] "
                          f"[bold]{prevented_val[0]:.1f}[/bold]")


def compare_all_scenarios_together(scenario_files_dict, output_dir="comparison_all_scenarios", console=None):
    """Три сценария на одном графике для каждого показателя."""

    if console is None:
        from rich.console import Console
        console = Console()

    os.makedirs(output_dir, exist_ok=True)   # графики перезаписываются; statistics/ не трогаем

    # (показатель, нижняя и верхняя граница оси Y или None = по данным, окно сглаживания)
    metrics = [
        ('m694v_homo_in_affected_pct', 0, None, 10),
        ('compound_in_affected_pct', 0, None, 10),
        ('hetero_in_affected_pct', 0, None, 10),
        ('other_homo_in_affected_pct', 0, None, 10),
        ('m694v_homo_absolute', 0, None, 5),
        ('m694v_homo_prevalence_pct', 0, None, 5),
        ('affected_all_ages', 0, None, 5),
        ('carriers_all_ages', 0, None, 5),
    ]

    for metric_key, y_min, y_max, window in metrics:
        fig, ax = ps.new_figure()
        drawn = _plot_scenarios(ax, scenario_files_dict.items(), metric_key, window)
        if not drawn:
            plt.close(fig)
            console.print(f" Нет данных для метрики {metric_key}", style="yellow")
            continue
        ps.add_timeline_marks(ax)
        ax.set_xlabel('Год')
        ax.set_ylabel(ps.metric_label(metric_key))
        ax.set_xlim(ps.PLOT_START, ps.PLOT_END)
        ax.set_ylim(bottom=y_min, top=y_max)
        ps.scenario_legend(ax, drawn)
        filename = f"{output_dir}/all_scenarios_{metric_key}.png"
        ps.save(fig, filename)
        console.print(f" График сохранен: {filename}", style="green")

    plot_prevalence_with_interventions(scenario_files_dict, output_dir, console)
    plot_prevented_cases_comparison(scenario_files_dict, output_dir, console)


def plot_prevalence_with_interventions(scenario_files_dict, output_dir, console=None):
    """Главный график: превалентность 0–49 лет в трёх сценариях."""

    if console is None:
        from rich.console import Console
        console = Console()

    metric_key = 'prevalence_total_pct'
    window = 5
    fig, ax = ps.new_figure()
    drawn = _plot_scenarios(ax, scenario_files_dict.items(), metric_key, window)
    if not drawn:
        plt.close(fig)
        return

    ps.add_timeline_marks(ax)
    ax.set_xlabel('Год')
    ax.set_ylabel(ps.metric_label(metric_key))
    ax.set_xlim(ps.PLOT_START, ps.PLOT_END)
    ax.set_ylim(bottom=0)
    ps.scenario_legend(ax, drawn)

    filename = f"{output_dir}/all_scenarios_prevalence_with_zones.png"
    ps.save(fig, filename)
    console.print(f" График сохранен: {filename}", style="green")


def plot_prevented_cases_comparison(scenario_files_dict, output_dir, console=None):
    """Рождения больных детей, предотвращённые ПГТ (накопленно). В S1 ПГТ нет."""

    if console is None:
        from rich.console import Console
        console = Console()

    metric_key = 'prevented_births_total'
    fig, ax = ps.new_figure()
    drawn = [k for k, f in scenario_files_dict.items()
             if k != 'S1' and _plot_from_file(ax, f, metric_key, k, window=1)]
    if not drawn:
        plt.close(fig)
        return

    ps.add_timeline_marks(ax)
    ax.set_xlabel('Год')
    ax.set_ylabel(ps.metric_label(metric_key))
    ax.set_xlim(2000, ps.PLOT_END)
    ax.set_ylim(bottom=0)
    ps.scenario_legend(ax, drawn)

    filename = f"{output_dir}/all_scenarios_prevented_cases.png"
    ps.save(fig, filename)
    console.print(f" График сохранен: {filename}", style="green")


def replot_comparisons(project_root: str, console):
    """Перерисовывает все графики сравнения сценариев по сохранённым медианам, без прогонов."""
    files = {k: os.path.join(project_root, f'scenario_{k[1]}', 'yearly_median_1950_2125.csv')
             for k in ('S1', 'S2', 'S3')}
    compare_all_scenarios_together(files, os.path.join(project_root, 'comparison_all_scenarios'), console)
    for a, b in (('S1', 'S2'), ('S1', 'S3'), ('S2', 'S3')):
        compare_scenarios(files[a], files[b],
                          os.path.join(project_root, f'comparison_results_sc{a[1]}_sc{b[1]}'),
                          key1=a, key2=b, console=console)


def replot_sensitivity(project_root: str, console):
    """Перерисовывает торнадо-диаграммы по сохранённым sensitivity_indices.csv, без прогонов."""
    for name in ('scenario_1', 'scenario_2', 'scenario_3'):
        folder = os.path.join(project_root, f'sensitivity_{name}')
        path = os.path.join(folder, 'sensitivity_indices.csv')
        if not os.path.exists(path):
            console.print(f"[yellow]Нет {path} — пропускаю[/yellow]")
            continue
        indices = pd.read_csv(path)
        for metric in indices['metric'].unique():
            fig = SensitivityAnalysis.plot_tornado_diagram(None, indices, metric, top_n=8)
            if fig:
                ps.save(fig, os.path.join(folder, f'tornado_{metric}.png'))
        console.print(f"[green]✓ Торнадо-диаграммы перерисованы: {folder}[/green]")


def get_metric_label(metric_key):
    """Возвращает читаемое название метрики"""
    return ps.metric_label(metric_key)


def run_sensitivity_analysis_for_scenario(scenario_name: str, scenario_params: ModelParams,
                                          project_root: str,
                                          console: Optional[Console] = None,
                                          population_size: Optional[int] = None,
                                          target_year: int = 2124):
    """
    Запускает анализ чувствительности для конкретного сценария
    """
    if console is None:
        console = Console()

    console.print(Panel(f"АНАЛИЗ ЧУВСТВИТЕЛЬНОСТИ ДЛЯ {scenario_name.upper()}", style="bold yellow"))

    # Проверяем наличие CSV файлов в корневой директории
    required_files = [
        'birth_rate_full_1950_2125.csv',
        'death_rate_full_1950_2125.csv',
        'fertility_rate_full_1950_2125.csv',
        'age_structure_1950.csv',
        'age_fertility_dist.csv'
    ]

    console.print(f"[dim]Корневая директория проекта: {project_root}[/dim]")

    for file in required_files:
        file_path = os.path.join(project_root, file)
        if os.path.exists(file_path):
            console.print(f"[dim]  ✓ Найден: {file}[/dim]")
        else:
            console.print(f"[red]  ✗ Не найден: {file}[/red]")

    # Загрузка демографических данных
    console.print("\n[bold]Загрузка демографических данных...[/bold]")

    data = {}
    for name, filename in [
        ('birth_rate', 'birth_rate_full_1950_2125.csv'),
        ('death_rate', 'death_rate_full_1950_2125.csv'),
        ('fertility_rate', 'fertility_rate_full_1950_2125.csv'),
        ('age_structure_1950', 'age_structure_1950.csv'),
        ('age_fertility_dist', 'age_fertility_dist.csv')
    ]:
        file_path = os.path.join(project_root, filename)
        console.print(f"[dim]Загрузка: {file_path}[/dim]")

        df = pd.read_csv(file_path, sep=';', skipinitialspace=True, decimal='.')

        for col in df.columns:
            if df[col].dtype == 'object':
                df[col] = pd.to_numeric(df[col].astype(str).str.replace(',', '.'), errors='coerce')

        if name in ['age_structure_1950', 'age_fertility_dist']:
            df.set_index(df.columns[0], inplace=True)
            df.index.name = 'Age_Group'
        else:
            df.set_index(df.columns[0], inplace=True)
            df.index.name = 'Year'
            df.columns = [name]

        data[name] = df
        console.print(f"[dim]    ✓ Загружен {filename}: {df.shape}[/dim]")

    console.print("[green]✓ Все данные успешно загружены[/green]")

    # Базовые параметры для анализа
    # Базовые параметры для анализа: все параметры сценария (ModelParams.to_dictionary)
    base_params = scenario_params.to_dictionary()
    base_params['initial_population_size'] = population_size or scenario_params.initial_population_size

    # Инициализация анализа
    sa = SensitivityAnalysis(
        base_params=base_params,
        birth_rate_df=data['birth_rate'],
        death_rate_df=data['death_rate'],
        tfr_df=data['fertility_rate'],
        age_structure_df=data['age_structure_1950'],
        fertility_factors_df=data['age_fertility_dist'],
        target_year=target_year,
    )
    console.print(f"[green]✓ SensitivityAnalysis инициализирован "
                  f"(сравнение на {target_year} год)[/green]")

    # Определяем параметры для анализа и их диапазоны в зависимости от сценария
    if scenario_name == "scenario_1":
        # В статус-кво скрининга и PGT нет: их параметры по определению ни на что
        # не влияют, поэтому анализируются только ассортативность и лечение.
        param_ranges = {
            'ethnic_assortativity': [0.5, 0.7, 0.85, 0.9, 0.95],
            'fertility_recovery': [0.3, 0.5, 0.7, 0.9, 1.0]
        }
    elif scenario_name == "scenario_2":
        param_ranges = {
            'ethnic_assortativity': [0.5, 0.7, 0.75, 0.9, 0.95],
            'screening_coverage': [0.0, 0.3, 0.6, 0.7, 0.9],
            'screening_efficiency': [0.0, 0.3, 0.7, 0.9],
            'pgt_efficiency': [0.0, 0.3, 0.5, 0.7, 0.95],
            'pgt_uptake': [0.0, 0.3, 0.5, 0.7, 0.95],
            'fertility_recovery': [0.5, 0.7, 0.85, 0.9, 1.0]
        }
    else:  # scenario_3
        param_ranges = {
            'ethnic_assortativity': [0.5, 0.55, 0.7, 0.9, 0.95],
            'screening_coverage': [0.0, 0.3, 0.7, 0.8, 0.9],
            'screening_efficiency': [0.0, 0.3, 0.7, 0.8, 0.9],
            'pgt_efficiency': [0.0, 0.3, 0.7, 0.85, 0.95],
            'pgt_uptake': [0.0, 0.3, 0.7, 0.85, 0.95],
            'fertility_recovery': [0.5, 0.7, 0.9, 0.95, 1.0]
        }

    console.print("\n[bold]Параметры для анализа:[/bold]")
    for param, values in param_ranges.items():
        console.print(f"  • {param}: {values}")

    # Создаем директорию для результатов в project_root
    output_dir = os.path.join(project_root, f"sensitivity_{scenario_name}")

    # Удаляем старую директорию если существует
    import shutil
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
        console.print(f"[dim]Старая директория {output_dir} удалена[/dim]")

    os.makedirs(output_dir, exist_ok=True)
    console.print(f"[dim]Результаты будут сохранены в: {output_dir}/[/dim]")

    # Запуск OFAT анализа
    console.print("\n[bold cyan]Запуск OFAT анализа...[/bold cyan]")

    results = sa.run_one_factor_at_a_time(
        param_ranges=param_ranges,
        num_runs_per_scenario=SENSITIVITY_RUNS_PER_VALUE,
        max_workers=None,  # подбирается по ядрам и свободной памяти
    )

    if not results:
        console.print("[red]Нет результатов! Проверьте работу симуляции.[/red]")
        return None, None

    # Преобразуем в DataFrame
    results_df = pd.DataFrame(results)
    console.print(f"[green]✓ Получено {len(results_df)} результатов[/green]")

    # Сохраняем результаты
    sa.save_results(results_df, output_dir)
    console.print(f"[green]✓ Результаты сохранены в {output_dir}/[/green]")

    # Расчет индексов чувствительности
    console.print("\n[bold cyan]Расчет индексов чувствительности...[/bold cyan]")
    sensitivity_df = sa.calculate_sensitivity_indices(results_df)

    if sensitivity_df.empty:
        console.print("[red]Не удалось рассчитать индексы чувствительности[/red]")
        return results_df, None

    console.print(f"[green]✓ Рассчитано {len(sensitivity_df)} индексов чувствительности[/green]")

    # Сохраняем индексы
    sensitivity_file = os.path.join(output_dir, "sensitivity_indices.csv")
    sensitivity_df.to_csv(sensitivity_file, index=False)
    console.print(f"[green]✓ Индексы сохранены в {sensitivity_file}[/green]")

    # Строим торнадо-диаграммы
    console.print("\n[bold cyan]Построение графиков...[/bold cyan]")
    plots_created = 0
    for metric in sa.key_metrics:
        if metric in results_df.columns:
            fig = sa.plot_tornado_diagram(sensitivity_df, metric, top_n=8)
            if fig:
                ps.save(fig, os.path.join(output_dir, f"tornado_{metric}.png"))
                plots_created += 1

    console.print(f"[green]✓ Создано {plots_created} торнадо-диаграмм[/green]")

    # Вывод самых чувствительных параметров
    console.print("\n[bold yellow]Самые чувствительные параметры:[/bold yellow]")
    for metric in sa.key_metrics:
        metric_df = sensitivity_df[sensitivity_df['metric'] == metric]
        if not metric_df.empty:
            top_param = metric_df.loc[metric_df['sensitivity_index'].abs().idxmax()]
            sig = ("p Холма < 0.05" if top_param['p_holm'] < 0.05
                   else f"p Холма = {top_param['p_holm']:.2f}, не значим")
            console.print(f"  • {metric}: {top_param['parameter']} "
                          f"(S = {top_param['sensitivity_index']:+.3f} "
                          f"± {top_param['sensitivity_index_ci95']:.3f}, {sig})")

    # Генерация отчета
    sa.generate_summary_report(sensitivity_df, results_df, output_dir)
    console.print(f"[green]✓ Отчет сгенерирован[/green]")

    console.print(f"\n[bold green]✓ Анализ чувствительности для {scenario_name} завершен![/bold green]")
    console.print(f"  Результаты сохранены в папке: {output_dir}/")

    return results_df, sensitivity_df

# Размер популяции для анализа чувствительности (около 40 прогонов на сценарий).
# None — как в основной модели (ModelParams.initial_population_size).
# Число вроде 134_720 (10%) ускоряет анализ примерно в 10 раз; проценты от масштаба не зависят.
# 10% от населения 1950 г. Для пробного запуска можно поставить 10_000.
SENSITIVITY_POPULATION_SIZE = 134_720

# Год, на который сравниваются результаты в анализе чувствительности.
# 2124 — конец горизонта: эффект скрининга и PGT успевает накопиться.
SENSITIVITY_TARGET_YEAR = 2124

# Прогонов на каждое значение параметра (и на базовый вариант).
# Больше прогонов — уже доверительные интервалы индексов.
SENSITIVITY_RUNS_PER_VALUE = 5

if __name__ == "__main__":
    matplotlib.use('Agg')
    console = Console()
    total_start = time.time()

    # Определяем корневую директорию проекта (там где лежат CSV файлы)
    current_file_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_file_dir)  # поднимаемся из src в thesis
    console.print(f"[dim]Project root: {project_root}[/dim]")

    import shutil
    import sys

    # python FMFmodel.py                     — сценарии, сравнения и анализ чувствительности
    # python FMFmodel.py sensitivity         — только анализ чувствительности (сценарии не трогаются)
    # python FMFmodel.py sensitivity 2 3     — анализ чувствительности только для сценариев 2 и 3
    # python FMFmodel.py scenarios           — только сценарии и сравнения (анализ чувствительности не трогается)
    # python FMFmodel.py sensitivity-plots   — только перерисовать торнадо-диаграммы по готовым индексам
    # python FMFmodel.py plots               — только перерисовать графики сравнения по готовым
    #                                          scenario_N/yearly_median_1950_2125.csv (без прогонов)
    #
    # Необязательные флаги для сценариев (анализ чувствительности их не использует):
    #   --out ПАПКА        — сценарии и сравнения пишутся в ПАПКУ (относительно thesis или абсолютный путь);
    #                        папка должна быть новой или пустой — старые результаты не затираются;
    #                        с plots — перерисовать графики по сценариям из этой папки
    #   --population N     — размер популяции в сценариях (по умолчанию — из ModelParams)
    #   --runs N           — число прогонов Монте-Карло на сценарий (по умолчанию — из ModelParams)
    # Пример: python FMFmodel.py scenarios --out runs_50k_20 --population 50000 --runs 20
    def pop_flag(flag, cast):
        if flag not in sys.argv:
            return None
        i = sys.argv.index(flag)
        if i + 1 >= len(sys.argv):
            sys.exit(f'После {flag} нужно значение')
        value = cast(sys.argv[i + 1])
        del sys.argv[i:i + 2]
        return value

    out_dir = pop_flag('--out', str)
    population_override = pop_flag('--population', int)
    runs_override = pop_flag('--runs', int)
    results_root = os.path.abspath(os.path.join(project_root, out_dir)) if out_dir else project_root
    if (out_dir and sys.argv[1:2] not in (['plots'], ['sensitivity-plots']) and not sys.argv[1:2] == ['sensitivity']
            and os.path.isdir(results_root) and os.listdir(results_root)):
        sys.exit(f'Папка {results_root} уже существует и не пуста — выберите другое имя для --out')

    def scenario_factory(factory):
        """Параметры сценария с учётом --population и --runs."""
        def make():
            p = factory()
            if population_override:
                p.initial_population_size = population_override
            if runs_override:
                p.num_runs = runs_override
            return p
        return make

    base_scenario_params = {'scenario_1': ModelParams.scenario_1,
                            'scenario_2': ModelParams.scenario_2,
                            'scenario_3': ModelParams.scenario_3}
    scenario_params = {name: scenario_factory(f) for name, f in base_scenario_params.items()}
    if out_dir or population_override or runs_override:
        p = scenario_params['scenario_1']()
        console.print(f"[bold]Сценарии: популяция {p.initial_population_size:,}, прогонов {p.num_runs}, "
                      f"папка {results_root}[/bold]")
    if sys.argv[1:2] == ['plots']:
        replot_comparisons(results_root, console)
        sys.exit(0)
    if sys.argv[1:2] == ['sensitivity-plots']:
        replot_sensitivity(project_root, console)
        sys.exit(0)
    only_sensitivity = sys.argv[1:2] == ['sensitivity']
    only_scenarios = sys.argv[1:2] == ['scenarios']
    if only_sensitivity and sys.argv[2:]:
        sensitivity_scenarios = [f'scenario_{n}' for n in sys.argv[2:]]
    else:
        sensitivity_scenarios = list(scenario_params)

    folders_to_clean = [] if only_scenarios else [os.path.join(project_root, f'sensitivity_{name}')
                                                  for name in sensitivity_scenarios]
    if not only_sensitivity:
        folders_to_clean += [os.path.join(results_root, name) for name in (
            'scenario_1', 'scenario_2', 'scenario_3',
            'comparison_all_scenarios', 'comparison_results_sc1_sc2',
            'comparison_results_sc1_sc3', 'comparison_results_sc2_sc3'
        )]

    for folder_path in folders_to_clean:
        folder_name = os.path.relpath(folder_path, project_root)
        if os.path.exists(folder_path):
            shutil.rmtree(folder_path)
            console.print(f"[dim]Очищена папка: {folder_name}[/dim]")

    console.print("[green]✓ Старые результаты очищены[/green]\n")

    # Список необходимых CSV файлов
    required_files = [
        'birth_rate_full_1950_2125.csv',
        'death_rate_full_1950_2125.csv',
        'fertility_rate_full_1950_2125.csv',
        'age_structure_1950.csv',
        'age_fertility_dist.csv'
    ]


    def copy_csv_files(dest_dir):
        """Копирует CSV файлы в директорию сценария"""
        for csv_file in required_files:
            src = os.path.join(project_root, csv_file)
            dst = os.path.join(dest_dir, csv_file)
            if not os.path.exists(dst) and os.path.exists(src):
                shutil.copy(src, dst)


    if not only_sensitivity:
        # СЦЕНАРИЙ 1
        console.print(Panel(f"ЗАПУСК {ps.SCENARIOS['S1']['label'].upper()}\nПериод: 1950–2124 гг."))
        path_s1 = os.path.join(results_root, "scenario_1")
        os.makedirs(path_s1, exist_ok=True)
        copy_csv_files(path_s1)
        os.chdir(path_s1)
        run_model(scenario_params['scenario_1'](), console=console)
        os.chdir(project_root)

        # СЦЕНАРИЙ 2
        console.print(Panel(f"ЗАПУСК {ps.SCENARIOS['S2']['label'].upper()}\nВмешательства с 2010 г., ПГТ с 2018 г."))
        path_s2 = os.path.join(results_root, "scenario_2")
        os.makedirs(path_s2, exist_ok=True)
        copy_csv_files(path_s2)
        os.chdir(path_s2)
        run_model(scenario_params['scenario_2'](), console=console)
        os.chdir(project_root)

        # СЦЕНАРИЙ 3
        console.print(
            Panel(f"ЗАПУСК {ps.SCENARIOS['S3']['label'].upper()}\nВмешательства с 2010 г., ПГТ с 2018 г."))
        path_s3 = os.path.join(results_root, "scenario_3")
        os.makedirs(path_s3, exist_ok=True)
        copy_csv_files(path_s3)
        os.chdir(path_s3)
        run_model(scenario_params['scenario_3'](), console=console)
        os.chdir(project_root)

        console.print("\n Сравнение сценариев на одном графике")

        scenario_files = {
            'S1': os.path.join(results_root, "scenario_1/yearly_median_1950_2125.csv"),
            'S2': os.path.join(results_root, "scenario_2/yearly_median_1950_2125.csv"),
            'S3': os.path.join(results_root, "scenario_3/yearly_median_1950_2125.csv")
        }

        compare_all_scenarios_together(
            scenario_files_dict=scenario_files,
            output_dir=os.path.join(results_root, "comparison_all_scenarios"),
            console=console
        )


        console.print("\nСравнение сценариев")

        compare_scenarios(
            file1=os.path.join(results_root, "scenario_1/yearly_median_1950_2125.csv"),
            file2=os.path.join(results_root, "scenario_2/yearly_median_1950_2125.csv"),
            output_dir=os.path.join(results_root, "comparison_results_sc1_sc2"),
            key1="S1", key2="S2",
            console=console
        )

        compare_scenarios(
            file1=os.path.join(results_root, "scenario_1/yearly_median_1950_2125.csv"),
            file2=os.path.join(results_root, "scenario_3/yearly_median_1950_2125.csv"),
            output_dir=os.path.join(results_root, "comparison_results_sc1_sc3"),
            key1="S1", key2="S3",
            console=console
        )

        compare_scenarios(
            file1=os.path.join(results_root, "scenario_2/yearly_median_1950_2125.csv"),
            file2=os.path.join(results_root, "scenario_3/yearly_median_1950_2125.csv"),
            output_dir=os.path.join(results_root, "comparison_results_sc2_sc3"),
            key1="S2", key2="S3",
            console=console
        )

    # =========================================================
    # АНАЛИЗ ЧУВСТВИТЕЛЬНОСТИ
    # =========================================================
    if not only_scenarios:
        console.print(Panel("ЗАПУСК АНАЛИЗА ЧУВСТВИТЕЛЬНОСТИ ДЛЯ ВСЕХ СЦЕНАРИЕВ", style="bold magenta"))

    for name in ([] if only_scenarios else sensitivity_scenarios):
        run_sensitivity_analysis_for_scenario(name, base_scenario_params[name](), project_root, console=console,
                                              population_size=SENSITIVITY_POPULATION_SIZE,
                                              target_year=SENSITIVITY_TARGET_YEAR)

    # =========================================================
    # ВЫВОД ИТОГОВ
    # =========================================================
    duration = (time.time() - total_start) / 60
    console.print(f"\n[bold green]Полный цикл исследования завершен за {duration:.1f} минут[/bold green]")