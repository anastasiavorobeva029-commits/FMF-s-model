import hashlib
import os
import random
from typing import Union, Dict, Any, List

import numpy as np
import psutil

from GenerationSimulation import GenerationSimulation
from ModelParams import ModelParams

# Оценка пиковой памяти одного прогона. Замер 13.12.2026 (Windows, 50 000 агентов): рабочий
# процесс занимает ~650 МБ уже в начале прогона, т.е. ~10 КБ на стартового агента, а не 2,1 КБ,
# как считалось раньше (из-за этого запускалось 7 процессов и не хватало памяти).
# Берём 14 КБ на агента — с запасом на рост населения к середине века.
BYTES_PER_INITIAL_AGENT = 14_000
BASE_PROCESS_BYTES = 150 * 2 ** 20
# Запас свободной памяти. Уже открытые программы (PyCharm, браузер) в «свободную» память не
# входят, поэтому резерв нужен только на их рост и на систему.
RESERVED_FOR_OTHERS_BYTES = 1 * 2 ** 30
# Детальный прогон (умершие агенты хранятся) — замер ~3,8 КБ на стартового агента,
# т.е. примерно как два обычных прогона
DETAILED_RUN_PROCESSES = 2


def run_memory_bytes(population: int) -> int:
    """Пиковая память одного прогона ансамбля, байт."""
    return BASE_PROCESS_BYTES + BYTES_PER_INITIAL_AGENT * population


def choose_workers(n_tasks: int, population: int, reserve_processes: int = 0) -> int:
    """
    Сколько процессов запускать параллельно: не больше задач, не больше (ядер - 1)
    и столько, сколько помещается в свободную память.
    reserve_processes — сколько «тяжёлых» симуляций уже идёт в главном процессе.
    Переменная окружения FMF_MAX_WORKERS задаёт число процессов вручную (вместо оценки
    по памяти; не больше числа задач и ядер).
    """
    cpu = max(1, (os.cpu_count() or 2) - 1 - reserve_processes)
    manual = os.environ.get('FMF_MAX_WORKERS')
    if manual:
        return max(1, min(n_tasks, cpu, int(manual)))
    per_run = run_memory_bytes(population)
    avail = (psutil.virtual_memory().available - RESERVED_FOR_OTHERS_BYTES
             - reserve_processes * per_run)
    by_mem = max(1, int(avail // per_run))
    return max(1, min(n_tasks, cpu, by_mem))


def seed_for_run(run_id: Union[str, int]) -> int:
    """
    Сид прогона: числовой run_id используется как есть, строковый — через md5.

    Прогон №k всех сценариев получает один и тот же сид k. Поскольку до
    intervention_start_year сценарии ведут себя одинаково, это метод общих
    случайных чисел (common random numbers): разница между сценариями
    отражает эффект вмешательства, а не случайность.
    """
    if isinstance(run_id, int):
        return run_id
    return int(hashlib.md5(str(run_id).encode()).hexdigest(), 16) % (2 ** 32)


def run_single_simulation_optimized(run_id: Union[str, int],
                                    params: ModelParams,
                                    birth_rate_df,
                                    death_rate_df,
                                    tfr_df,
                                    age_structure_df,
                                    fertility_factors_df,
                                    verbose: bool = False) -> List[Dict[str, Any]]:
    """Один прогон ансамбля Монте-Карло: годовые показатели 1950–2124."""
    seed_val = seed_for_run(run_id)
    random.seed(seed_val)
    np.random.seed(seed_val)

    sim = GenerationSimulation(
        params=params,
        birth_rate_df=birth_rate_df,
        death_rate_df=death_rate_df,
        fertility_rate_df=tfr_df,
        age_structure_df=age_structure_df,
        fertility_factors_df=fertility_factors_df,
        # для ансамбля нужны только годовые показатели -> умерших не храним
        keep_dead_agents=False,
    )

    yearly_results = sim.run_simulation_with_calibration(run_id=run_id)

    # Метаданные для последующей агрегации
    for entry in yearly_results:
        entry['scenario'] = params.name
        entry['run_id'] = run_id
        entry['seed'] = seed_val
        # SensitivityAnalysis отбирает только записи со status == 'success'
        entry['status'] = 'success'

    if verbose:
        print(f"Прогон {run_id} завершен (сид {seed_val}).")

    return yearly_results


def run_light_simulation(run_id: int, params: ModelParams, data: tuple,
                         end_year: int = 2125) -> List[Dict[str, Any]]:
    """
    Быстрый прогон для тестов, верификации и двумерного анализа: лёгкая статистика
    (collect_light_stats) за каждый год 1950..end_year-1, без детальных отчётов.
    data = (birth_rate_df, death_rate_df, tfr_df, age_structure_df, fertility_factors_df).
    """
    seed_val = seed_for_run(run_id)
    random.seed(seed_val)
    np.random.seed(seed_val)
    birth_df, death_df, tfr_df, age_df, fert_df = data
    sim = GenerationSimulation(
        params=params,
        birth_rate_df=birth_df, death_rate_df=death_df, fertility_rate_df=tfr_df,
        age_structure_df=age_df, fertility_factors_df=fert_df,
        keep_dead_agents=False,
    )
    rows = sim.run_simulation_with_calibration(run_id=run_id, fast_test=True, end_year=end_year)
    for row in rows:
        row['scenario'] = params.name
        row['seed'] = seed_val
    return rows
