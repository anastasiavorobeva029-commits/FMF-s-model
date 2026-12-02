"""
Тесты верификации и валидации модели FMF.

Верификация (код делает то, что задумано):
  * отрицательный контроль — без мутаций MEFV нет больных и носителей;
  * закон Харди–Вайнберга и стабильность частот аллелей;
  * рождаемость и смертность следуют официальным коэффициентам;
  * сценарии совпадают до начала вмешательств (2010 г.);
  * один и тот же сид даёт один и тот же результат (в разных процессах);
  * дети, рождённые после ПГТ, не больны (не M/M).
Валидация (данные, по которым модель не калибровалась):
  * возраст начала болезни у армянских пациентов (Kriegshäuser et al., 2018):
    средний возраст начала, позднее начало у гомозигот M694V и доля позднего
    начала (40+), для которой значение статьи — верхняя граница (возраст начала
    по анамнезу).

Малый масштаб (20 000 агентов, 3 прогона): около 2–3 минут.
Таблицы для диплома — src/verification.py.

Запуск из папки thesis:
    python tests/test_verification.py       # без pytest
    python -m pytest tests -v               # если установлен pytest
"""
import multiprocessing
import os
import random
import sys
from functools import lru_cache

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))

import numpy as np  # noqa: E402

import verification as v  # noqa: E402
from GenerationSimulation import GenerationSimulation  # noqa: E402
from ModelParams import ModelParams  # noqa: E402
from run_optimized import run_light_simulation, seed_for_run  # noqa: E402

TEST_POPULATION = 20_000
TEST_RUNS = 3
SMALL_POPULATION = 5_000


@lru_cache(maxsize=1)
def ensemble():
    return v.run_all(TEST_POPULATION, TEST_RUNS)


@lru_cache(maxsize=1)
def data():
    return v.load_data()


SCENARIOS = {'scenario_1': ModelParams.scenario_1, 'scenario_3': ModelParams.scenario_3}


def in_fresh_processes(func, args_list):
    """Каждая задача — в новом процессе (свой счётчик ID агентов и свой хэш-сид Python)."""
    with multiprocessing.get_context('spawn').Pool(len(args_list), maxtasksperchild=1) as pool:
        return pool.starmap(func, args_list)


def _light_run(params_name: str, run_id: int, end_year: int) -> list:
    params = SCENARIOS[params_name]()
    params.initial_population_size = SMALL_POPULATION
    return run_light_simulation(run_id, params, v.load_data(), end_year=end_year)


def _comparable(rows: list) -> list:
    """Строки без названия сценария — для сравнения прогонов."""
    return [{k: val for k, val in r.items() if k != 'scenario'} for r in rows]


# ======================= ВЕРИФИКАЦИЯ =======================
def test_negative_control_no_disease_without_mutations():
    df = ensemble()[0]
    free = df[df['setup'] == 'mefv_free']
    assert len(free) > 0
    assert free['symptomatic'].sum() == 0, 'больные появились без мутаций'
    assert free['carriers'].sum() == 0, 'носители появились без мутаций'
    assert free['mutant_allele_freq'].max() == 0


def test_negative_control_same_demography():
    """Отсутствие болезни не меняет демографию: численность та же, что с мутациями."""
    df = ensemble()[0]
    free = v.at_year(df, 'mefv_free')['total_population'].mean()
    armenia = v.at_year(df, 'armenia')['total_population'].mean()
    assert abs(free / armenia - 1) < 0.03, f'{free:.0f} против {armenia:.0f}'


def test_hardy_weinberg():
    """Носителей двух мутаций столько, сколько даёт закон Харди–Вайнберга (N·q²)."""
    arm = v.at_year(ensemble()[0], 'armenia')
    for observed, expected in [('n_M694V_homozygous', 'hw_expected_M694V_homozygous'),
                               ('n_two_mutations', 'hw_expected_two_mutations')]:
        o, e = arm[observed].sum(), arm[expected].sum()
        assert abs(o / e - 1) < 0.15, f'{observed}: наблюдается {o}, ожидается {e:.0f}'


def test_allele_frequencies_stable():
    """Наследование без отбора не сдвигает частоты аллелей систематически (1950 -> 2024)."""
    df = ensemble()[0]
    start, end = v.at_year(df, 'armenia', 1950), v.at_year(df, 'armenia')
    for m in v.MUTATIONS:
        q0, q1 = start[f'allele_freq_{m}'].mean(), end[f'allele_freq_{m}'].mean()
        tolerance = v.allele_drift_tolerance(q0)   # у редкого R761H больше случайного дрейфа
        assert abs(q1 / q0 - 1) < tolerance, f'{m}: {q0:.4f} -> {q1:.4f}'


def test_demography_follows_official_rates():
    birth_err, death_err = v.demography_errors(ensemble()[0])
    assert birth_err < 5, f'рождаемость: средняя ошибка {birth_err:.1f}%'
    assert death_err < 5, f'смертность: средняя ошибка {death_err:.1f}%'


def test_scenarios_identical_before_interventions():
    """S1 и S3 с одним сидом совпадают во всём до 2010 г. (метод общих случайных чисел)."""
    end = ModelParams.scenario_1().intervention_start_year
    s1, s3 = in_fresh_processes(_light_run, [('scenario_1', 0, end), ('scenario_3', 0, end)])
    assert _comparable(s1) == _comparable(s3)


def test_same_seed_reproducible():
    """Один сид -> одинаковый результат, даже в разных процессах."""
    a, b = in_fresh_processes(_light_run, [('scenario_1', 7, 1990), ('scenario_1', 7, 1990)])
    assert _comparable(a) == _comparable(b)


def test_pgt_children_are_not_affected():
    """После ПГТ рождается N/N или N/M; M/M — только если у пары нет здоровых эмбрионов."""
    seed = seed_for_run(0)
    random.seed(seed)
    np.random.seed(seed)
    params = ModelParams.scenario_3()
    params.initial_population_size = TEST_POPULATION
    b, d, t, a, f = data()
    sim = GenerationSimulation(params, b, d, t, a, f, keep_dead_agents=True)
    sim.run_simulation_with_calibration(fast_test=True, end_year=2040)
    assert sim.pgt_births > 0, 'за 2018–2039 не было ни одного рождения после ПГТ'

    affected = []
    for cid in sim.pgt_children_ids:
        child = sim.agents[cid]
        father, mother = sim.agents[child.father_id], sim.agents[child.mother_id]
        parents_have_n = 'N' in (father.mefv_allele_1, father.mefv_allele_2,
                                 mother.mefv_allele_1, mother.mefv_allele_2)
        if child.genotype_status == 'at_risk' and parents_have_n:
            affected.append(cid)
    assert not affected, f'{len(affected)} больных детей после ПГТ из {len(sim.pgt_children_ids)}'


def test_child_inherits_ethnicity():
    """У пары одного этноса ребёнок того же этноса; у смешанной — этнос отца или матери."""
    seed = seed_for_run(0)
    random.seed(seed)
    np.random.seed(seed)
    params = ModelParams.scenario_3()     # самая низкая ассортативность — больше смешанных пар
    params.initial_population_size = SMALL_POPULATION
    b, d, t, a, f = data()
    sim = GenerationSimulation(params, b, d, t, a, f, keep_dead_agents=True)
    sim.run_simulation_with_calibration(fast_test=True, end_year=2060)

    mixed, wrong = 0, []
    for child in sim.agents.values():
        if child.father_id not in sim.agents or child.mother_id not in sim.agents:
            continue
        father, mother = sim.agents[child.father_id], sim.agents[child.mother_id]
        if father.ethnicity == mother.ethnicity:
            if child.ethnicity != father.ethnicity:
                wrong.append(child.id)
        else:
            mixed += 1
            if child.ethnicity not in (father.ethnicity, mother.ethnicity):
                wrong.append(child.id)
    assert mixed > 0, 'не было ни одного ребёнка от смешанной пары'
    assert not wrong, f'{len(wrong)} детей с этничностью не от родителей'


def _mm_share_2124(minority_share: float, assortativity: float, run_id: int) -> float:
    import assortativity_analysis as aa
    params = aa.params_for(minority_share, assortativity, TEST_POPULATION)
    rows = run_light_simulation(run_id, params, v.load_data(), end_year=2125)
    return rows[-1]['genetic_sick_pct']


def test_assortativity_mechanism_with_large_minority():
    """
    Механизм ассортативности работает: при меньшинстве 50% (без мутаций) полное
    перемешивание после 2010 г. заметно снижает долю генотипов M/M к 2124 г.
    (теория Валунда: до 50%; в полном расчёте модели ≈ 30%).
    """
    high0, low0, high1, low1 = in_fresh_processes(
        _mm_share_2124, [(0.5, 0.85, 0), (0.5, 0.0, 0), (0.5, 0.85, 1), (0.5, 0.0, 1)])
    reduction = 1 - (low0 + low1) / (high0 + high1)
    assert 0.15 < reduction < 0.5, f'снижение M/M {reduction:.0%}'


def test_ethnic_groups_keep_different_allele_frequencies():
    """
    Наследование этничности сохраняет различия групп: 'Other' стартует без мутаций и
    получает их только через смешанные браки, поэтому к 2024 г. частота мутантных
    аллелей в 'Other' остаётся заметно ниже, чем у армян.
    """
    arm = v.at_year(ensemble()[0], 'armenia')
    assert (arm['mutant_freq_other'] < 0.7 * arm['mutant_freq_armenian']).all(), \
        arm[['mutant_freq_other', 'mutant_freq_armenian']].to_string()


# ======================= ВАЛИДАЦИЯ =======================
def _check_onset(metric: str):
    _, published, (low, high), label, _ = next(c for c in v.ONSET_CHECKS if c[0] == metric)
    mean, _ = v.mean_ci(ensemble()[1][metric])
    assert low <= mean <= high, f'{label}: модель {mean:.2f}, Kriegshäuser 2018 — {published}, допустимо {low}–{high}'


def test_late_onset_share_below_kriegshauser_2018():
    """
    Начало в 40+ — не выше 3,4%: в статье возраст начала по анамнезу, ранние лёгкие
    эпизоды при позднем обращении могут не учитываться, поэтому 3,4% — верхняя граница.
    """
    _check_onset('onset_ge40_pct')


def test_mean_onset_age_kriegshauser_2018():
    _check_onset('mean_onset_lt40')


def test_m694v_homozygote_late_onset_kriegshauser_2018():
    _check_onset('m694v_homo_onset_ge40_pct')


if __name__ == '__main__':
    tests = [(name, func) for name, func in sorted(globals().items())
             if name.startswith('test_') and callable(func)]
    print(f'Ансамбль: {TEST_RUNS} прогона × {TEST_POPULATION:,} агентов...'.replace(',', ' '))
    ensemble()
    import unittest
    suite = unittest.TestSuite(unittest.FunctionTestCase(func) for _, func in tests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
