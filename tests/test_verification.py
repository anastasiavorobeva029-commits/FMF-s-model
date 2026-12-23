"""
Тесты верификации и валидации модели FMF.

Верификация (код делает то, что задумано):
  * отрицательный контроль — без мутаций MEFV нет больных и носителей;
  * расщепление по Менделю по типам пар, закон Харди–Вайнберга и стабильность частот аллелей;
  * рождаемость и смертность следуют официальным коэффициентам;
  * сценарии совпадают до начала вмешательств (2010 г.);
  * один и тот же сид даёт один и тот же результат (в разных процессах);
  * дети, рождённые после ПГТ, не больны (не M/M).
Валидация (данные, по которым модель не калибровалась):
  * возраст начала болезни у армянских пациентов (Kriegshäuser et al., 2018):
    средний возраст начала, позднее начало у гомозигот M694V и доля позднего
    начала (40+), для которой значение статьи — верхняя граница (возраст начала
    по анамнезу).

Масштаб и пороги — в src/test_params.py (VerificationTestParams; пороги верификации — VerificationParams).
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
from test_params import VerificationTestParams, VerificationParams  # noqa: E402


@lru_cache(maxsize=1)
def settings() -> tuple:
    """Параметры тестов и параметры верификации с масштабом тестов."""
    tp = VerificationTestParams()
    return tp, VerificationParams(population=tp.population, runs=tp.runs)


@lru_cache(maxsize=1)
def ensemble():
    return v.run_all(settings()[1])


@lru_cache(maxsize=1)
def data():
    return v.load_data()


def scenario_params(name: str) -> ModelParams:
    return {'scenario_1': ModelParams.scenario_1, 'scenario_3': ModelParams.scenario_3}[name]()


def seeded(run_id: int = 0):
    seed = seed_for_run(run_id)
    random.seed(seed)
    np.random.seed(seed)


def in_fresh_processes(func, args_list):
    """Каждая задача — в новом процессе (свой счётчик ID агентов и свой хэш-сид Python)."""
    with multiprocessing.get_context('spawn').Pool(len(args_list), maxtasksperchild=1) as pool:
        return pool.starmap(func, args_list)


def _light_run(params_name: str, run_id: int, end_year: int) -> list:
    params = scenario_params(params_name)
    params.initial_population_size = settings()[0].small_population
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
    tp, vp = settings()
    df = ensemble()[0]
    free = v.at_year(df, 'mefv_free', vp.check_year)['total_population'].mean()
    armenia = v.at_year(df, 'armenia', vp.check_year)['total_population'].mean()
    assert abs(free / armenia - 1) < tp.same_demography_tolerance, f'{free:.0f} против {armenia:.0f}'


def test_hardy_weinberg():
    """Носителей двух мутаций столько, сколько даёт закон Харди–Вайнберга (N·q²)."""
    vp = settings()[1]
    arm = v.at_year(ensemble()[0], 'armenia', vp.check_year)
    for observed, expected in [('n_M694V_homozygous', 'hw_expected_M694V_homozygous'),
                               ('n_two_mutations', 'hw_expected_two_mutations')]:
        o, e = arm[observed].sum(), arm[expected].sum()
        assert abs(o / e - 1) < vp.hw_tolerance, f'{observed}: наблюдается {o}, ожидается {e:.0f}'


def test_mendel_segregation():
    """
    Ребёнок получает по одному аллелю от каждого родителя: в каждом типе пар доли детей
    N/N, N/M, M/M совпадают с законами Менделя (N/M × N/M -> 1:2:1), невозможных генотипов нет.
    ХВ этого не доказывает: он выполнился бы и при раздаче аллелей из общей популяции.
    """
    vp = settings()[1]
    checks = v.mendel_check(ensemble()[0], vp)
    assert next(c for c in checks if c['cross'] == 'carrier_carrier')['n'] > 0, 'не было детей у пар N/M × N/M'
    bad = [f"{c['label']}: модель {v.shares_str(c['observed'])}, Мендель {v.shares_str(c['expected'])}, "
           f"невозможных {c['impossible']}, p = {c['p']:.4f}" for c in checks if not c['ok']]
    assert not bad, '; '.join(bad)


def test_allele_frequencies_stable():
    """Наследование без отбора не сдвигает частоты аллелей систематически (1950 -> 2024)."""
    vp = settings()[1]
    df = ensemble()[0]
    start, end = v.at_year(df, 'armenia', vp.start_year), v.at_year(df, 'armenia', vp.check_year)
    for m in vp.mutations:
        q0, q1 = start[f'allele_freq_{m}'].mean(), end[f'allele_freq_{m}'].mean()
        tolerance = v.allele_drift_tolerance(q0, vp)   # у редкого R761H больше случайного дрейфа
        assert abs(q1 / q0 - 1) < tolerance, f'{m}: {q0:.4f} -> {q1:.4f}'


def test_demography_follows_official_rates():
    vp = settings()[1]
    birth_err, death_err = v.demography_errors(ensemble()[0], vp)
    assert birth_err < vp.demography_tolerance_pct, f'рождаемость: средняя ошибка {birth_err:.1f}%'
    assert death_err < vp.demography_tolerance_pct, f'смертность: средняя ошибка {death_err:.1f}%'


def test_scenarios_identical_before_interventions():
    """S1 и S3 с одним сидом совпадают во всём до 2010 г. (метод общих случайных чисел)."""
    end = ModelParams.scenario_1().intervention_start_year
    s1, s3 = in_fresh_processes(_light_run, [('scenario_1', 0, end), ('scenario_3', 0, end)])
    assert _comparable(s1) == _comparable(s3)


def test_same_seed_reproducible():
    """Один сид -> одинаковый результат, даже в разных процессах."""
    tp = settings()[0]
    a, b = in_fresh_processes(_light_run, [('scenario_1', tp.reproducibility_seed, tp.reproducibility_end_year)] * 2)
    assert _comparable(a) == _comparable(b)


def test_pgt_children_are_not_affected():
    """После ПГТ рождается только N/N или N/M (пары без здоровых эмбрионов на ПГТ не идут)."""
    tp = settings()[0]
    seeded()
    params = ModelParams.scenario_3()
    params.initial_population_size = tp.population
    sim = GenerationSimulation(params, *data(), keep_dead_agents=True)
    sim.run_simulation_with_calibration(fast_test=True, end_year=tp.pgt_test_end_year)
    assert sim.pgt_births > 0, f'до {tp.pgt_test_end_year} г. не было ни одного рождения после ПГТ'

    affected = [cid for cid in sim.pgt_children_ids if sim.agents[cid].genotype_status == 'at_risk']
    assert not affected, f'{len(affected)} больных детей после ПГТ из {len(sim.pgt_children_ids)}'


def test_no_patients_without_mutations():
    """Больны только носители мутаций — в т.ч. дети 1950 г., чей генотип заменён унаследованным."""
    tp = settings()[0]
    seeded()
    params = ModelParams.scenario_1()
    params.initial_population_size = tp.small_population
    sim = GenerationSimulation(params, *data(), keep_dead_agents=False)
    sim.run_simulation_with_calibration(fast_test=True, end_year=tp.initial_population_end_year)
    wrong = [x.id for x in sim.living.values() if x.clinical_status == 'symptomatic' and x.mutation_type is None]
    assert not wrong, f'{len(wrong)} больных без мутаций в стартовом населении'


def test_child_inherits_ethnicity():
    """У пары одного этноса ребёнок того же этноса; у смешанной — этнос отца или матери."""
    tp = settings()[0]
    seeded()
    params = ModelParams.scenario_3()     # самая низкая ассортативность — больше смешанных пар
    params.initial_population_size = tp.small_population
    sim = GenerationSimulation(params, *data(), keep_dead_agents=True)
    sim.run_simulation_with_calibration(fast_test=True, end_year=tp.ethnicity_test_end_year)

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


def _mm_share_last_year(minority_share: float, assortativity: float, run_id: int) -> float:
    import assortativity_analysis as aa
    tp = settings()[0]
    params = aa.params_for(minority_share, assortativity, tp.population)
    rows = run_light_simulation(run_id, params, v.load_data(), end_year=tp.assortativity_end_year)
    return rows[-1]['genetic_sick_pct']


def test_assortativity_mechanism_with_large_minority():
    """
    Механизм ассортативности работает: при меньшинстве 50% (без мутаций) полное
    перемешивание после 2010 г. заметно снижает долю генотипов M/M к 2124 г.
    (теория Валунда: до 50%; в полном расчёте модели ≈ 30%).
    """
    tp = settings()[0]
    w, runs = tp.large_minority_share, tp.assortativity_run_ids
    high = in_fresh_processes(_mm_share_last_year, [(w, tp.high_assortativity, r) for r in runs])
    low = in_fresh_processes(_mm_share_last_year, [(w, tp.low_assortativity, r) for r in runs])
    reduction = 1 - sum(low) / sum(high)
    low_bound, high_bound = tp.mm_reduction_range
    assert low_bound < reduction < high_bound, f'снижение M/M {reduction:.0%}'


def test_ethnic_groups_keep_different_allele_frequencies():
    """
    Наследование этничности сохраняет различия групп: 'Other' стартует без мутаций и
    получает их только через смешанные браки, поэтому к 2024 г. частота мутантных
    аллелей в 'Other' остаётся заметно ниже, чем у армян.
    """
    tp, vp = settings()
    arm = v.at_year(ensemble()[0], 'armenia', vp.check_year)
    assert (arm['mutant_freq_other'] < tp.other_to_armenian_max_ratio * arm['mutant_freq_armenian']).all(), \
        arm[['mutant_freq_other', 'mutant_freq_armenian']].to_string()


# ======================= ВАЛИДАЦИЯ =======================
def _check_onset(metric: str):
    vp = settings()[1]
    _, published, (low, high), label, _ = next(c for c in vp.onset_checks if c[0] == metric)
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
    vp = settings()[1]
    print(f'Ансамбль: {vp.runs} прогона × {vp.population:,} агентов...'.replace(',', ' '))
    ensemble()
    import unittest
    suite = unittest.TestSuite(unittest.FunctionTestCase(func) for _, func in tests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
