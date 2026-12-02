"""
Параметры проверок и анализов модели FMF: масштаб прогонов, годы, сетки, пороги
тестов и опубликованные значения для сравнения. Значения самой модели — в ModelParams.py,
параметры калибровки — в calibration_params.py.

Каждый раздел — класс-пространство имён, т.к. у анализов есть одноимённые настройки
(например, целевой год):
    Verification  — verification.py (таблицы верификации и валидации)
    Tests         — tests/test_verification.py
    TwoWay        — two_way_analysis.py (охват скринингом × согласие на ПГТ)
    Assortativity — assortativity_analysis.py (доля меньшинства × ассортативность)
    Factorial     — factorial_analysis.py (факторный эксперимент 2 × 2 × 2)
"""
import os

from calibration_params import KRIEGSHAUSER_SHARES

THESIS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Verification:
    OUTPUT_DIR = os.path.join(THESIS_ROOT, 'verification')
    POPULATION = 50_000
    RUNS = 5

    END_YEAR = 2025                     # лёгкие прогоны 1950–2024
    REPORT_YEARS = [1950, 1970, 1990, 2010, 2024]
    CHECK_YEAR = 2024
    COHORT_YEAR = 2016                  # когорта Kriegshäuser et al.: пациенты 2005–2016 гг.
    MUTATIONS = ['M694V', 'V726A', 'M680I', 'R761H']

    SETUPS = {
        'mefv_free': 'Без мутаций MEFV (отрицательный контроль)',
        'armenia': 'Армения (параметры модели)',
    }

    # Пороги проверок
    HW_TOLERANCE = 0.15                 # отклонение от Харди–Вайнберга (с учётом эффекта Валунда)
    ALLELE_DRIFT_TOLERANCE = 0.10       # сдвиг частоты аллеля за 1950–2024
    RARE_ALLELE_DRIFT_TOLERANCE = 0.30  # у редких аллелей случайный дрейф больше
    RARE_ALLELE_FREQ = 0.01             # аллель с частотой ниже — редкий
    DEMOGRAPHY_TOLERANCE_PCT = 5        # средняя ошибка рождаемости и смертности, %

    # Валидация по возрасту начала болезни (Kriegshäuser et al., 2018):
    # (показатель, значение в статье, допустимый диапазон, подпись, где в статье)
    # В статье возраст начала — по анамнезу: при позднем обращении ранние лёгкие эпизоды
    # могут не учитываться, поэтому 3,4% — ВЕРХНЯЯ граница истинной доли позднего начала.
    ONSET_CHECKS = [
        ('onset_ge40_pct', 3.40, (0.0, 3.40),
         'Начало в 40 лет и позже, % пациентов',
         '354 из 10 370 (табл. 4); по анамнезу — верхняя граница'),
        ('mean_onset_lt40', 11.86, (8.9, 14.8),
         'Средний возраст начала при начале до 40 лет, лет', '11,86 ± 9,66 (табл. 4)'),
        ('m694v_homo_onset_ge40_pct', 1.04, (0.0, 3.0),
         'Начало в 40+ среди гомозигот M694V, %', '12 из 1 153 (табл. 3)'),
    ]
    # Справочные показатели (без порога): (показатель, подпись, источник)
    ONSET_REFERENCE = [
        ('onset_lt10_pct', 'Начало до 10 лет, %', '≈60 (обзорная оценка во введении, Tamir et al., 1999)'),
        ('onset_lt20_pct', 'Начало до 20 лет, %', '≈90 (там же)'),
        ('mean_age', 'Средний возраст пациентов, лет', '27,91 ± 15,98 (пациенты центра, 2005–2016)'),
        ('patients', 'Пациентов в снимке модели (на прогон)', '10 370'),
    ]
    GENOTYPE_SHARES = KRIEGSHAUSER_SHARES   # %, табл. 1

    # Чем является каждый показатель: подгонялся (калибровка) или нет (валидация)
    CALIBRATION_VS_VALIDATION = [
        ('Превалентность FMF, 0–49 лет, 2024', '0,51%', 'эпидемиологическая оценка',
         'калибровка', 'onset_prob'),
        ('Доли генотипов среди больных (гетерозиготы / компаунд / гомозиготы M694V)',
         '25,3 / 58,3 / 11,1%', 'Kriegshäuser et al., 2018, табл. 1', 'калибровка',
         'onset_prob (все больные), diagnosis_severity_multiplier (диагностированные)'),
        ('Состоящие на учёте, % населения, 2012–2024', '0,175 → 0,246%', 'регистр МЗ РА (Registered_total)',
         'калибровка', 'diagnosis_slope, diagnosis_intercept'),
        ('Резистентность к колхицину среди диагностированных', '~5%', 'клиники Армении',
         'калибровка', 'resistance_prob_by_genotype'),
        ('Рождения и смерти на 1 000 населения', 'по годам', 'официальная статистика',
         'входные данные', 'нормировка каждый год'),
        ('Впервые выявленные за год, % населения', 'по годам', 'регистр МЗ РА (Total first time)',
         'валидация', '—'),
        ('Возраст начала болезни (доля 40+, средний возраст начала)', '3,4%; 11,9 года',
         'Kriegshäuser et al., 2018, табл. 3–4', 'валидация', '—'),
    ]


class Tests:
    POPULATION = 50_000                 # ансамбль для статистических тестов
    RUNS = 3
    SMALL_POPULATION = 5_000            # быстрые тесты механики

    SAME_DEMOGRAPHY_TOLERANCE = 0.03    # численность без мутаций и с мутациями, 2024
    REPRODUCIBILITY_SEED = 7
    REPRODUCIBILITY_END_YEAR = 1990
    PGT_TEST_END_YEAR = 2040            # ПГТ доступен с 2018 г.
    ETHNICITY_TEST_END_YEAR = 2060
    INITIAL_POPULATION_END_YEAR = 1951  # только стартовое население 1950 г.

    # 'Other' получает мутации только через смешанные браки
    OTHER_TO_ARMENIAN_MAX_RATIO = 0.7

    # Механизм ассортативности при большом меньшинстве (без мутаций)
    LARGE_MINORITY_SHARE = 0.5
    HIGH_ASSORTATIVITY = 0.85
    LOW_ASSORTATIVITY = 0.0
    ASSORTATIVITY_RUN_IDS = [0, 1]
    MM_REDUCTION_RANGE = (0.15, 0.5)    # теория Валунда: до 50%; в модели ≈ 30%
    ASSORTATIVITY_END_YEAR = 2125       # доля M/M — в последний год (2124)


class TwoWay:
    OUTPUT_DIR = os.path.join(THESIS_ROOT, 'two_way_analysis')
    POPULATION = 50_000
    RUNS = 5

    COVERAGE_VALUES = [0.2, 0.4, 0.6, 0.8, 1.0]
    UPTAKE_VALUES = [0.2, 0.4, 0.6, 0.8, 1.0]
    SCREENING_EFFICIENCY = 0.8          # как в сценарии 3
    PGT_EFFICIENCY = 0.85               # как в сценарии 3

    TARGET_YEAR = 2070
    WINDOW = 5                          # 2066–2070
    TARGET_REDUCTION_PCT = 25
    METRIC = 'prevalence_total_pct'


class Assortativity:
    OUTPUT_DIR = os.path.join(THESIS_ROOT, 'assortativity_analysis')
    POPULATION = 50_000
    RUNS = 10

    MINORITY_SHARES = [0.02, 0.05, 0.10, 0.20, 0.30, 0.50]
    HIGH_ASSORTATIVITY = 0.85           # статус-кво
    LOW_ASSORTATIVITY = 0.0             # полное перемешивание — максимально возможный эффект
    SCENARIO_3_ASSORTATIVITY = 0.55
    YEARS = [2010, 2050, 2124]
    TARGET_YEAR = 2124
    METRICS = ['genetic_sick_pct', 'prevalence_total_pct']

    # Доля неармян по переписям (таблица «Национальные меньшинства», сумма основных групп)
    CENSUS_MINORITY = {1959: 0.12, 1989: 0.07, 2011: 0.02}


class Factorial:
    OUTPUT_DIR = os.path.join(THESIS_ROOT, 'factorial_analysis')
    POPULATION = 50_000
    RUNS = 10

    TARGET_YEARS = [2070, 2124]
    WINDOW = 10                         # усреднение: 2061–2070 и 2115–2124
    METRICS = {'genetic_sick_pct': 'доля генотипов M/M',
               'prevalence_total_pct': 'превалентность 0–49 лет'}
    FACTORS = {
        'pharma': 'Ф: фармакотерапия',
        'screening': 'С: скрининг + ПГТ',
        'assortativity': 'А: снижение ассортативности',
    }
    HYPOTHESIS_CELLS = (('screening', 'assortativity'), ('pharma',))   # «С + А» против «Ф»
