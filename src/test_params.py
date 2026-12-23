"""
Параметры проверок и анализов модели FMF: масштаб прогонов, годы, сетки, пороги
тестов и опубликованные значения для сравнения.

Устроены как ModelParams: в скрипте создаётся объект (например, TwoWayParams()),
он передаётся в функции и в параллельные процессы; значения можно поменять у объекта.
Значения самой модели — в ModelParams.py, параметры калибровки — в calibration_params.py.

    VerificationParams  — verification.py (таблицы верификации и валидации)
    VerificationTestParams — tests/test_verification.py (имя не начинается с Test: иначе pytest примет его за тест)
    TwoWayParams        — two_way_analysis.py (охват скринингом × согласие на ПГТ)
    AssortativityParams — assortativity_analysis.py (доля меньшинства × ассортативность)
    FactorialParams     — factorial_analysis.py (факторный эксперимент 2 × 2 × 2)
    ProgrammeTimingParams — programme_timing.py (поздний старт и остановка программы)
    VillageParams       — closed_village.py (закрытая деревня: исчезнут ли болезнь и носительство)
    EconomicParams      — economic_analysis.py (затраты программы и стоимость предотвращённого случая)
"""
import os
from dataclasses import dataclass, field

from calibration_params import KRIEGSHAUSER_SHARES, THESIS_ROOT


@dataclass
class VerificationParams:
    output_dir: str = os.path.join(THESIS_ROOT, 'verification')
    population: int = 50_000
    runs: int = 20

    end_year: int = 2025                # лёгкие прогоны 1950–2024
    start_year: int = 1950
    check_year: int = 2024
    report_years: tuple = (1950, 1970, 1990, 2010, 2024)
    cohort_year: int = 2016             # когорта Kriegshäuser et al.: пациенты 2005–2016 гг.
    mutations: tuple = ('M694V', 'V726A', 'M680I', 'R761H')

    setups: dict = field(default_factory=lambda: {
        'mefv_free': 'Без мутаций MEFV (отрицательный контроль)',
        'armenia': 'Армения (параметры модели)',
    })
    genotype_labels: dict = field(default_factory=lambda: {
        'M694V_homozygous': 'гомозиготы M694V',
        'compound_heterozygous': 'компаунд-гетерозиготы',
        'other_homozygous': 'другие гомозиготы',
        'heterozygous': 'гетерозиготы (одна мутация)',
    })

    # Пороги проверок
    hw_tolerance: float = 0.15                  # отклонение от Харди–Вайнберга (с учётом эффекта Валунда)
    allele_drift_tolerance: float = 0.10        # сдвиг частоты аллеля за 1950–2024
    rare_allele_drift_tolerance: float = 0.30   # у редких аллелей случайный дрейф больше
    rare_allele_freq: float = 0.01              # аллель с частотой ниже — редкий
    demography_tolerance_pct: float = 5         # средняя ошибка рождаемости и смертности, %

    # Расщепление по Менделю: естественные рождения (без ПГТ) по типу пары родителей.
    # N — без мутаций, N/M — одна мутация, M/M — две (любые из 4 мутаций модели).
    # (тип пары, подпись, теоретические доли детей N/N, N/M, M/M)
    mendel_crosses: list = field(default_factory=lambda: [
        ('healthy_healthy', 'N/N × N/N', (1.0, 0.0, 0.0)),
        ('carrier_healthy', 'N/N × N/M', (0.5, 0.5, 0.0)),
        ('carrier_carrier', 'N/M × N/M', (0.25, 0.5, 0.25)),
        ('affected_healthy', 'N/N × M/M', (0.0, 1.0, 0.0)),
        ('affected_carrier', 'N/M × M/M', (0.0, 0.5, 0.5)),
        ('affected_affected', 'M/M × M/M', (0.0, 0.0, 1.0)),
    ])
    mendel_alpha: float = 0.001                 # хи-квадрат: отклонение от 1:2:1 и т.п. отвергается при p < alpha

    # Валидация по возрастному составу регистра МЗ РА (по возрастам модель не подбиралась):
    # доли 0–14 / 15–17 / 18+ среди состоящих на учёте и впервые поставленных, сумма за годы
    registry_file: str = os.path.join(THESIS_ROOT, 'FMF_data2.csv')
    registry_years: tuple = (2012, 2024)
    registry_age_columns: dict = field(default_factory=lambda: {
        # (показатель модели, подпись): {группа модели: столбец регистра}
        ('diagnosed', 'Состоят на учёте'): {
            '0_14': 'Registered 0-14y_Total', '15_17': 'Registered 15-17y_Total',
            '18plus': 'Registered adults_Total'},
        ('new_diagnoses', 'Впервые на учёте за год'): {
            '0_14': 'First time 0-14y_Total', '15_17': 'First time 15-17y_Total',
            '18plus': 'First time adults_Total'},
    })
    registry_age_labels: dict = field(default_factory=lambda: {
        '0_14': '0–14 лет', '15_17': '15–17 лет', '18plus': '18 лет и старше'})

    # Валидация по возрасту начала болезни (Kriegshäuser et al., 2018):
    # (показатель, значение в статье, допустимый диапазон, подпись, где в статье)
    # В статье возраст начала — по анамнезу: при позднем обращении ранние лёгкие эпизоды
    # могут не учитываться, поэтому 3,4% — ВЕРХНЯЯ граница истинной доли позднего начала.
    onset_checks: list = field(default_factory=lambda: [
        ('onset_ge40_pct', 3.40, (0.0, 3.40),
         'Начало в 40 лет и позже, % пациентов',
         '354 из 10 370 (табл. 4); по анамнезу — верхняя граница'),
        ('mean_onset_lt40', 11.86, (8.9, 14.8),
         'Средний возраст начала при начале до 40 лет, лет', '11,86 ± 9,66 (табл. 4)'),
        ('m694v_homo_onset_ge40_pct', 1.04, (0.0, 3.0),
         'Начало в 40+ среди гомозигот M694V, %', '12 из 1 153 (табл. 3)'),
    ])
    # Справочные показатели (без порога): (показатель, подпись, источник)
    onset_reference: list = field(default_factory=lambda: [
        ('onset_lt10_pct', 'Начало до 10 лет, %', '≈60 (обзорная оценка во введении, Tamir et al., 1999)'),
        ('onset_lt20_pct', 'Начало до 20 лет, %', '≈90 (там же)'),
        ('mean_age', 'Средний возраст пациентов, лет', '27,91 ± 15,98 (пациенты центра, 2005–2016)'),
        ('patients', 'Пациентов в снимке модели (на прогон)', '10 370'),
    ])
    genotype_shares: dict = field(default_factory=lambda: dict(KRIEGSHAUSER_SHARES))   # %, табл. 1

    # Чем является каждый показатель: подгонялся (калибровка) или нет (валидация)
    calibration_vs_validation: list = field(default_factory=lambda: [
        ('Распространённость FMF, все возрасты, 2012–2024', '0,547% (54,7 на 10 000)', 'Amaryan et al., 2024',
         'калибровка', 'onset_prob'),
        ('Доли генотипов среди больных (гетерозиготы / компаунд / гомозиготы M694V / другие гомозиготы)',
         '33,2 / 49,8 / 11,8 / 5,3%', 'Kriegshäuser et al., 2018, табл. 1 (пересчёт на 4 мутации модели)', 'калибровка',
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
    ])


@dataclass
class VerificationTestParams:
    population: int = 50_000                # ансамбль для статистических тестов
    runs: int = 3
    small_population: int = 5_000           # быстрые тесты механики

    same_demography_tolerance: float = 0.03     # численность без мутаций и с мутациями, 2024
    reproducibility_seed: int = 7
    reproducibility_end_year: int = 1990
    pgt_test_end_year: int = 2040               # ПГТ доступен с 2018 г.
    ethnicity_test_end_year: int = 2060
    initial_population_end_year: int = 1951    # только стартовое население 1950 г.

    # 'Other' получает мутации только через смешанные браки
    other_to_armenian_max_ratio: float = 0.7

    # Механизм ассортативности при большом меньшинстве (без мутаций)
    large_minority_share: float = 0.5
    high_assortativity: float = 0.85
    low_assortativity: float = 0.0
    assortativity_run_ids: tuple = (0, 1)
    mm_reduction_range: tuple = (0.15, 0.5)     # теория Валунда: до 50%; в модели ≈ 30%
    assortativity_end_year: int = 2125          # доля M/M — в последний год (2124)


@dataclass
class TwoWayParams:
    output_dir: str = os.path.join(THESIS_ROOT, 'two_way_analysis')
    population: int = 50_000
    runs: int = 5

    coverage_values: list = field(default_factory=lambda: [0.2, 0.4, 0.6, 0.8, 1.0])
    uptake_values: list = field(default_factory=lambda: [0.2, 0.4, 0.6, 0.8, 1.0])
    screening_efficiency: float = 0.8       # как в сценарии 3
    pgt_efficiency: float = 0.85            # как в сценарии 3

    target_year: int = 2070
    window: int = 5                         # 2066–2070
    target_reduction_pct: float = 25
    metric: str = 'prevalence_total_pct'


@dataclass
class AssortativityParams:
    output_dir: str = os.path.join(THESIS_ROOT, 'assortativity_analysis')
    population: int = 50_000
    runs: int = 10

    minority_shares: list = field(default_factory=lambda: [0.02, 0.05, 0.10, 0.20, 0.30, 0.50])
    high_assortativity: float = 0.85        # статус-кво
    low_assortativity: float = 0.0          # полное перемешивание — максимально возможный эффект
    scenario_3_assortativity: float = 0.55
    years: tuple = (2010, 2050, 2124)
    target_year: int = 2124
    metrics: tuple = ('genetic_sick_pct', 'prevalence_total_pct')

    # Доля неармян по переписям (таблица «Национальные меньшинства», сумма основных групп)
    census_minority: dict = field(default_factory=lambda: {1959: 0.12, 1989: 0.07, 2011: 0.02})


@dataclass
class ProgrammeTimingParams:
    output_dir: str = os.path.join(THESIS_ROOT, 'programme_timing')
    # Готовые прогоны сценариев 1:1 для графика «болезнь и носители» (без новых расчётов)
    scenarios_root: str = THESIS_ROOT
    population: int = 50_000
    runs: int = 20

    start_years: tuple = (2027, 2037, 2047)  # скрининг, ПГТ и лечение сценария 3 — с этого года
    stop_start_year: int = 2027              # вариант с остановкой: программа работает stop_after лет
    stop_after: int = 30
    target_year: int = 2124
    window: int = 5                          # усреднение: 2120–2124


@dataclass
class VillageParams:
    output_dir: str = os.path.join(THESIS_ROOT, 'closed_village')
    # (число жителей, снижение рождаемости у больных женщин). 0 — болезнь не мешает иметь детей;
    # 0,3 — как у нелеченых в основной модели (disease_fertility_penalty)
    variants: tuple = ((1000, 0.0), (1000, 0.3), (300, 0.0), (100, 0.0))
    villages: int = 200                 # деревень (прогонов) на вариант
    max_years: int = 30_000             # дольше не считаем: деревня отмечается как «не дождались»
    life_expectancy: float = 75.0       # средняя продолжительность жизни; число жителей постоянно
    record_every: int = 10              # шаг записи, лет
    checkpoints: tuple = (100, 500, 1000, 2000, 5000, 10_000, 20_000, 30_000)
    # Обратный вопрос (режим size): какой должна быть деревня, чтобы к сроку не осталось больных
    sizes: tuple = (10, 15, 20, 30, 50, 75, 100, 150, 200, 300)
    horizons: tuple = (100, 300, 500, 1000, 2000)


@dataclass
class FactorialParams:
    output_dir: str = os.path.join(THESIS_ROOT, 'factorial_analysis')
    population: int = 50_000
    runs: int = 10

    target_years: tuple = (2070, 2124)
    window: int = 10                        # усреднение: 2061–2070 и 2115–2124
    metrics: dict = field(default_factory=lambda: {'genetic_sick_pct': 'доля генотипов M/M',
                                                   'prevalence_total_pct': 'превалентность'})
    factors: dict = field(default_factory=lambda: {
        'pharma': 'Улучшенное лечение',
        'screening': 'Скрининг и ПГТ',
        'assortativity': 'Снижение ассортативности',
    })
    # подписи вариантов на графиках и в таблицах: названия включённых факторов через «+»
    factor_short: dict = field(default_factory=lambda: {'pharma': 'улучшенное лечение', 'screening': 'скрининг и ПГТ',
                                                        'assortativity': 'снижение ассортативности'})
    baseline_label: str = 'Сценарий 1 (статус-кво)'
    # «скрининг и ПГТ + снижение ассортативности» против «улучшенного лечения»
    hypothesis_cells: tuple = (('screening', 'assortativity'), ('pharma',))


@dataclass
class HypothesisStatsParams:
    """Статистическая проверка гипотезы по прогонам факторного эксперимента (hypothesis_statistics.py)."""
    output_dir: str = os.path.join(THESIS_ROOT, 'factorial_analysis', 'statistics')
    alpha: float = 0.05
    # Граница практической эквивалентности для теста TOST, п.п. снижения относительно сценария 1:
    # эффект меньше 5 п.п. считается практически нулевым (это менее 1/10 эффекта скрининга с ПГТ, ≈ 57 п.п.)
    equivalence_margin: float = 5.0
    # Факторы, для которых проверяется отсутствие практического эффекта
    equivalence_factors: tuple = ('pharma', 'assortativity')
    # Дополнительное сравнение: нужен ли ПГТ на фоне улучшенного лечения
    extra_cells: tuple = (('pharma', 'screening'), ('pharma',))
    # Число прогонов, для которых показывается ширина 95% ДИ (обоснование числа прогонов)
    runs_grid: tuple = (3, 5, 10, 20, 50)


@dataclass
class ScenarioStatsParams:
    """Статистическое сравнение сценариев 2 и 3 со сценарием 1 по прогонам (scenario_statistics.py)."""
    output_dir: str = os.path.join(THESIS_ROOT, 'comparison_all_scenarios', 'statistics')
    # Папка, в которой лежат scenario_1..3/monte_carlo_all_runs.csv (run_id совпадает с сидом:
    # метод общих случайных чисел). По умолчанию — результаты FMFmodel.py в корне thesis;
    # для прогонов в другом масштабе — копия этих папок (второй аргумент запуска).
    runs_root: str = THESIS_ROOT
    scenarios: tuple = ('scenario_1', 'scenario_2', 'scenario_3')
    # Проверка нормальности и критерий Уилкоксона имеют смысл только при достаточном числе прогонов
    min_runs_for_distribution_tests: int = 5
    labels: dict = field(default_factory=lambda: {'scenario_1': 'Сценарий 1', 'scenario_2': 'Сценарий 2',
                                                  'scenario_3': 'Сценарий 3'})
    # Основной показатель — распространённость 0–49 лет (в ней видно действие ПГТ на родившихся после 2018 г.);
    # все возрасты — дополнительно, для сопоставления с калибровкой (0,547%, все возрасты)
    metrics: dict = field(default_factory=lambda: {'prevalence_total_pct': 'распространённость, 0–49 лет',
                                                   'true_prevalence_genetic': 'доля генотипов M/M',
                                                   'prevalence_all_ages_pct': 'распространённость, все возрасты'})
    # Контрольные годы: каждые 10 лет с 2020 г. и конец горизонта
    target_years: tuple = tuple(range(2020, 2121, 10)) + (2124,)
    window: int = 5                          # среднее за 5 лет до контрольного года (как в разделе 3.3)
    # Эффект по годам (таблица и рисунок): с 2005 г. (до вмешательств — ноль) до конца горизонта
    effect_years: tuple = tuple(range(2005, 2125))
    # Сравнения (вариант 1, вариант 2): H1 — показатель в варианте 1 снижен сильнее, чем в варианте 2.
    # Поправка Холма — внутри каждого сравнения (все контрольные годы и показатели одного сравнения)
    comparisons: tuple = (('scenario_2', 'scenario_1'), ('scenario_3', 'scenario_1'), ('scenario_3', 'scenario_2'))
    intervention_start_year: int = 2010     # до этого года сценарии должны совпадать прогон в прогон
    alpha: float = 0.05


@dataclass
class EconomicParams:
    """
    Экономическая оценка программы скрининга и ПГТ (economic_analysis.py).
    Цены — драмы РА (AMD); у каждой цены три значения: (нижнее, базовое, верхнее).
    Новых прогонов нет: используются прогоны сценариев 1:1 (scenario_N/monte_carlo_all_runs.csv).
    """
    output_dir: str = os.path.join(THESIS_ROOT, 'economic_analysis')
    runs_root: str = THESIS_ROOT
    scenarios: tuple = ('scenario_2', 'scenario_3')
    baseline: str = 'scenario_1'
    start_year: int = 2010                  # начало программы и год приведения затрат
    end_year: int = 2124
    discount_rate: float = 0.03             # ставка дисконтирования (3% — стандарт экономической оценки)
    discount_rates_check: tuple = (0.0, 0.05)
    usd_rate: float = 360.0                 # AMD за 1 USD (ЦБ РА, 29.10.2026, ≈360)

    # Тест на мутации MEFV, на одного человека (тестируются оба партнёра).
    # Fertility Center (Ереван), прайс 2025: FMF, 13 мутаций — 40 000; 26 мутаций — 60 000.
    # Нижнее значение — допущение: тест только на четыре частые мутации дешевле панели.
    test_price: tuple = (25_000, 40_000, 60_000)

    # Один цикл ЭКО с ПГТ-М, Fertility Center (Ереван), прайс 2025:
    #   ЭКО 1 430 000 + препараты 730 000 + тест ПГТ-М 1 000 000 (категория 1) или 1 733 000 (категория 2)
    #   + биопсия 180 000 за каждый эмбрион (embryos_biopsied эмбрионов).
    # Нижнее — ПГТ с биопсией за эмбрион по тому же прайсу (270 000 за эмбрион) без отдельной оплаты теста.
    ivf_price: int = 1_430_000
    ivf_drugs_price: int = 730_000
    pgt_m_setup_price: tuple = (0, 1_000_000, 1_733_000)
    per_embryo_price: tuple = (270_000, 180_000, 180_000)
    embryos_biopsied: tuple = (4, 4, 6)

    # Доля циклов с ПГТ-М/СР, закончившихся живорождением (HFEA, Великобритания, 2014–2016:
    # 18,9–38,2% на цикл; Theobald et al., 2020). В модели успех цикла — pgt_efficiency (0,5 и 0,85),
    # поэтому число циклов берётся не из модели, а как рождения после ПГТ / live_birth_per_cycle.
    live_birth_per_cycle: tuple = (0.40, 0.30, 0.20)

    # Лечение одного диагностированного пациента в год: колхицин 1–1,5 мг/сут
    # (Arpimed 1 мг №96 — 4 000–4 650 AMD; импортный 1 мг №60 — 8 800–9 680 AMD).
    treatment_per_year: tuple = (15_000, 20_000, 90_000)

    # Консультация генетика для каждой выявленной пары высокого риска. Открытых прайсов нет
    # (в Национальном центре инфекционных заболеваний консультация бесплатна) — допущение.
    counselling_price: tuple = (10_000, 15_000, 20_000)

    # Порог «стоимость года здоровья»: ВВП на душу населения Армении, 2024 г., долл. США
    # (Всемирный банк, ряд NY.GDP.PCAP.CD — 8 556). Ориентиры ВОЗ: 1 ВВП — очень эффективно, 3 ВВП — эффективно.
    gdp_per_capita_usd: float = 8556.0
    # Вес тяжести года жизни с симптомами FMF (доля потерянного года здоровья, DALY).
    # Опубликованных значений для FMF нет — допущение: 0,1 (лёгкое течение на колхицине) ... 0,3.
    disability_weights: tuple = (0.1, 0.2, 0.3)
