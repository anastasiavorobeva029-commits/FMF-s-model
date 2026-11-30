"""
Верификация и валидация модели FMF (на армянских параметрах).

Схема проверки имитационной модели (Sargent, 2013; для агентных моделей —
протокол ODD и документирование TRACE, Grimm et al.):

  1. Верификация — код делает то, что задумано:
       * отрицательный контроль: без мутаций MEFV нет ни больных, ни носителей;
       * наследование: закон Харди–Вайнберга, частоты аллелей не дрейфуют систематически;
       * демография: рождения и смерти идут по официальным коэффициентам.
     (Совпадение сценариев до 2010 г., воспроизводимость при одном сиде и здоровье
      детей после ПГТ проверяются в tests/test_verification.py.)
  2. Калибровка — какие показатели подгонялись и по каким данным (таблица).
  3. Валидация — сравнение с данными, по которым модель НЕ подгонялась:
       возраст начала болезни у армянских пациентов (Kriegshäuser et al., 2018).

Запуск (таблицы для диплома -> thesis/verification/):
    python verification.py                 # 50 000 агентов, 5 прогонов
    python verification.py 20000 3         # быстрее
"""
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy import stats
from tqdm import tqdm

from GenerationSimulation import GenerationSimulation
from ModelParams import ModelParams
from run_optimized import choose_workers, run_light_simulation, seed_for_run

THESIS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(THESIS_ROOT, 'verification')

END_YEAR = 2025                     # лёгкие прогоны 1950–2024
REPORT_YEARS = [1950, 1970, 1990, 2010, 2024]
CHECK_YEAR = 2024
COHORT_YEAR = 2016                  # когорта Kriegshäuser et al.: пациенты 2005–2016 гг.
MUTATIONS = ['M694V', 'V726A', 'M680I', 'R761H']

KRIEGSHAUSER_2018 = ('Kriegshäuser G. et al. Clinical and genetic heterogeneity in a large cohort of '
                     'Armenian patients with late-onset FMF. Genet Med. 2018;20(12):1583–1588. '
                     'doi:10.1038/gim.2018.46')

SETUPS = {
    'mefv_free': 'Без мутаций MEFV (отрицательный контроль)',
    'armenia': 'Армения (параметры модели)',
}

# Валидация по возрасту начала болезни: (показатель, значение в статье, допустимый диапазон, пояснение)
ONSET_CHECKS = [
    # В статье возраст начала — по анамнезу. При позднем обращении ранние лёгкие эпизоды
    # могут не учитываться, и начало сдвигается на более поздний возраст, поэтому 3,4% —
    # ВЕРХНЯЯ граница истинной доли позднего начала. Модель должна быть не выше её.
    ('onset_ge40_pct', 3.40, (0.0, 3.40),
     'Начало в 40 лет и позже, % пациентов',
     '354 из 10 370 (табл. 4); по анамнезу — верхняя граница'),
    ('mean_onset_lt40', 11.86, (8.9, 14.8),
     'Средний возраст начала при начале до 40 лет, лет', '11,86 ± 9,66 (табл. 4)'),
    ('m694v_homo_onset_ge40_pct', 1.04, (0.0, 3.0),
     'Начало в 40+ среди гомозигот M694V, %', '12 из 1 153 (табл. 3)'),
]

# Чем является каждый показатель для модели: подгонялся (калибровка) или нет (валидация)
CALIBRATION_VS_VALIDATION = [
    ('Превалентность FMF, 0–49 лет, 2024', '0,51%', 'эпидемиологическая оценка',
     'калибровка', 'onset_prob'),
    ('Доли генотипов среди больных (гетерозиготы / компаунд / гомозиготы M694V)',
     '25,3 / 58,3 / 11,1%', 'Kriegshäuser et al., 2018, табл. 1', 'калибровка', 'onset_prob'),
    ('Состоящие на учёте, % населения, 2012–2024', '0,175 → 0,246%', 'регистр МЗ РА (Registered_total)',
     'калибровка', 'diagnosis_slope, diagnosis_intercept, diagnosis_incidental_prob'),
    ('Резистентность к колхицину среди диагностированных', '~5%', 'клиники Армении',
     'калибровка', 'resistance_prob_by_genotype'),
    ('Рождения и смерти на 1 000 населения', 'по годам', 'официальная статистика',
     'входные данные', 'нормировка каждый год'),
    ('Впервые выявленные за год, % населения', 'по годам', 'регистр МЗ РА (Total first time)',
     'валидация', '—'),
    ('Возраст начала болезни (доля 40+, средний возраст начала)', '3,4%; 11,9 года',
     'Kriegshäuser et al., 2018, табл. 3–4', 'валидация', '—'),
]

GENOTYPE_LABELS = {
    'M694V_homozygous': 'гомозиготы M694V',
    'compound_heterozygous': 'компаунд-гетерозиготы',
    'other_homozygous': 'другие гомозиготы',
    'heterozygous': 'гетерозиготы (одна мутация)',
}


# ---------------------------------------------------------------------------
# Параметры и прогоны
# ---------------------------------------------------------------------------
def setup_params(setup: str, population_size: int) -> ModelParams:
    """Сценарий 1 (статус-кво); для отрицательного контроля все аллели — N."""
    params = ModelParams.scenario_1()
    params.name = setup
    params.initial_population_size = population_size
    if setup == 'mefv_free':
        params.allele_frequencies = {'N': 1.0, **{m: 0.0 for m in MUTATIONS}}
    return params


def run_setup(setup: str, run_id: int, population_size: int, data: tuple) -> list:
    """Лёгкая статистика за каждый год 1950–2024."""
    rows = run_light_simulation(run_id, setup_params(setup, population_size), data, END_YEAR)
    for row in rows:
        row['setup'] = setup
    return rows


def run_cohort_snapshot(run_id: int, population_size: int, data: tuple, year: int = COHORT_YEAR) -> dict:
    """
    Аналог когорты Kriegshäuser et al.: живые диагностированные пациенты в году year.
    Возвращает распределение возраста начала болезни и доли генотипов.
    """
    seed = seed_for_run(run_id)
    random.seed(seed)
    np.random.seed(seed)
    birth_df, death_df, tfr_df, age_df, fert_df = data
    sim = GenerationSimulation(
        params=setup_params('armenia', population_size),
        birth_rate_df=birth_df, death_rate_df=death_df, fertility_rate_df=tfr_df,
        age_structure_df=age_df, fertility_factors_df=fert_df, keep_dead_agents=False)
    sim.run_simulation_with_calibration(run_id=run_id, fast_test=True, end_year=year + 1)

    patients = [a for a in sim.living.values() if a.is_diagnosed and a.age_of_onset is not None]
    onset = np.array([a.age_of_onset for a in patients])
    m694v = np.array([a.age_of_onset for a in patients if a.mutation_type == 'M694V_homozygous'])
    result = {
        'run_id': run_id,
        'patients': len(patients),
        'mean_age': float(np.mean([a.age for a in patients])),
        'onset_lt10_pct': float(np.mean(onset < 10) * 100),
        'onset_lt20_pct': float(np.mean(onset < 20) * 100),
        'onset_ge40_pct': float(np.mean(onset >= 40) * 100),
        'mean_onset_lt40': float(onset[onset < 40].mean()),
        'sd_onset_lt40': float(onset[onset < 40].std(ddof=1)),
        'm694v_homo_onset_ge40_pct': float(np.mean(m694v >= 40) * 100) if len(m694v) else np.nan,
    }
    for g in GENOTYPE_LABELS:
        result[f'share_{g}_pct'] = sum(a.mutation_type == g for a in patients) / len(patients) * 100
    return result


def load_data() -> tuple:
    from contextlib import redirect_stdout
    from FMFmodel import load_demographic_data
    with open(os.devnull, 'w', encoding='utf-8') as devnull, redirect_stdout(devnull):
        return load_demographic_data(THESIS_ROOT)


def run_all(population_size: int, num_runs: int) -> tuple:
    """Лёгкие прогоны (обе постановки) и снимки когорты — параллельно. Прогон k = сид k."""
    data = load_data()
    workers = choose_workers(num_runs * 3, population_size)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        light = [ex.submit(run_setup, s, r, population_size, data) for s in SETUPS for r in range(num_runs)]
        cohort = [ex.submit(run_cohort_snapshot, r, population_size, data) for r in range(num_runs)]
        for _ in tqdm(as_completed(light + cohort), total=len(light) + len(cohort),
                      desc='Прогоны верификации', unit='прогон', ncols=90):
            pass
        rows = [row for f in light for row in f.result()]
        snapshots = [f.result() for f in cohort]
    return add_derived_metrics(pd.DataFrame(rows), data), pd.DataFrame(snapshots)


def add_derived_metrics(df: pd.DataFrame, data: tuple) -> pd.DataFrame:
    """Суммарная частота мутантных аллелей, ожидание Харди–Вайнберга, рождаемость и смертность модели."""
    df = df.sort_values(['setup', 'run_id', 'year']).copy()
    df['mutant_allele_freq'] = sum(df[f'allele_freq_{m}'] for m in MUTATIONS)
    df['n_two_mutations'] = df['genetic_sick']
    df['hw_expected_two_mutations'] = df['total_population'] * df['mutant_allele_freq'] ** 2
    df['hw_expected_M694V_homozygous'] = df['total_population'] * df['allele_freq_M694V'] ** 2

    grouped = df.groupby(['setup', 'run_id'])
    births = grouped['total_births_cumulative'].diff()
    deaths = grouped['total_deaths_cumulative'].diff()
    prev_pop = grouped['total_population'].shift()
    avg_pop = (prev_pop + df['total_population']) / 2
    df['model_birth_rate'] = births / avg_pop * 1000
    df['model_death_rate'] = deaths / avg_pop * 1000
    birth_df, death_df = data[0], data[1]
    df['official_birth_rate'] = df['year'].map(birth_df.iloc[:, 0])
    df['official_death_rate'] = df['year'].map(death_df.iloc[:, 0])
    return df


# ---------------------------------------------------------------------------
# Сводка: среднее и 95% ДИ по прогонам
# ---------------------------------------------------------------------------
def mean_ci(values) -> tuple:
    """Среднее и полуширина 95% ДИ (t-распределение по прогонам)."""
    v = pd.Series(values).dropna().astype(float)
    if len(v) == 0:
        return np.nan, np.nan
    if len(v) == 1:
        return float(v.iloc[0]), np.nan
    half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return float(v.mean()), float(half)


def at_year(df: pd.DataFrame, setup: str, year: int = CHECK_YEAR) -> pd.DataFrame:
    return df[(df['setup'] == setup) & (df['year'] == year)]


def demography_errors(df: pd.DataFrame, setup: str = 'armenia') -> tuple:
    """Средняя относительная ошибка рождаемости и смертности модели, 1951–2024, %."""
    sel = df[(df['setup'] == setup) & (df['year'] > 1950)]
    birth = (sel['model_birth_rate'] / sel['official_birth_rate'] - 1).abs().mean() * 100
    death = (sel['model_death_rate'] / sel['official_death_rate'] - 1).abs().mean() * 100
    return float(birth), float(death)


def allele_drift_tolerance(q: float) -> float:
    """Допустимое относительное изменение частоты за 75 лет: у редких аллелей дрейф заметнее."""
    return 0.10 if q > 0.01 else 0.30


def fmt(x, digits=3) -> str:
    """Число с запятой — для русских таблиц."""
    if pd.isna(x):
        return '—'
    return f'{x:.{digits}f}'.replace('.', ',')


def verification_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add(check, model, expected, ok, note=''):
        rows.append({'Проверка': check, 'Модель': model, 'Ожидание': expected,
                     'Выполнено': 'да' if ok else 'нет', 'Пояснение': note})

    free = df[df['setup'] == 'mefv_free']
    add('Отрицательный контроль: больные за 1950–2024', str(int(free['symptomatic'].sum())), '0',
        free['symptomatic'].sum() == 0, 'все основатели N/N')
    add('Отрицательный контроль: носители за 1950–2024', str(int(free['carriers'].sum())), '0',
        free['carriers'].sum() == 0)

    arm = at_year(df, 'armenia')
    for obs, exp, label in [('n_M694V_homozygous', 'hw_expected_M694V_homozygous', 'гомозиготы M694V'),
                            ('n_two_mutations', 'hw_expected_two_mutations', 'две мутации (M/M)')]:
        o, e = arm[obs].sum(), arm[exp].sum()
        add(f'Харди–Вайнберг, {CHECK_YEAR}: {label}', f'{o:.0f}', f'{e:.0f} (N·q²)',
            abs(o / e - 1) < 0.15, f'отклонение {fmt((o / e - 1) * 100, 1)}%')

    start = at_year(df, 'armenia', 1950)
    for m in MUTATIONS:
        q0, q1 = start[f'allele_freq_{m}'].mean(), arm[f'allele_freq_{m}'].mean()
        tolerance = allele_drift_tolerance(q0)
        add(f'Частота аллеля {m}: 1950 → {CHECK_YEAR}', f'{fmt(q0, 4)} → {fmt(q1, 4)}',
            f'сдвиг < {tolerance:.0%}', abs(q1 / q0 - 1) < tolerance,
            f'изменение {fmt((q1 / q0 - 1) * 100, 1)}%' +
            ('; редкий аллель — случайный дрейф больше' if q0 < 0.01 else ''))

    birth_err, death_err = demography_errors(df)
    add('Рождаемость модели vs официальная, 1951–2024', f'ошибка {fmt(birth_err, 1)}%', '< 5%',
        birth_err < 5, 'средняя абсолютная относительная ошибка по годам')
    add('Смертность модели vs официальная, 1951–2024', f'ошибка {fmt(death_err, 1)}%', '< 5%',
        death_err < 5)
    return pd.DataFrame(rows)


def onset_table(cohort: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric, published, (low, high), label, where in ONSET_CHECKS:
        mean, half = mean_ci(cohort[metric])
        rows.append({'Показатель': label, 'Модель': f'{fmt(mean, 2)} (±{fmt(half, 2)})',
                     'Kriegshäuser et al., 2018': f'{fmt(published, 2)} — {where}',
                     'Допустимо': f'{fmt(low, 1)}–{fmt(high, 1)}',
                     'Соответствует': 'да' if low <= mean <= high else 'нет'})
    info = [('onset_lt10_pct', 'Начало до 10 лет, %', '≈60 (обзорная оценка во введении, Tamir et al., 1999)'),
            ('onset_lt20_pct', 'Начало до 20 лет, %', '≈90 (там же)'),
            ('mean_age', 'Средний возраст пациентов, лет', '27,91 ± 15,98 (пациенты центра, 2005–2016)'),
            ('patients', 'Пациентов в снимке модели (на прогон)', '10 370')]
    for metric, label, ref in info:
        mean, half = mean_ci(cohort[metric])
        rows.append({'Показатель': label, 'Модель': f'{fmt(mean, 1)} (±{fmt(half, 1)})',
                     'Kriegshäuser et al., 2018': ref, 'Допустимо': '—', 'Соответствует': 'справочно'})
    for g, label in GENOTYPE_LABELS.items():
        mean, half = mean_ci(cohort[f'share_{g}_pct'])
        ref = {'heterozygous': '25,33', 'compound_heterozygous': '58,26',
               'M694V_homozygous': '11,12', 'other_homozygous': '5,13'}[g]
        rows.append({'Показатель': f'Доля: {label}, %', 'Модель': f'{fmt(mean, 1)} (±{fmt(half, 1)})',
                     'Kriegshäuser et al., 2018': f'{ref} (табл. 1)', 'Допустимо': '—',
                     'Соответствует': 'калибровка'})
    return pd.DataFrame(rows)


def calibration_table() -> pd.DataFrame:
    return pd.DataFrame(CALIBRATION_VS_VALIDATION,
                        columns=['Показатель', 'Значение в данных', 'Источник', 'Роль', 'Подбираемые параметры'])


def results_by_year_table(df: pd.DataFrame, years=REPORT_YEARS) -> pd.DataFrame:
    """Показатели по годам, среднее (±95% ДИ)."""
    metrics = {'total_population': ('Численность населения', 0),
               'symptomatic': ('Больные с симптомами', 0),
               'prevalence_all_ages_pct': ('Превалентность, все возрасты, %', 3),
               'prevalence_total_pct': ('Превалентность, 0–49 лет, %', 3),
               'mutant_allele_freq': ('Суммарная частота мутантных аллелей', 4),
               'genetic_sick_pct': ('Две мутации (M/M), %', 3)}
    rows = []
    for setup, setup_label in SETUPS.items():
        for year in years:
            sel = at_year(df, setup, year)
            row = {'Постановка': setup_label, 'Год': year}
            for m, (label, digits) in metrics.items():
                mean, half = mean_ci(sel[m])
                row[label] = f'{fmt(mean, digits)} (±{fmt(half, digits)})'
            rows.append(row)
    return pd.DataFrame(rows)


def save_tables(df: pd.DataFrame, cohort: pd.DataFrame, output_dir: str = OUTPUT_DIR) -> dict:
    os.makedirs(output_dir, exist_ok=True)
    tables = {
        'table_verification': verification_table(df),
        'table_onset_validation': onset_table(cohort),
        'table_calibration_vs_validation': calibration_table(),
        'table_results_by_year': results_by_year_table(df),
    }
    for name, table in tables.items():
        # utf-8-sig и ';' — чтобы русский Excel открыл файл без перекодировки
        table.to_csv(os.path.join(output_dir, f'{name}.csv'), index=False, sep=';', encoding='utf-8-sig')
    with pd.ExcelWriter(os.path.join(output_dir, 'verification_tables.xlsx')) as writer:
        for name, table in tables.items():
            table.to_excel(writer, sheet_name=name.replace('table_', '')[:31], index=False)
    df.to_csv(os.path.join(output_dir, 'verification_raw_runs.csv'), index=False)
    cohort.to_csv(os.path.join(output_dir, 'cohort_snapshots.csv'), index=False)
    return tables


if __name__ == '__main__':
    size = int(sys.argv[1]) if len(sys.argv) > 1 else 50_000
    runs = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    print(f'Верификация: {runs} прогонов × {size:,} агентов, 1950–{END_YEAR - 1}'.replace(',', ' '))
    results, cohort_df = run_all(size, runs)
    out = save_tables(results, cohort_df)
    pd.set_option('display.width', 220, 'display.max_columns', 20, 'display.max_colwidth', 70)
    for key in ('table_verification', 'table_onset_validation'):
        print('\n' + out[key].to_string(index=False))
    print(f'\nТаблицы сохранены в {OUTPUT_DIR}')
