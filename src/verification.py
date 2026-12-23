"""
Верификация и валидация модели FMF (на армянских параметрах).

Схема проверки имитационной модели (Sargent, 2013; для агентных моделей —
протокол ODD и документирование TRACE, Grimm et al.):

  1. Верификация — код делает то, что задумано:
       * отрицательный контроль: без мутаций MEFV нет ни больных, ни носителей;
       * наследование: расщепление по Менделю в каждом типе пар (N/M × N/M -> 1:2:1),
         закон Харди–Вайнберга, частоты аллелей не дрейфуют систематически;
       * демография: рождения и смерти идут по официальным коэффициентам.
     (Совпадение сценариев до 2010 г., воспроизводимость при одном сиде и здоровье
      детей после ПГТ проверяются в tests/test_verification.py.)
  2. Калибровка — какие показатели подгонялись и по каким данным (таблица).
  3. Валидация — сравнение с данными, по которым модель НЕ подгонялась:
       возраст начала болезни у армянских пациентов (Kriegshäuser et al., 2018);
       возрастной состав пациентов регистра МЗ РА (0–14 / 15–17 / 18+), 2012–2024.

Настройки (масштаб, годы, пороги, данные статей) — VerificationParams в test_params.py.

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
from run_optimized import choose_workers, seed_for_run
from test_params import VerificationParams


# ---------------------------------------------------------------------------
# Параметры и прогоны
# ---------------------------------------------------------------------------
def setup_params(setup: str, vp: VerificationParams) -> ModelParams:
    """Сценарий 1 (статус-кво); для отрицательного контроля все аллели — N."""
    params = ModelParams.scenario_1()
    params.name = setup
    params.initial_population_size = vp.population
    if setup == 'mefv_free':
        params.allele_frequencies = {'N': 1.0, **{m: 0.0 for m in vp.mutations}}
    return params


def run_setup(setup: str, run_id: int, vp: VerificationParams, data: tuple) -> list:
    """
    Лёгкая статистика за каждый год 1950–2024 (то же, что run_light_simulation, с тем же сидом).
    В строку последнего года добавляются счётчики Менделя: естественные рождения за весь прогон
    по типу пары родителей и генотипу ребёнка.
    """
    seed = seed_for_run(run_id)
    random.seed(seed)
    np.random.seed(seed)
    birth_df, death_df, tfr_df, age_df, fert_df = data
    params = setup_params(setup, vp)
    sim = GenerationSimulation(
        params=params,
        birth_rate_df=birth_df, death_rate_df=death_df, fertility_rate_df=tfr_df,
        age_structure_df=age_df, fertility_factors_df=fert_df, keep_dead_agents=False)
    rows = sim.run_simulation_with_calibration(run_id=run_id, fast_test=True, end_year=vp.end_year)
    for row in rows:
        row['scenario'] = params.name
        row['seed'] = seed
        row['setup'] = setup
    combos = sim.inheritance_stats.combo_children_genotypes
    for cross, _, _ in vp.mendel_crosses:
        for status in MENDEL_STATUSES:
            rows[-1][f'mendel_{cross}_{status}'] = combos.get(cross, {}).get(status, 0)
    return rows


MENDEL_STATUSES = ('healthy', 'carrier', 'affected')      # дети N/N, N/M, M/M


def run_cohort_snapshot(run_id: int, vp: VerificationParams, data: tuple) -> dict:
    """
    Аналог когорты Kriegshäuser et al.: живые диагностированные пациенты в году vp.cohort_year.
    Возвращает распределение возраста начала болезни и доли генотипов.
    """
    seed = seed_for_run(run_id)
    random.seed(seed)
    np.random.seed(seed)
    birth_df, death_df, tfr_df, age_df, fert_df = data
    sim = GenerationSimulation(
        params=setup_params('armenia', vp),
        birth_rate_df=birth_df, death_rate_df=death_df, fertility_rate_df=tfr_df,
        age_structure_df=age_df, fertility_factors_df=fert_df, keep_dead_agents=False)
    sim.run_simulation_with_calibration(run_id=run_id, fast_test=True, end_year=vp.cohort_year + 1)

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
    for g in vp.genotype_labels:
        result[f'share_{g}_pct'] = sum(a.mutation_type == g for a in patients) / len(patients) * 100
    return result


def load_data() -> tuple:
    """Демографические данные (рождаемость, смертность, СКР, возрастная структура 1950 г.)."""
    from contextlib import redirect_stdout
    from FMFmodel import load_demographic_data
    with open(os.devnull, 'w', encoding='utf-8') as devnull, redirect_stdout(devnull):
        return load_demographic_data()


def run_all(vp: VerificationParams) -> tuple:
    """Лёгкие прогоны (обе постановки) и снимки когорты — параллельно. Прогон k = сид k."""
    data = load_data()
    workers = choose_workers(vp.runs * 3, vp.population)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        light = [ex.submit(run_setup, s, r, vp, data) for s in vp.setups for r in range(vp.runs)]
        cohort = [ex.submit(run_cohort_snapshot, r, vp, data) for r in range(vp.runs)]
        for _ in tqdm(as_completed(light + cohort), total=len(light) + len(cohort),
                      desc='Прогоны верификации', unit='прогон', ncols=90):
            pass
        rows = [row for f in light for row in f.result()]
        snapshots = [f.result() for f in cohort]
    return add_derived_metrics(pd.DataFrame(rows), data, vp), pd.DataFrame(snapshots)


def add_derived_metrics(df: pd.DataFrame, data: tuple, vp: VerificationParams) -> pd.DataFrame:
    """Суммарная частота мутантных аллелей, ожидание Харди–Вайнберга, рождаемость и смертность модели."""
    df = df.sort_values(['setup', 'run_id', 'year']).copy()
    df['mutant_allele_freq'] = sum(df[f'allele_freq_{m}'] for m in vp.mutations)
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


def at_year(df: pd.DataFrame, setup: str, year: int) -> pd.DataFrame:
    return df[(df['setup'] == setup) & (df['year'] == year)]


def demography_errors(df: pd.DataFrame, vp: VerificationParams, setup: str = 'armenia') -> tuple:
    """Средняя относительная ошибка рождаемости и смертности модели (кроме первого года), %."""
    sel = df[(df['setup'] == setup) & (df['year'] > vp.start_year)]
    birth = (sel['model_birth_rate'] / sel['official_birth_rate'] - 1).abs().mean() * 100
    death = (sel['model_death_rate'] / sel['official_death_rate'] - 1).abs().mean() * 100
    return float(birth), float(death)


def allele_drift_tolerance(q: float, vp: VerificationParams) -> float:
    """Допустимое относительное изменение частоты за 75 лет: у редких аллелей дрейф заметнее."""
    return vp.allele_drift_tolerance if q > vp.rare_allele_freq else vp.rare_allele_drift_tolerance


def fmt(x, digits=3) -> str:
    """Число с запятой — для русских таблиц."""
    if pd.isna(x):
        return '—'
    return f'{x:.{digits}f}'.replace('.', ',')


def verification_table(df: pd.DataFrame, vp: VerificationParams) -> pd.DataFrame:
    rows = []
    period = f'{vp.start_year}–{vp.check_year}'

    def add(check, model, expected, ok, note=''):
        rows.append({'Проверка': check, 'Модель': model, 'Ожидание': expected,
                     'Выполнено': 'да' if ok else 'нет', 'Пояснение': note})

    free = df[df['setup'] == 'mefv_free']
    add(f'Отрицательный контроль: больные за {period}', str(int(free['symptomatic'].sum())), '0',
        free['symptomatic'].sum() == 0, 'все основатели N/N')
    add(f'Отрицательный контроль: носители за {period}', str(int(free['carriers'].sum())), '0',
        free['carriers'].sum() == 0)

    arm = at_year(df, 'armenia', vp.check_year)
    for obs, exp, label in [('n_M694V_homozygous', 'hw_expected_M694V_homozygous', 'гомозиготы M694V'),
                            ('n_two_mutations', 'hw_expected_two_mutations', 'две мутации (M/M)')]:
        o, e = arm[obs].sum(), arm[exp].sum()
        add(f'Харди–Вайнберг, {vp.check_year}: {label}', f'{o:.0f}', f'{e:.0f} (N·q²)',
            abs(o / e - 1) < vp.hw_tolerance, f'отклонение {fmt((o / e - 1) * 100, 1)}%')

    start = at_year(df, 'armenia', vp.start_year)
    for m in vp.mutations:
        q0, q1 = start[f'allele_freq_{m}'].mean(), arm[f'allele_freq_{m}'].mean()
        tolerance = allele_drift_tolerance(q0, vp)
        add(f'Частота аллеля {m}: {vp.start_year} → {vp.check_year}', f'{fmt(q0, 4)} → {fmt(q1, 4)}',
            f'сдвиг < {tolerance:.0%}', abs(q1 / q0 - 1) < tolerance,
            f'изменение {fmt((q1 / q0 - 1) * 100, 1)}%' +
            ('; редкий аллель — случайный дрейф больше' if q0 < vp.rare_allele_freq else ''))

    checks = mendel_check(df, vp)
    for c in checks:
        if c['cross'] == 'carrier_carrier':
            add(f'Мендель, рождения {vp.start_year}–{vp.check_year}: дети пар {c["label"]}',
                shares_str(c['observed']), shares_str(c['expected']), c['ok'],
                f'N/N / N/M / M/M; {c["n"]} детей; p = {fmt(c["p"], 3)}')
    bad = [c['label'] for c in checks if not c['ok']]
    add('Мендель: все 6 типов пар', f'{sum(c["ok"] for c in checks)} из {len(checks)}', '6 из 6',
        not bad, 'невозможных генотипов 0' if not bad else 'не выполнено: ' + ', '.join(bad))

    birth_err, death_err = demography_errors(df, vp)
    limit = vp.demography_tolerance_pct
    years = f'{vp.start_year + 1}–{vp.check_year}'
    add(f'Рождаемость модели vs официальная, {years}', f'ошибка {fmt(birth_err, 1)}%', f'< {limit:g}%',
        birth_err < limit, 'средняя абсолютная относительная ошибка по годам')
    add(f'Смертность модели vs официальная, {years}', f'ошибка {fmt(death_err, 1)}%', f'< {limit:g}%',
        death_err < limit)
    return pd.DataFrame(rows)


def mendel_check(df: pd.DataFrame, vp: VerificationParams) -> list:
    """
    Расщепление по Менделю по типам пар: естественные рождения 1950–check_year,
    постановка «Армения», сумма по прогонам. Для каждого типа пары:
    число детей, наблюдаемые доли N/N, N/M, M/M, теоретические доли, число детей
    «невозможных» генотипов (теория 0) и p хи-квадрата по возможным генотипам.
    """
    last = at_year(df, 'armenia', vp.check_year)
    checks = []
    for cross, label, expected in vp.mendel_crosses:
        counts = np.array([last[f'mendel_{cross}_{s}'].sum() for s in MENDEL_STATUSES], dtype=float)
        n = counts.sum()
        exp = np.array(expected)
        impossible = int(counts[exp == 0].sum())
        possible = exp > 0
        if n > 0 and possible.sum() > 1:
            p = float(stats.chisquare(counts[possible], exp[possible] * n).pvalue)
        else:
            p = np.nan            # один возможный генотип — проверяется только отсутствие остальных
        ok = impossible == 0 and (np.isnan(p) or p >= vp.mendel_alpha)   # n = 0 — нет данных, не ошибка
        checks.append({'cross': cross, 'label': label, 'n': int(n),
                       'observed': counts / n if n else counts, 'expected': exp,
                       'impossible': impossible, 'p': p, 'ok': ok})
    return checks


def shares_str(shares) -> str:
    return ' / '.join(f'{fmt(x * 100, 1)}%' for x in shares)


def mendel_table(df: pd.DataFrame, vp: VerificationParams) -> pd.DataFrame:
    rows = [{'Тип пары': c['label'], 'Детей (сумма по прогонам)': c['n'],
             'N/N / N/M / M/M, модель': shares_str(c['observed']),
             'N/N / N/M / M/M, Мендель': shares_str(c['expected']),
             'Детей невозможных генотипов': c['impossible'],
             'p (хи-квадрат)': '—' if np.isnan(c['p']) else fmt(c['p'], 3),
             'Выполнено': 'да' if c['ok'] else 'нет'}
            for c in mendel_check(df, vp)]
    return pd.DataFrame(rows)


def registry_age_table(df: pd.DataFrame, vp: VerificationParams) -> pd.DataFrame:
    """
    Возрастной состав пациентов: модель против регистра МЗ РА.
    Доли групп считаются по сумме за годы registry_years (в модели — в каждом прогоне,
    затем среднее и 95% ДИ по прогонам). Доли не зависят от общего уровня учёта,
    а по возрастам модель не подбиралась, поэтому это независимая проверка.
    """
    first, last = vp.registry_years
    registry = pd.read_csv(vp.registry_file, encoding='utf-8-sig')
    registry = registry[registry['years'].between(first, last)]
    model = df[(df['setup'] == 'armenia') & df['year'].between(first, last)]
    by_run = model.groupby('run_id').sum(numeric_only=True)

    rows = []
    for (metric, metric_label), columns in vp.registry_age_columns.items():
        model_total = sum(by_run[f'{metric}_{g}'] for g in columns)
        registry_total = sum(registry[c].sum() for c in columns.values())
        for group, column in columns.items():
            mean, half = mean_ci(by_run[f'{metric}_{group}'] / model_total * 100)
            real = registry[column].sum() / registry_total * 100
            rows.append({'Показатель': metric_label, 'Возраст': vp.registry_age_labels[group],
                         'Модель, %': f'{fmt(mean, 1)} (±{fmt(half, 1)})',
                         f'Регистр МЗ РА {first}–{last}, %': fmt(real, 1),
                         'Разница, п. п.': fmt(mean - real, 1)})
    return pd.DataFrame(rows)


def onset_table(cohort: pd.DataFrame, vp: VerificationParams) -> pd.DataFrame:
    rows = []
    for metric, published, (low, high), label, where in vp.onset_checks:
        mean, half = mean_ci(cohort[metric])
        rows.append({'Показатель': label, 'Модель': f'{fmt(mean, 2)} (±{fmt(half, 2)})',
                     'Kriegshäuser et al., 2018': f'{fmt(published, 2)} — {where}',
                     'Допустимо': f'{fmt(low, 1)}–{fmt(high, 1)}',
                     'Соответствует': 'да' if low <= mean <= high else 'нет'})
    for metric, label, ref in vp.onset_reference:
        mean, half = mean_ci(cohort[metric])
        rows.append({'Показатель': label, 'Модель': f'{fmt(mean, 1)} (±{fmt(half, 1)})',
                     'Kriegshäuser et al., 2018': ref, 'Допустимо': '—', 'Соответствует': 'справочно'})
    for g, label in vp.genotype_labels.items():
        mean, half = mean_ci(cohort[f'share_{g}_pct'])
        rows.append({'Показатель': f'Доля: {label}, %', 'Модель': f'{fmt(mean, 1)} (±{fmt(half, 1)})',
                     'Kriegshäuser et al., 2018': f'{fmt(vp.genotype_shares[g], 2)} (табл. 1)', 'Допустимо': '—',
                     'Соответствует': 'калибровка'})
    return pd.DataFrame(rows)


def calibration_table(vp: VerificationParams) -> pd.DataFrame:
    return pd.DataFrame(vp.calibration_vs_validation,
                        columns=['Показатель', 'Значение в данных', 'Источник', 'Роль', 'Подбираемые параметры'])


def results_by_year_table(df: pd.DataFrame, vp: VerificationParams) -> pd.DataFrame:
    """Показатели по годам, среднее (±95% ДИ)."""
    metrics = {'total_population': ('Численность населения', 0),
               'symptomatic': ('Больные с симптомами', 0),
               'prevalence_all_ages_pct': ('Превалентность, все возрасты, %', 3),
               'prevalence_total_pct': ('Превалентность, 0–49 лет, %', 3),
               'mutant_allele_freq': ('Суммарная частота мутантных аллелей', 4),
               'genetic_sick_pct': ('Две мутации (M/M), %', 3)}
    rows = []
    for setup, setup_label in vp.setups.items():
        for year in vp.report_years:
            sel = at_year(df, setup, year)
            row = {'Постановка': setup_label, 'Год': year}
            for m, (label, digits) in metrics.items():
                mean, half = mean_ci(sel[m])
                row[label] = f'{fmt(mean, digits)} (±{fmt(half, digits)})'
            rows.append(row)
    return pd.DataFrame(rows)


def save_tables(df: pd.DataFrame, cohort: pd.DataFrame, vp: VerificationParams) -> dict:
    os.makedirs(vp.output_dir, exist_ok=True)
    tables = {
        'table_verification': verification_table(df, vp),
        'table_mendel': mendel_table(df, vp),
        'table_onset_validation': onset_table(cohort, vp),
        'table_registry_age': registry_age_table(df, vp),
        'table_calibration_vs_validation': calibration_table(vp),
        'table_results_by_year': results_by_year_table(df, vp),
    }
    for name, table in tables.items():
        # utf-8-sig и ';' — чтобы русский Excel открыл файл без перекодировки
        table.to_csv(os.path.join(vp.output_dir, f'{name}.csv'), index=False, sep=';', encoding='utf-8-sig')
    with pd.ExcelWriter(os.path.join(vp.output_dir, 'verification_tables.xlsx')) as writer:
        for name, table in tables.items():
            table.to_excel(writer, sheet_name=name.replace('table_', '')[:31], index=False)
    df.to_csv(os.path.join(vp.output_dir, 'verification_raw_runs.csv'), index=False)
    cohort.to_csv(os.path.join(vp.output_dir, 'cohort_snapshots.csv'), index=False)
    return tables


if __name__ == '__main__':
    params = VerificationParams()
    if len(sys.argv) > 1:
        params.population = int(sys.argv[1])
    if len(sys.argv) > 2:
        params.runs = int(sys.argv[2])
    print(f'Верификация: {params.runs} прогонов × {params.population:,} агентов, '
          f'{params.start_year}–{params.end_year - 1}'.replace(',', ' '))
    results, cohort_df = run_all(params)
    out = save_tables(results, cohort_df, params)
    pd.set_option('display.width', 220, 'display.max_columns', 20, 'display.max_colwidth', 70)
    for key in ('table_verification', 'table_mendel', 'table_onset_validation', 'table_registry_age'):
        print('\n' + out[key].to_string(index=False))
    print(f'\nТаблицы сохранены в {params.output_dir}')
