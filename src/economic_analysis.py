"""
Экономическая оценка программы скрининга пар и ПГТ (сценарии 2 и 3 против сценария 1).

Вопрос: сколько стоит программа и сколько стоит один предотвращённый случай FMF?
Новых прогонов не делает: читает прогоны сценариев в масштабе 1:1
(scenario_N/monte_carlo_all_runs.csv), числа — для всего населения Армении.

Затраты программы (перспектива системы здравоохранения, цены 2025 г., драмы РА):
  * тесты на мутации MEFV: тестируются оба партнёра пары, которой предложен скрининг.
    Модель хранит только долю прошедших скрининг среди живущих, поэтому число пар оценивается
    по рождениям: каждой паре скрининг предлагается один раз, при первом рождении после 2010 г.,
    и число пар ≈ рождения года / суммарный коэффициент рождаемости;
        тестов в год ≈ 2 × охват × рождения / СКР;
  * циклы ЭКО с ПГТ-М. В модели успех цикла — параметр сценария (0,5 и 0,85), в реальности
    живорождением заканчивается 20–40% циклов, поэтому число циклов считается от числа
    рождений после ПГТ:  циклы = рождения после ПГТ / доля циклов с живорождением.

Результаты (парно по сиду, разность со сценарием 1, прогон k с прогоном k):
  * предотвращённые рождения с генотипом M/M (prevented_births_total);
  * годы жизни с симптомами FMF, которых удалось избежать: Σ по годам (больные всех возрастов
    в сценарии 1 − в сценарии N);
  * консультирование выявленных пар высокого риска;
  * изменение числа лет лечения: Σ (диагностированные в сценарии N − в сценарии 1). Скрининг
    выявляет и самих больных, поэтому в сценариях 2–3 лечится больше людей, особенно в первые
    десятилетия.

Затраты и результаты дисконтируются к 2010 г. (3% в год; проверка — 0% и 5%).
Показатели:
  * стоимость одного предотвращённого рождения с генотипом M/M;
  * стоимость одного года жизни без симптомов FMF = затраты / годы без симптомов.
    Это и есть «точка безубыточности»: программа окупилась бы только предотвращённым лечением,
    если бы год лечения одного больного стоил не меньше этой суммы.

Цены и допущения — EconomicParams в test_params.py (нижнее, базовое и верхнее значения).

Запуск (из папки src):
    python economic_analysis.py
Результаты: thesis/economic_analysis/
"""
import os
import sys

import numpy as np
import pandas as pd

from ModelParams import ModelParams
from test_params import EconomicParams

LEVELS = ('нижняя', 'базовая', 'верхняя')   # оценка затрат: дешёвые цены и успешные циклы ... дорогие и неуспешные


def cycle_price(e: EconomicParams, i: int) -> float:
    """Стоимость одного цикла ЭКО с ПГТ-М, AMD (вариант цен i: 0 — нижний, 1 — базовый, 2 — верхний)."""
    n = e.embryos_biopsied[i]
    return e.ivf_price + e.ivf_drugs_price + e.pgt_m_setup_price[i] + n * e.per_embryo_price[i]


def load_runs(e: EconomicParams, scenario: str) -> pd.DataFrame:
    cols = ['run_id', 'year', 'total_births_cumulative', 'pgt_births', 'prevented_births_total',
            'affected_all_ages', 'diagnosed_all_ages', 'pgt_eligible_but_declined', 'carrier_frequency_pct',
            'true_prevalence_genetic']
    df = pd.read_csv(os.path.join(e.runs_root, scenario, 'monte_carlo_all_runs.csv'), usecols=cols)
    df = df.sort_values(['run_id', 'year'])
    for c in ('total_births_cumulative', 'pgt_births', 'prevented_births_total', 'pgt_eligible_but_declined'):
        df[c + '_year'] = df.groupby('run_id')[c].diff().fillna(0)
    return df.set_index(['run_id', 'year'])


def load_tfr(e: EconomicParams) -> pd.Series:
    tfr = pd.read_csv(os.path.join(e.runs_root, 'fertility_rate_full_1950_2125.csv'), sep=';')
    return tfr.set_index('Year')['Predicted_fertility_rate']


def scenario_flows(e: EconomicParams, base: pd.DataFrame, sc: pd.DataFrame, tfr: pd.Series,
                   coverage: float, uptake: float) -> pd.DataFrame:
    """Годовые потоки для каждого прогона: тесты, рождения после ПГТ, результаты."""
    years = range(e.start_year, e.end_year + 1)
    idx = [(r, y) for r in sorted(sc.index.get_level_values(0).unique()) for y in years]
    s, b = sc.loc[idx], base.loc[idx]
    out = pd.DataFrame(index=s.index)
    year = out.index.get_level_values('year')
    couples = coverage * s['total_births_cumulative_year'].values / tfr.reindex(year).values
    out['tests'] = 2 * couples
    # Последовательное тестирование: второй партнёр тестируется, только если первый — носитель
    carrier_share = (s['carrier_frequency_pct'].values + s['true_prevalence_genetic'].values) / 100
    out['tests_sequential'] = couples * (1 + carrier_share)
    # Выявленные пары высокого риска (каждой — консультация): модель хранит только отказавшихся от ПГТ,
    # согласившихся — отказавшиеся × согласие / (1 − согласие)
    out['identified_couples'] = s['pgt_eligible_but_declined_year'].values / (1 - uptake)
    out['pgt_births'] = s['pgt_births_year'].values
    out['prevented_mm'] = s['prevented_births_total_year'].values
    out['patient_years_averted'] = b['affected_all_ages'].values - s['affected_all_ages'].values
    out['extra_treatment_years'] = s['diagnosed_all_ages'].values - b['diagnosed_all_ages'].values
    return out


def summarize(e: EconomicParams, flows: pd.DataFrame, rate: float, i: int) -> pd.DataFrame:
    """Итог по каждому прогону: суммы с дисконтированием и стоимость результата (вариант цен i)."""
    year = flows.index.get_level_values('year')
    disc = (1.0 + float(rate)) ** -np.asarray(year - e.start_year, dtype=float)
    cycles = flows['pgt_births'] / e.live_birth_per_cycle[i]
    test_cost = flows['tests'] * e.test_price[i]
    pgt_cost = cycles * cycle_price(e, i)
    treat_cost = flows['extra_treatment_years'] * e.treatment_per_year[i]
    counsel_cost = flows['identified_couples'] * e.counselling_price[i]
    test_seq_cost = flows['tests_sequential'] * e.test_price[i]
    f = pd.DataFrame({
        'counsel_cost': counsel_cost, 'test_seq_cost': test_seq_cost,
        'identified_couples': flows['identified_couples'], 'tests_sequential': flows['tests_sequential'],
        'tests': flows['tests'], 'cycles': cycles, 'pgt_births': flows['pgt_births'],
        'prevented_mm': flows['prevented_mm'], 'patient_years_averted': flows['patient_years_averted'],
        'extra_treatment_years': flows['extra_treatment_years'],
        'test_cost': test_cost, 'pgt_cost': pgt_cost, 'treatment_cost_change': treat_cost,
    })
    d = f.mul(disc, axis=0)
    runs = pd.DataFrame({
        'tests': f['tests'].groupby(level=0).sum(),
        'cycles': f['cycles'].groupby(level=0).sum(),
        'pgt_births': f['pgt_births'].groupby(level=0).sum(),
        'prevented_mm': f['prevented_mm'].groupby(level=0).sum(),
        'patient_years_averted': f['patient_years_averted'].groupby(level=0).sum(),
        'identified_couples': f['identified_couples'].groupby(level=0).sum(),
        'tests_sequential': f['tests_sequential'].groupby(level=0).sum(),
        'cost_counsel_pv': d['counsel_cost'].groupby(level=0).sum(),
        'cost_test_seq_pv': d['test_seq_cost'].groupby(level=0).sum(),
        'cost_test_pv': d['test_cost'].groupby(level=0).sum(),
        'cost_pgt_pv': d['pgt_cost'].groupby(level=0).sum(),
        'treatment_cost_change_pv': d['treatment_cost_change'].groupby(level=0).sum(),
        'prevented_mm_pv': d['prevented_mm'].groupby(level=0).sum(),
        'patient_years_averted_pv': d['patient_years_averted'].groupby(level=0).sum(),
    })
    runs['cost_programme_pv'] = runs['cost_test_pv'] + runs['cost_counsel_pv'] + runs['cost_pgt_pv']
    runs['counsel_share_pct'] = runs['cost_counsel_pv'] / runs['cost_programme_pv'] * 100
    # Адресные варианты (тот же эффект, другие затраты):
    #   последовательное тестирование партнёров;
    #   затраты государства, если ЭКО с ПГТ оплачивает пара: тесты (последовательно) + консультирование
    runs['cost_sequential_pv'] = runs['cost_test_seq_pv'] + runs['cost_counsel_pv'] + runs['cost_pgt_pv']
    runs['cost_state_pv'] = runs['cost_test_seq_pv'] + runs['cost_counsel_pv']
    runs['test_share_pct'] = runs['cost_test_pv'] / runs['cost_programme_pv'] * 100
    runs['cost_per_prevented_mm'] = runs['cost_programme_pv'] / runs['prevented_mm_pv']
    runs['cost_per_patient_year'] = runs['cost_programme_pv'] / runs['patient_years_averted_pv']
    return runs


def describe(runs: pd.DataFrame) -> dict:
    """Среднее, минимум и максимум по прогонам. Стоимость результата — отношение средних
    (затраты / результат по ансамблю): среднее отношений неустойчиво, когда результат прогона
    близок к нулю (сценарий 2). Размах отношения — только если результат положителен во всех прогонах."""
    out = {f'{c}_{stat}': getattr(runs[c], stat)() for c in runs.columns for stat in ('mean', 'min', 'max')}
    for ratio, num, den in (('cost_per_prevented_mm', 'cost_programme_pv', 'prevented_mm_pv'),
                            ('cost_per_patient_year', 'cost_programme_pv', 'patient_years_averted_pv'),
                            ('sequential_per_prevented_mm', 'cost_sequential_pv', 'prevented_mm_pv'),
                            ('sequential_per_patient_year', 'cost_sequential_pv', 'patient_years_averted_pv'),
                            ('state_per_prevented_mm', 'cost_state_pv', 'prevented_mm_pv'),
                            ('state_per_patient_year', 'cost_state_pv', 'patient_years_averted_pv')):
        mean_den = runs[den].mean()
        out[f'{ratio}_mean'] = runs[num].mean() / mean_den if mean_den > 0 else np.nan
        if (runs[den] <= 0).any():
            out[f'{ratio}_min'] = out[f'{ratio}_max'] = np.nan
    return out


def main():
    e = EconomicParams()
    if len(sys.argv) > 1:
        e.runs_root = os.path.abspath(sys.argv[1])
    os.makedirs(e.output_dir, exist_ok=True)
    tfr = load_tfr(e)
    base = load_runs(e, e.baseline)
    coverage = {'scenario_2': ModelParams.scenario_2().screening_coverage,
                'scenario_3': ModelParams.scenario_3().screening_coverage}
    uptake = {'scenario_2': ModelParams.scenario_2().pgt_uptake, 'scenario_3': ModelParams.scenario_3().pgt_uptake}

    rows = []
    for sc_name in e.scenarios:
        flows = scenario_flows(e, base, load_runs(e, sc_name), tfr, coverage[sc_name], uptake[sc_name])
        for rate in (e.discount_rate,) + e.discount_rates_check:
            for i, level in enumerate(LEVELS):
                if rate != e.discount_rate and i != 1:
                    continue  # другие ставки — только при базовых ценах
                runs = summarize(e, flows, rate, i)
                rows.append({'scenario': sc_name, 'discount_rate': rate, 'cost_level': level,
                             'cycle_price_amd': cycle_price(e, i), 'test_price_amd': e.test_price[i],
                             'live_birth_per_cycle': e.live_birth_per_cycle[i],
                             'treatment_per_year_amd': e.treatment_per_year[i],
                             'n_runs': len(runs), **describe(runs)})
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(e.output_dir, 'economic_summary.csv'), index=False, sep=';', decimal=',',
               encoding='utf-8-sig')

    # Краткая таблица для текста: базовая ставка, три уровня затрат
    bn, mln_usd = 1e9, 1e6 * e.usd_rate
    lines = [f'Экономическая оценка (прогоны 1:1, дисконтирование {e.discount_rate:.0%} к {e.start_year} г., '
             f'1 USD = {e.usd_rate:.0f} AMD)', '']
    for _, r in res.iterrows():
        tag = f"{r['scenario']}, ставка {r['discount_rate']:.0%}, затраты: {r['cost_level']}"
        lines += [
            tag,
            f"  цикл ЭКО+ПГТ-М {r['cycle_price_amd'] / 1e6:.2f} млн AMD; живорождение на цикл "
            f"{r['live_birth_per_cycle']:.0%}; тест {r['test_price_amd']:,.0f} AMD".replace(',', ' '),
            f"  тестов (чел.) {r['tests_mean']:,.0f}; циклов {r['cycles_mean']:,.0f}; рождений после ПГТ "
            f"{r['pgt_births_mean']:,.0f}".replace(',', ' '),
            f"  предотвращено рождений M/M {r['prevented_mm_mean']:,.0f}; лет с симптомами избежано "
            f"{r['patient_years_averted_mean']:,.0f}".replace(',', ' '),
            f"  затраты программы (PV) {r['cost_programme_pv_mean'] / bn:.1f} млрд AMD "
            f"({r['cost_programme_pv_mean'] / mln_usd:.0f} млн USD), из них тесты {r['test_share_pct_mean']:.0f}%",
            f"  на 1 предотвращённое рождение M/M: {r['cost_per_prevented_mm_mean'] / 1e6:.1f} млн AMD "
            f"({r['cost_per_prevented_mm_min'] / 1e6:.1f}–{r['cost_per_prevented_mm_max'] / 1e6:.1f}) "
            f"= {r['cost_per_prevented_mm_mean'] / e.usd_rate / 1e3:.0f} тыс. USD",
            f"  на 1 год без симптомов: {r['cost_per_patient_year_mean'] / 1e6:.2f} млн AMD "
            f"({r['cost_per_patient_year_mean'] / e.usd_rate:,.0f} USD); "
            f"лечение колхицином в год {r['treatment_per_year_amd']:,.0f} AMD".replace(',', ' '),
            f"  изменение затрат на лечение (PV) {r['treatment_cost_change_pv_mean'] / bn:+.2f} млрд AMD",
            f"  консультирование: пар {r['identified_couples_mean']:,.0f}, доля затрат "
            f"{r['counsel_share_pct_mean']:.2f}%".replace(',', ' '),
            f"  последовательное тестирование: тестов {r['tests_sequential_mean']:,.0f}; на 1 случай "
            f"{r['sequential_per_prevented_mm_mean'] / 1e6:.1f} млн AMD; на 1 год без симптомов "
            f"{r['sequential_per_patient_year_mean'] / 1e6:.2f} млн AMD".replace(',', ' '),
            f"  затраты государства (ПГТ платит пара): {r['cost_state_pv_mean'] / bn:.1f} млрд AMD; на 1 случай "
            f"{r['state_per_prevented_mm_mean'] / 1e6:.1f} млн AMD; на 1 год без симптомов "
            f"{r['state_per_patient_year_mean'] / 1e6:.2f} млн AMD",
            '  на 1 DALY (вес тяжести ' + ', '.join(f'{w:g}' for w in e.disability_weights) + '), в ВВП на душу: '
            + '; '.join(f"полная {r['cost_per_patient_year_mean'] / w / e.usd_rate / e.gdp_per_capita_usd:.1f}, "
                        f"посл. {r['sequential_per_patient_year_mean'] / w / e.usd_rate / e.gdp_per_capita_usd:.1f}, "
                        f"гос. {r['state_per_patient_year_mean'] / w / e.usd_rate / e.gdp_per_capita_usd:.1f}"
                        for w in e.disability_weights),
            '']
    report = '\n'.join(lines)
    with open(os.path.join(e.output_dir, 'economic_report.txt'), 'w', encoding='utf-8') as fh:
        fh.write(report)
    print(report)


if __name__ == '__main__':
    main()
