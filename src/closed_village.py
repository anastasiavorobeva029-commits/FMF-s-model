"""
Закрытая деревня: никто не приезжает и не уезжает. Исчезнут ли со временем болезнь и носительство?

Отдельная упрощённая модель, а не прогон основной: основная рассчитана на 1950–2124 гг. и следует
демографии Армении, а здесь нужны тысячи лет. Из ModelParams взяты частоты мутаций у армян, вероятности
появления симптомов, возрастной профиль смертности, правила брака и рождений.

Допущения: число жителей постоянно (каждый год рождается столько, сколько умерло); браки случайные,
кроме братьев и сестёр; нет новых мутаций, скрининга и ПГТ. Каждая деревня считается до тех пор, пока
мутации не исчезнут, не останутся у всех (исчез нормальный аллель) или не пройдёт max_years.

«Больные» — люди с симптомами. Как и в основной модели, изредка заболевают и носители одной мутации,
поэтому окончательно болезнь уходит только вместе с носительством.

Запуск:
    python closed_village.py          # все варианты из VillageParams (test_params.py)
    python closed_village.py 20       # пробный: 20 деревень на вариант, папка closed_village_test
    python closed_village.py size     # наоборот: какого размера деревня, чтобы к сроку не осталось больных
    python closed_village.py plot     # таблица и рисунок по сохранённым прогонам
Результаты: thesis/closed_village/
"""
import os
import random
import sys
from bisect import bisect_right
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import accumulate

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from tqdm import tqdm

import plot_style as ps
from Agent import Agent
from ModelParams import ModelParams
from test_params import THESIS_ROOT, VillageParams

NEVER = 10 ** 9


class Person:
    __slots__ = ('birth', 'male', 'a', 'b', 'onset', 'partner', 'children', 'last_birth', 'father', 'mother', 'alive',
                 'serial')


def cumulative(hazards):
    """Вероятность, что событие уже случилось к возрасту 1, 2, 3, ... при годовых вероятностях hazards."""
    return list(1 - np.cumprod(1 - np.asarray(hazards)))


def death_cdf(p: ModelParams, life_expectancy: float):
    """Профиль смертности основной модели, уровень подобран под среднюю продолжительность жизни."""
    ages = range(1, p.max_age_limit + 1)
    weights = np.array([Agent.death_age_weight(p, a, p.max_age_limit) for a in ages])
    low, high = 0.0, 0.1
    for _ in range(60):
        base = (low + high) / 2
        survival = np.cumprod(1 - np.minimum(1, base * weights))
        if 1 + survival.sum() > life_expectancy:
            low = base
        else:
            high = base
    return cumulative(np.minimum(1, base * weights))


def onset_cdfs(p: ModelParams) -> dict:
    modifier = np.array([1.0 if a < p.onset_age_young_max else
                         p.onset_mult_middle if a < p.onset_age_middle_max else p.onset_mult_late
                         for a in range(1, p.max_age_limit + 1)])
    return {kind: cumulative(prob * modifier) for kind, prob in p.onset_prob.items()}


def genotype_kind(a: str, b: str):
    if a == 'N' and b == 'N':
        return None
    if a == 'N' or b == 'N':
        return 'heterozygous'
    if a != b:
        return 'compound_heterozygous'
    return 'M694V_homozygous' if a == 'M694V' else 'other_homozygous'


def fertility_by_age() -> list:
    table = pd.read_csv(os.path.join(THESIS_ROOT, 'age_fertility_dist_fixed.csv'), sep=';', decimal=',')
    result = [0.0] * 101
    for row in table.itertuples():
        for age in range(int(row.min_age), int(row.max_age) + 1):
            result[age] = float(row.fertility_rate)
    return result


def run_village(task):
    """Одна деревня. Возвращает (итог, записи каждые record_every лет)."""
    size, fertility_loss, seed, vp = task
    rng = random.Random(seed)
    rnd = rng.random
    p = ModelParams.scenario_1()
    deaths, onsets, fertility = death_cdf(p, vp.life_expectancy), onset_cdfs(p), fertility_by_age()
    survival = [1.0] + [1 - x for x in deaths]
    alleles, freqs = list(p.allele_frequencies), list(p.allele_frequencies.values())
    fmin, fmax = p.female_reproductive_age_min, p.female_reproductive_age_max
    mmin, mmax = p.male_partner_age_min, p.male_partner_age_max
    penalty = [p.children_penalty.get(k, p.children_penalty_more) for k in range(60)]

    living, dying, falling_ill = {}, defaultdict(list), defaultdict(list)
    carriers = two = ill = serial = 0

    def add(year, birth, a, b, father=None, mother=None):
        nonlocal carriers, two, ill, serial
        person = Person()
        serial += 1
        person.serial = serial
        person.birth, person.male, person.a, person.b = birth, rnd() < 0.5, a, b
        person.partner, person.children, person.last_birth, person.alive = None, 0, -100, True
        person.father, person.mother = father, mother
        age = year - birth
        # возраст смерти — при условии, что человек дожил до нынешнего возраста
        reached = deaths[age - 1] if age else 0.0
        death_age = bisect_right(deaths, reached + (1 - reached) * rnd()) + 1
        dying[birth + max(death_age, age + 1)].append(person)
        kind = genotype_kind(a, b)
        person.onset = NEVER
        if kind:
            cdf = onsets[kind]
            onset_age = bisect_right(cdf, rnd()) + 1
            if onset_age <= len(cdf):
                person.onset = birth + onset_age
                if person.onset <= year:
                    ill += 1
                else:
                    falling_ill[person.onset].append(person)
            if kind == 'heterozygous':
                carriers += 1
            else:
                two += 1
        living[serial] = person

    for _ in range(size):
        age = rng.choices(range(len(survival)), weights=survival)[0]
        a, b = rng.choices(alleles, weights=freqs, k=2)
        add(0, -age, a, b)

    records, last_ill, first_healthy, year, owed = [], 0, None, 0, 0
    start = (carriers, two, ill)
    while True:
        if ill:
            last_ill = year
        elif first_healthy is None:
            first_healthy = year
        if year % vp.record_every == 0:
            records.append((size, fertility_loss, seed, year, carriers, two, ill))
        lost, fixed = carriers + two == 0, two == len(living)
        if lost or fixed or year >= vp.max_years or not living:
            break
        year += 1

        for person in dying.pop(year, ()):
            person.alive = False
            del living[person.serial]
            owed += 1
            if person.partner is not None:
                person.partner.partner = None
            mutations = (person.a != 'N') + (person.b != 'N')
            carriers -= mutations == 1
            two -= mutations == 2
            ill -= person.onset < year
        ill += sum(person.alive for person in falling_ill.pop(year, ()))

        men, women, mothers, weights = [], [], [], []
        for person in living.values():
            age = year - person.birth
            if person.male:
                if person.partner is None and mmin <= age <= mmax:
                    men.append(person)
            elif fmin <= age <= fmax:
                if person.partner is None:
                    women.append(person)
                elif year - person.last_birth >= p.birth_cooldown and not (
                        person.onset <= year and rnd() < fertility_loss):
                    mothers.append(person)
                    weights.append(fertility[age] * penalty[person.children])

        rng.shuffle(men)
        for man in men:
            if not women:
                break
            chance = p.partnership_prob_base - (year - man.birth - p.partnership_prob_ref_age) * p.partnership_prob_age_slope
            if rnd() > max(p.partnership_prob_min, chance):
                continue
            for i in rng.sample(range(len(women)), min(p.partner_search_attempts, len(women))):
                woman = women[i]
                if (man.father is not None and man.father == woman.father) or \
                        (man.mother is not None and man.mother == woman.mother):
                    continue
                man.partner, woman.partner, woman.children = woman, man, 0
                women[i] = women[-1]
                women.pop()
                break

        # рождается столько, сколько умерло; если матерей не хватило — недостающие родятся позже
        cum = list(accumulate(weights))
        born = set()
        for _ in range(3 * owed if cum and cum[-1] > 0 else 0):
            if not owed:
                break
            i = bisect_right(cum, rnd() * cum[-1])
            if i >= len(mothers) or i in born:
                continue
            born.add(i)
            mother = mothers[i]
            father = mother.partner
            add(year, year, father.a if rnd() < 0.5 else father.b, mother.a if rnd() < 0.5 else mother.b,
                father.serial, mother.serial)
            mother.children += 1
            mother.last_birth = year
            owed -= 1

    outcome = 'вымерла' if not living else 'мутации исчезли' if lost else 'мутации у всех' if fixed else 'не дождались'
    return {'size': size, 'fertility_loss': fertility_loss, 'seed': seed, 'outcome': outcome, 'end_year': year,
            'last_ill_year': last_ill, 'first_year_without_ill': first_healthy,
            'start_carriers': start[0], 'start_two_mutations': start[1], 'start_ill': start[2]}, records


def run_all(vp: VillageParams):
    tasks = [(size, loss, seed, vp) for size, loss in vp.variants for seed in range(vp.villages)]
    tasks.sort(key=lambda t: -t[0])          # сначала самые долгие
    outcomes, records = [], []
    workers = max(1, min(6, (os.cpu_count() or 2) - 2))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(run_village, t) for t in tasks]
        for f in tqdm(as_completed(futures), total=len(futures), desc='Деревни', unit='деревня', ncols=90):
            outcome, rows = f.result()
            outcomes.append(outcome)
            records += rows
    columns = ['size', 'fertility_loss', 'seed', 'year', 'carriers', 'two_mutations', 'ill']
    keys = ['size', 'fertility_loss', 'seed']
    return (pd.DataFrame(outcomes).sort_values(keys),
            pd.DataFrame(records, columns=columns).sort_values(keys + ['year']))


def summary_table(outcomes: pd.DataFrame, vp: VillageParams) -> pd.DataFrame:
    rows = []
    for size, loss in vp.variants:
        d = outcomes[(outcomes['size'] == size) & (outcomes['fertility_loss'] == loss)]
        gone = d[d['outcome'] == 'мутации исчезли']
        row = {'Жителей': size, 'Снижение рождаемости у больных женщин, %': round(loss * 100), 'Деревень': len(d),
               'Первый год без больных (медиана)': d['first_year_without_ill'].median(),
               'Последний больной, год (медиана, где мутации исчезли)': gone['last_ill_year'].median(),
               'Последний носитель, год (медиана, где мутации исчезли)': gone['end_year'].median()}
        for year in vp.checkpoints:
            if year <= vp.max_years:
                row[f'Нет носителей через {year} лет, %'] = round((gone['end_year'] <= year).mean() * len(gone) / len(d) * 100, 1) \
                    if len(gone) else 0.0
        for name in ('мутации у всех', 'не дождались', 'вымерла'):
            row[f'{name[0].upper()}{name[1:]}, %'] = round((d['outcome'] == name).mean() * 100, 1)
        rows.append(row)
    return pd.DataFrame(rows)


def plot(outcomes: pd.DataFrame, records: pd.DataFrame, vp: VillageParams):
    """Слева — доля носителей в нескольких деревнях по 1000 жителей, справа — доля деревень без носителей."""
    ps.apply_style()
    fig, (left, right) = ps.plt.subplots(1, 2, figsize=(ps.TEXT_WIDTH, 3.6))
    size, loss = vp.variants[0]
    d = records[(records['size'] == size) & (records['fertility_loss'] == loss)]
    for i, (seed, ls) in enumerate(zip(range(4), ['-', (0, (6, 3)), (0, (1, 1.5)), '-'])):
        v = d[d['seed'] == seed]
        left.plot(v['year'] / 1000, v['carriers'] / size * 100, color=ps.INK if i < 3 else ps.MUTED, ls=ls, lw=1.1)
    left.set_ylabel('Носители, % жителей')
    left.set_title(f'4 деревни по {size} жителей')
    handles = []
    styles = {1000: '-', 300: (0, (6, 3)), 100: (0, (1, 1.5))}
    years = np.arange(0, vp.max_years + 1, 100)
    for size, loss in vp.variants:
        if loss:
            continue
        v = outcomes[(outcomes['size'] == size) & (outcomes['fertility_loss'] == loss)]
        end = v.loc[v['outcome'] == 'мутации исчезли', 'end_year'].to_numpy()
        right.plot(years / 1000, [(end <= y).sum() / len(v) * 100 for y in years], color=ps.INK, ls=styles.get(size, '-'), lw=1.5)
        handles.append(Line2D([0], [0], color=ps.INK, ls=styles.get(size, '-'), lw=1.5, label=f'{size} жителей'))
    right.set_ylabel('Деревни без носителей, %')
    right.set_title('Исчезновение носительства')
    right.set_ylim(0, 100)
    for ax in (left, right):
        ax.set_xlim(0, vp.max_years / 1000)
        ax.set_xlabel('Время, тыс. лет')
    left.set_ylim(0, None)
    right.legend(handles=handles, loc='lower right', frameon=False)
    ps.save(fig, os.path.join(vp.output_dir, 'closed_village.png'))


def size_table(outcomes: pd.DataFrame, vp: VillageParams) -> pd.DataFrame:
    """Доля деревень, где к сроку больных нет и больше никогда не будет (вымершие не считаются успехом)."""
    rows = []
    for size, d in outcomes.groupby('size'):
        gone = d['outcome'] == 'мутации исчезли'
        row = {'Жителей': size, 'Деревень': len(d)}
        row.update({f'Нет больных через {t} лет, %': round((gone & (d['last_ill_year'] < t)).mean() * 100, 1) for t in vp.horizons})
        row['Вымерла, %'] = round((d['outcome'] == 'вымерла').mean() * 100, 1)
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    params = VillageParams()
    mode = sys.argv[1] if len(sys.argv) > 1 else ''
    if mode == 'size':
        params.variants = tuple((size, 0.0) for size in params.sizes)
        params.villages = 400
        os.makedirs(params.output_dir, exist_ok=True)
        outcomes, _ = run_all(params)
        outcomes.to_csv(os.path.join(params.output_dir, 'village_size_outcomes.csv'), index=False)
        table = size_table(outcomes, params)
        table.to_csv(os.path.join(params.output_dir, 'village_size.csv'), index=False, sep=';', encoding='utf-8-sig')
        print(table.to_string(index=False))
        sys.exit()
    if mode.isdigit():
        params.villages = int(mode)
        params.output_dir += '_test'         # пробный запуск не затирает основные результаты
    os.makedirs(params.output_dir, exist_ok=True)
    files = [os.path.join(params.output_dir, name) for name in ('village_outcomes.csv', 'village_records.csv')]
    if mode == 'plot':
        outcomes, records = (pd.read_csv(f) for f in files)
    else:
        outcomes, records = run_all(params)
        outcomes.to_csv(files[0], index=False)
        records.to_csv(files[1], index=False)
    table = summary_table(outcomes, params)
    table.to_csv(os.path.join(params.output_dir, 'closed_village.csv'), index=False, sep=';', encoding='utf-8-sig')
    print(table.T.to_string(header=False))
    plot(outcomes, records, params)
    print(f'Сохранено в {params.output_dir}')
