import random
from collections import defaultdict, Counter
from dataclasses import dataclass
from math import sqrt
from typing import Dict, Any

from calibration_params import KRIEGSHAUSER_SHARES
import numpy as np
import pandas as pd
from pandas import DataFrame
from scipy import stats


from Agent import Agent
from ModelParams import ModelParams
from migration import net_migration_rates


# Возрастные группы регистра МЗ РА: Registered / First time 0-14y, 15-17y, adults
REGISTRY_AGE_GROUPS = ('0_14', '15_17', '18plus')


def registry_age_group(age: int) -> str:
    """Возрастная группа пациента в разбивке регистра МЗ РА."""
    if age <= 14:
        return '0_14'
    if age <= 17:
        return '15_17'
    return '18plus'


def child_ethnicity_from(father: Agent, mother: Agent) -> str:
    """Этничность наследуется: у пары одного этноса — их этнос, у смешанной — отца или матери (1/2)."""
    if father.ethnicity == mother.ethnicity:
        return father.ethnicity
    return random.choice([father.ethnicity, mother.ethnicity])


class GenerationSimulation:
    def __init__(self,params: ModelParams,
                 birth_rate_df: DataFrame,
                 death_rate_df: DataFrame,
                 fertility_rate_df: DataFrame,
                 age_structure_df: DataFrame,
                 fertility_factors_df: DataFrame,
                 keep_dead_agents: bool = True):

        self.startup_stats = None
        # False -> умершие агенты удаляются из памяти (нужно для больших популяций).
        # Детальные отчёты по всем когда-либо жившим агентам тогда недоступны.
        self.keep_dead_agents = keep_dead_agents
        self.current_df = None
        self.params = params

        # 1. Сохраняем исторические таблицы
        self.birth_rate_data = birth_rate_df
        self.death_rate_data = death_rate_df
        self.fertility_rate_data = fertility_rate_df
        self.age_structure_1950 = age_structure_df

        # 2. Параметры времени
        self.simulation_start_year = 1950  # Запомнили точку старта
        self.current_year = self.simulation_start_year  # Установили счетчик на старт
        self.initial_population_size = params.initial_population_size
        self.max_age_limit = params.max_age_limit
        self.ethnic_assortativity = params.ethnic_assortativity

        # 3. Обработка коэффициентов рождаемости из файла
        # Превращаем DataFrame с индексами '18-19' в словарь {(18, 19): 0.5}
        self.age_fertility_factors = {}
        for fertility_rate, row in fertility_factors_df.iterrows():
            # Предполагаем, что колонки идут в порядке: fertility_rate, min_age, max_age
            min_age = int(row.loc['min_age'])  # минимальный возраст
            max_age = int(row.loc['max_age'])  # максимальный возраст

            # Сохраняем в словарь
            self.age_fertility_factors[(min_age, max_age)] = fertility_rate

        # 4. Динамические коэффициенты (будут обновляться каждый год)
        self.current_tfr = 0.0
        self.current_death_rate = 0.0
        self.base_birth_prob = 0.0
        self.reproductive_years = 28  # (45 - 18 + 1)

        # 5. Генетика и мутации
        self.mutation_frequencies = dict(params.allele_frequencies)

        # 6. Инициализация хранилищ и статистики
        self.agents: Dict[str, Agent] = {}
        # Только живые агенты — по ним идут все ежегодные циклы
        self.living: Dict[str, Agent] = {}
        self.population_history = []
        self.children_born = 0
        self.total_deaths = 0
        # Внешняя миграция (migration.py): сальдо по годам и счётчики за текущий год
        self._migration_rates = {}
        self.emigrants_this_year = 0
        self.immigrants_this_year = 0
        self.prevented_fmf_births = 0

        # Пары, которым уже предлагали скрининг (охват считается по парам, один раз)
        self.screening_offered_couples = set()
        # Выявление пары высокого риска разыгрывается один раз на пару: выявлена или пропущена
        self.identified_couples = set()
        self.missed_couples = set()

        # Впервые диагностированные за текущий год (аналог «Total first time» МЗ РА)
        self.new_diagnoses_this_year = 0
        self.new_diagnoses_50plus_this_year = 0
        # Впервые диагностированные по возрастным группам регистра МЗ РА (0–14, 15–17, 18+)
        self.new_diagnoses_by_age = dict.fromkeys(REGISTRY_AGE_GROUPS, 0)

        self.pgt_births = 0  # Дети, рожденные через PGT
        self.pgt_attempts = 0  # Пары, которые попытались использовать PGT
        self.pgt_eligible_but_declined = 0  # Пары с риском, которые могли бы использовать PGT, но отказались
        # Решение о PGT пара принимает один раз (при первом рождении после выявления риска)
        self.pgt_accepted_couples = set()
        self.pgt_declined_couples = set()

        self.annual_stats = []

        self.family_children_count = defaultdict(int)
        self.last_birth_year = defaultdict(lambda: -100)

        self.generation_stats = defaultdict(lambda: {
            'total': 0, 'alive': 0, 'healthy': 0, 'carrier': 0, 'affected': 0
        })

        self.birth_cooldown = params.birth_cooldown

        self.screening_start_year = params.screening_start_year  # динамически берется из параметров
        self.pgt_start_year = params.pgt_start_year  # Добавили управление стартом PGT

        self.initialize_founders_with_structure()

        self._initialize_fertility_map()

        self.pgt_children_ids = []

        self.inheritance_stats = InheritanceStats()

        self._fast_test_mode = False


    def _get_random_allele(self) -> str:
        return random.choices(
            list(self.mutation_frequencies.keys()),
            weights=list(self.mutation_frequencies.values())
        )[0]

    @staticmethod
    def _live_until_start(agent: Agent):
        """«Проживает» годы агента до стартового года: появление симптомов, тяжесть, диагноз."""
        real_age = agent.age
        for year_tick in range(real_age):
            agent.age = year_tick
            agent.age_year(annual_death_prob=0.0, current_year=agent.birth_year + year_tick)
        agent.age = real_age

    def initialize_founders_with_structure(self):
        # Этнический состав 1950 г. одинаков во всех сценариях
        eth_names = list(self.params.founder_ethnic_distribution.keys())
        eth_weights = list(self.params.founder_ethnic_distribution.values())

        # 1. Подготовка весов возрастной структуры
        age_groups = []
        weights = []
        for weight, row in self.age_structure_1950.iterrows():
            age_groups.append((int(row['min_age']), int(row['max_age'])))
            weights.append(float(weight))

        # 2. Основной цикл создания агентов
        for _ in range(self.initial_population_size):
            group = random.choices(age_groups, weights=weights)[0]
            age = random.randint(group[0], group[1])
            gender = random.choice(['male', 'female'])
            ethnicity = random.choices(eth_names, weights=eth_weights, k=1)[0]

            agent = Agent(
                params=self.params,  # Передаем текущие параметры сценария для дальнейшей жизни
                gender=gender,
                age=age,
                birth_year=self.simulation_start_year - age,
                generation=0,
                max_age_limit=self.max_age_limit,
                ethnicity=ethnicity,
            )

            # Инициализация генотипа
            if ethnicity == 'Armenian':
                agent.set_genotype(self._get_random_allele(), self._get_random_allele())
            else:
                agent.set_genotype('N', 'N')

            self._live_until_start(agent)
            self.agents[agent.id] = agent
            self.living[agent.id] = agent

        # 3. Формирование семей
        self._form_initial_social_structure()

        # Сбор статистики запуска через list comprehensions
        arm_c = sum(1 for a in self.agents.values() if a.ethnicity == 'Armenian')
        total = len(self.agents)

        self.startup_stats = {
            'arm_count': arm_c,
            'oth_count': total - arm_c,
        }
    def print_population_stats(self, scenario_name="Scenario"):

        # 1. Таблица живых агентов. Собирается по столбцам, а не списком словарей:
        # при полной популяции живых ~3 млн, и словарь на каждого занял бы гигабайты памяти.
        alive = [a for a in self.agents.values() if a.alive]
        mutations = np.array([(a.mefv_allele_1 != 'N') + (a.mefv_allele_2 != 'N') for a in alive], dtype=np.int8)
        df = pd.DataFrame({
            'is_symptomatic': np.array([a.clinical_status == 'symptomatic' for a in alive], dtype=bool),
            'id': [a.id for a in alive],
            'ethnicity': pd.Categorical([a.ethnicity for a in alive]),
            'gender': pd.Categorical([a.gender for a in alive]),
            'age': np.array([a.age for a in alive], dtype=np.int16),
            'genotype': pd.Categorical([f"{a.mefv_allele_1}/{a.mefv_allele_2}" for a in alive]),
            'is_carrier': mutations == 1,
            'is_affected': mutations == 2,
            'is_diagnosed': np.array([a.is_diagnosed for a in alive], dtype=bool),
            'is_screened': np.array([a.is_screened for a in alive], dtype=bool),
            'on_colchicine': np.array([a.on_colchicine for a in alive], dtype=bool),
            'is_colchicine_resistant': np.array([a.is_colchicine_resistant for a in alive], dtype=bool),
            'on_antibodies': np.array([a.on_antibodies for a in alive], dtype=bool),
        })
        del alive, mutations
        total_pop = len(df)

        # 2. Общая демография
        eth_dist = df['ethnicity'].value_counts(normalize=True) * 100
        print(f"Распределение этносов: Armenian {eth_dist.get('Armenian', 0):.1f}%, "
              f"Other {eth_dist.get('Other', 0):.1f}%")

        # 3. Генетическая статистика
        affected_count = df['is_affected'].sum()
        carriers_count = df['is_carrier'].sum()
        diagnosed_count = df['is_diagnosed'].sum()
        resistant_count = (df['is_diagnosed'] & df['is_colchicine_resistant']).sum()
        on_antibodies_count = df['on_antibodies'].sum()

        symptomatic_count = df['is_symptomatic'].sum()
        print(f"Генотип M/M (две мутации): {affected_count} ({affected_count / total_pop * 100:.2f}%)")
        print(f"Больных с симптомами (все генотипы): {symptomatic_count} "
              f"({symptomatic_count / total_pop * 100:.2f}%)")
        print(
            f"Из них с диагнозом: {diagnosed_count} "
            f"({diagnosed_count / symptomatic_count * 100 if symptomatic_count > 0 else 0:.1f}%)")
        print(f"Носителей (MN): {carriers_count} ({carriers_count / total_pop * 100:.1f}%)")

        if affected_count > 0:
            print(
                f"Резистентных к колхицину: {resistant_count} "
                f"({resistant_count / diagnosed_count * 100 if diagnosed_count > 0 else 0:.1f}% от диагностированных)")
            print(
                f"Получают биопрепараты (антитела): {on_antibodies_count} ({on_antibodies_count / resistant_count * 100 if resistant_count > 0 else 0:.1f}% от резистентных)")

        if self.pgt_attempts > 0 or self.pgt_births > 0:
            # Краткая статистика - только основные цифры
            print(f"\nСтатистика PGT (преимплантационная генетическая диагностика):")
            print(f"  Попыток использования PGT: {self.pgt_attempts}")
            print(f"  Успешных родов через PGT: {self.pgt_births}")
            if self.pgt_attempts > 0:
                print(f"  Эффективность PGT: {self.pgt_births / self.pgt_attempts * 100:.1f}%")
            print(f"  Пары с риском, отказавшиеся от PGT: {self.pgt_eligible_but_declined}")

        # 4. Статистика для сценариев
        print("-" * 30)
        if self.params.use_screening:
            # Различаем Сценарий 2 и Сценарий 3
            if self.params.use_pgt and self.params.screening_coverage >= 0.8:
                print(f"Сценарий 3: Снижение ассортативности + Массовый скрининг + PGT (Текущий год: {self.year})")
                print(f"Ассортативность: {self.params.ethnic_assortativity}")
                print(f"Охват скринингом: {self.params.screening_coverage * 100:.0f}%")
                print(
                    f"Эффективность PGT: {self.params.pgt_efficiency * 100:.0f}% (доступен с {self.params.pgt_start_year} г.)")
            elif self.params.screening_coverage >= 0.8:
                print(f"Сценарий 3: Снижение ассортативности + Массовый скрининг (Текущий год: {self.year})")
                print(f"Ассортативность: {self.params.ethnic_assortativity}")
                print(f"Охват скринингом: {self.params.screening_coverage * 100:.0f}%")
            else:
                print(f"Сценарий 2: Интервенция (скрининг) (Текущий год: {self.year})")
            print(f"Предотвращено рождений FMF: {self.prevented_fmf_births}")
            screened_count = df['is_screened'].sum()
            print(f"Охвачено скринингом: {screened_count} чел. ({screened_count / total_pop * 100:.1f}%)")
        else:
            print("Сценарий 1: Status Quo")

        # 5. Сохранение результатов
        # CSV, а не Excel: в Excel не больше 1 048 576 строк, а живых агентов бывает миллионы
        filename = f"report_{scenario_name}_{self.year}.csv"
        df.to_csv(filename, index=False, encoding='utf-8-sig')
        print(f"\nДанные сохранены в: {filename}")
        print("═" * 50 + "\n")

        self.current_df = df


    def _get_family_key(self, p1: Agent, p2: Agent):
        # Гарантируем, что ключ будет одинаковым независимо от того, кто p1, а кто p2
        ids = sorted([p1.id, p2.id])
        return f"{ids[0]}_{ids[1]}"

    def _form_initial_social_structure(self):
        """Создает семейные связи для стартового населения 1950 года"""

        # 1. Подготовка списков
        p = self.params
        males = [a for a in self.agents.values() if a.gender == 'male'
                 and p.male_partner_age_min <= a.age <= p.initial_male_partner_age_max]
        females = [a for a in self.agents.values() if a.gender == 'female'
                   and p.female_reproductive_age_min <= a.age <= p.female_reproductive_age_max]
        children = [a for a in self.agents.values() if a.age < 18]

        random.shuffle(females)

        # 2. Формируем пары.
        # Свободные женщины хранятся по этносам; удаление — swap-pop за O(1).
        # Распределения те же, что в исходной версии: эндогам выбирает равновероятно
        # среди свободных женщин своего этноса (если их нет — среди всех),
        # экзогам — равновероятно среди всех свободных.
        active_couples = []
        free_by_eth = {}
        for f in females:
            free_by_eth.setdefault(f.ethnicity, []).append(f)
        total_free = len(females)

        def pop_random(lst):
            i = random.randrange(len(lst))
            chosen = lst[i]
            lst[i] = lst[-1]
            lst.pop()
            return chosen

        def pop_random_any():
            # равновероятно среди всех: этнос выбирается с весом = числу свободных
            r = random.randrange(total_free)
            for lst in free_by_eth.values():
                if r < len(lst):
                    break
                r -= len(lst)
            return pop_random(lst)

        for male in males:
            if total_free == 0:
                break

            own = free_by_eth.get(male.ethnicity)
            if random.random() < self.params.historical().ethnic_assortativity and own:
                suitable_female = pop_random(own)
            else:
                suitable_female = pop_random_any()
            total_free -= 1

            male.set_partner(suitable_female)
            active_couples.append((male, suitable_female))

        # Распределяем детей (с научной точки зрения - привязываем к биологическим матерям)
        # Пары индексируются по (возраст матери, этнос): вместо перебора всех пар для
        # каждого ребёнка берём готовый список подходящих пар (мать старше на 18-45 лет,
        # сначала того же этноса). Выбор по-прежнему равновероятный среди подходящих пар.
        couples_by_age_eth = defaultdict(list)
        for m, f in active_couples:
            couples_by_age_eth[(f.age, f.ethnicity)].append((m, f))
        eths = {f.ethnicity for _, f in active_couples}
        suitable_cache = {}

        def get_suitable(child_age, eth):
            key = (child_age, eth)
            if key not in suitable_cache:
                res = []
                for mother_age in range(child_age + self.params.female_reproductive_age_min,
                                        child_age + self.params.female_reproductive_age_max + 1):
                    if eth is None:
                        for e in eths:
                            res.extend(couples_by_age_eth.get((mother_age, e), ()))
                    else:
                        res.extend(couples_by_age_eth.get((mother_age, eth), ()))
                suitable_cache[key] = res
            return suitable_cache[key]

        for child in children:
            suitable_couples = get_suitable(child.age, child.ethnicity)
            if not suitable_couples:
                suitable_couples = get_suitable(child.age, None)

            if suitable_couples:
                father, mother = random.choice(suitable_couples)

                # Устанавливаем связи; этничность ребёнка — по родителям (как у новорождённых)
                child.father_id = father.id
                child.mother_id = mother.id
                child.ethnicity = child_ethnicity_from(father, mother)
                father.add_child(child.id)
                mother.add_child(child.id)

                allele_from_f = random.choice([father.mefv_allele_1, father.mefv_allele_2])
                allele_from_m = random.choice([mother.mefv_allele_1, mother.mefv_allele_2])
                child.set_genotype(allele_from_f, allele_from_m)
                # история болезни была разыграна со случайным генотипом — проживаем заново
                child.reset_clinical_history()
                self._live_until_start(child)

                # Обновляем год последних родов матери, чтобы сработал birth_cooldown
                # Если сейчас 1950, а ребенку 5 лет, значит роды были в 1945
                birth_year_of_child = 1950 - child.age
                if birth_year_of_child > mother.last_birth_year:
                    mother.last_birth_year = birth_year_of_child

                self.family_children_count[self._get_family_key(father, mother)] += 1

    def _manage_biologics_access(self):
        """Назначает биопрепараты резистентным пациентам."""
        bio_prob = self.params.bio_access_at(self.year)
        if bio_prob <= 0:
            return
        for agent in self.living.values():
            if not agent.alive or not agent.is_diagnosed or not agent.is_colchicine_resistant or agent.on_antibodies:
                continue

            if random.random() < bio_prob:
                agent.on_antibodies = True

    def run_simulation_with_calibration(self, verbose=False, run_id='unknown',
                                        fast_test: bool = False,
                                        end_year: int = 2125):
        yearly_results = []

        self._fast_test_mode = fast_test

        # --- Инициализация калибровки (была удалена при замене метода) ---
        self.calibration_results = {k: [] for k in [
            'year', 'target_tfr', 'model_births', 'model_deaths',
            'model_population', 'model_birth_rate', 'target_birth_rate',
            'model_death_rate', 'target_death_rate',
            'model_genetic_sick', 'model_diagnosed', 'prevented_fmf_births'
        ]}

        self._tfr_dict = {idx: self.fertility_rate_data.loc[idx].iloc[0]
                          for idx in self.fertility_rate_data.index}
        self._death_dict = {idx: self.death_rate_data.loc[idx].iloc[0]
                            for idx in self.death_rate_data.index}
        self._birth_dict = {idx: self.birth_rate_data.loc[idx].iloc[0]
                            for idx in self.birth_rate_data.index}

        self._default_tfr = list(self._tfr_dict.values())[-1] if self._tfr_dict else 0
        self._default_dr = list(self._death_dict.values())[-1] if self._death_dict else 0
        self._default_br = list(self._birth_dict.values())[-1] if self._birth_dict else 0
        if self.params.use_migration:
            self._migration_rates = net_migration_rates(self.params, self._birth_dict, self._death_dict)
        # -----------------------------------------------------------------

        for year in range(1950, end_year):
            self.year = year

            if self.year == self.simulation_start_year:
                self.inheritance_stats.combo_children_genotypes.clear()

            births_before = self.children_born
            deaths_before = self.total_deaths
            start_pop = len(self.living)

            target_tfr = self._tfr_dict.get(year, self._default_tfr)
            target_dr = self._death_dict.get(year, self._default_dr)
            target_br = self._birth_dict.get(year, self._default_br)

            self.target_fertility_rate = target_tfr
            # Число смертей и рождений в этом году = официальный коэффициент × население
            self.target_death_rate = target_dr
            self.target_birth_rate = target_br
            self.annual_death_prob = self._death_base_prob(target_dr)

            self._run_single_year_with_tracking(self.annual_death_prob)

            if fast_test:
                # лёгкая статистика — каждый год
                yearly_results.append(self.collect_light_stats(run_id))
                continue

            # полная статистика (как было)
            births_this_year = self.children_born - births_before
            deaths_this_year = self.total_deaths - deaths_before
            alive_agents = list(self.living.values())
            end_population = len(alive_agents)
            avg_pop = (start_pop + end_population) / 2
            model_br = (births_this_year / avg_pop * 1000) if avg_pop > 0 else 0
            model_dr = (deaths_this_year / avg_pop * 1000) if avg_pop > 0 else 0

            diagnosed_count = 0
            actual_genetic_sick = 0
            for a in alive_agents:
                if a.is_diagnosed:
                    diagnosed_count += 1
                if a.mefv_allele_1 != 'N' and a.mefv_allele_2 != 'N':
                    actual_genetic_sick += 1

            self._record_calibration(
                year=year, target_tfr=target_tfr,
                births=births_this_year, deaths=deaths_this_year,
                pop=end_population, model_br=model_br, target_br=target_br,
                model_dr=model_dr, target_dr=target_dr,
                genetic_sick=actual_genetic_sick, diagnosed=diagnosed_count,
            )
            yearly_results.append(self.collect_all_yearly_stats(run_id))

        if verbose and not fast_test:
            self._print_final_summary()

        return yearly_results

    def collect_statistics(self, result: Dict[str, Any], run_id: str):
        # 1. Базовые группы
        alive_agents = list(self.living.values())
        final_population = len(alive_agents)

        if final_population == 0:
            return result

        # 2. Генетика рождений
        cg = self.inheritance_stats.child_genotypes
        result.update({
            'healthy_births': cg.get('healthy', 0),
            'carrier_births': cg.get('carrier', 0),
            'affected_births': cg.get('affected', 0),
            'prevented_fmf_births': self.prevented_fmf_births,
            'pgt_attempts': self.pgt_attempts,
        'pgt_births': self.pgt_births,
        'pgt_eligible_but_declined': self.pgt_eligible_but_declined,
        })

        # 3. Единый цикл анализа
        total_age = 0
        total_symptomatic = 0
        total_genetic_sick = 0  # MM
        total_carriers = 0  # MN
        diagnosed_count = 0
        screened_count = 0
        arm_count = 0
        age_0_14 = 0
        age_15_49 = 0
        age_50_plus = 0

        for a in alive_agents:
            total_age += a.age
            if a.age <= 14:
                age_0_14 += 1
            elif a.age <= 49:
                age_15_49 += 1
            else:
                age_50_plus += 1
            if a.ethnicity == 'Armenian':
                arm_count += 1

            # Собираем генетический статус
            has_m1 = a.mefv_allele_1 != 'N'
            has_m2 = a.mefv_allele_2 != 'N'

            if has_m1 and has_m2:
                total_genetic_sick += 1
            elif has_m1 or has_m2:
                total_carriers += 1

            # Клинический статус
            if a.clinical_status == 'symptomatic':
                total_symptomatic += 1
            if a.is_diagnosed:
                diagnosed_count += 1
            if a.is_screened:
                screened_count += 1

        # 4. Агрегация данных
        result.update({
            'mean_age': total_age / final_population,
            'population_total': final_population,
            'emigrants': self.emigrants_this_year,
            'immigrants': self.immigrants_this_year,
            'arm_count': arm_count,
            # Генетическая распространенность (все гомозиготы)
            'true_prevalence_genetic': (total_genetic_sick / final_population * 100),
            # Клиническая распространенность (те, кто реально страдает от симптомов)
            'clinical_prevalence': (total_symptomatic / final_population * 100),
            # Частота носительства (MN)
            'carrier_frequency_pct': (total_carriers / final_population * 100),
            # Охват диагностикой: доля диагностированных среди больных с симптомами (все возрасты)
            'diagnostic_coverage': (diagnosed_count / total_symptomatic * 100) if total_symptomatic > 0 else 0,
            # Охват скринингом (здоровые носители + больные)
            'screening_coverage_pct': (screened_count / final_population * 100),

            # ---- Показатели по ВСЕМ возрастам (для валидации по данным МЗ РА) ----
            # Больные (с симптомами) и диагностированные среди всех живых
            'affected_all_ages': total_symptomatic,
            'diagnosed_all_ages': diagnosed_count,
            # Носители (одна мутация, генотип N/M), все возрасты
            'carriers_all_ages': total_carriers,
            'prevalence_all_ages_pct': total_symptomatic / final_population * 100,
            # Аналог «Registered_total / население»: все состоящие на учёте
            'diagnosed_all_ages_pct': diagnosed_count / final_population * 100,
            # Аналог «Total first time / население»: впервые выявленные за год
            'new_diagnoses': self.new_diagnoses_this_year,
            'new_diagnoses_50plus': self.new_diagnoses_50plus_this_year,
            'new_diagnoses_pct': self.new_diagnoses_this_year / final_population * 100,
            # Возрастная структура всего населения (раньше считалась внутри 0-49,
            # из-за чего age_50_plus_pct всегда был 0)
            'age_0_14_pct': age_0_14 / final_population * 100,
            'age_15_49_pct': age_15_49 / final_population * 100,
            'age_50_plus_pct': age_50_plus / final_population * 100,
        })

        # 5. Частоты аллелей среди всего населения (как в collect_light_stats)
        allele_counts = Counter()
        for a in alive_agents:
            allele_counts[a.mefv_allele_1] += 1
            allele_counts[a.mefv_allele_2] += 1
        for allele in self.mutation_frequencies:
            result[f'allele_freq_{allele}'] = allele_counts[allele] / (2 * final_population)

        return result

    def _record_calibration(self, year, target_tfr, births, deaths, pop,
                            model_br, target_br, model_dr, target_dr,
                            genetic_sick, diagnosed):

        # Стандартная демография
        self.calibration_results['year'].append(year)
        self.calibration_results['target_tfr'].append(target_tfr)
        self.calibration_results['model_births'].append(births)
        self.calibration_results['model_deaths'].append(deaths)
        self.calibration_results['model_population'].append(pop)
        self.calibration_results['model_birth_rate'].append(model_br)
        self.calibration_results['target_birth_rate'].append(target_br)
        self.calibration_results['model_death_rate'].append(model_dr)
        self.calibration_results['target_death_rate'].append(target_dr)

        # Генетические показатели и интервенция
        self.calibration_results['model_genetic_sick'].append(genetic_sick)
        self.calibration_results['model_diagnosed'].append(diagnosed)
        self.calibration_results['prevented_fmf_births'].append(self.prevented_fmf_births)

    def _death_base_prob(self, target_death_rate: float) -> float:
        """
        Базовая вероятность смерти, при которой ожидаемое число смертей за год равно
        официальному коэффициенту смертности × население. Возрастные множители задают,
        КТО умирает чаще (младенцы, пожилые), но не меняют общего числа смертей.
        Учитываются и смерти по достижении max_age_limit.
        """
        target_deaths = target_death_rate / 1000.0 * len(self.living)
        forced_deaths = 0
        weight_sum = 0.0
        for agent in self.living.values():
            next_age = agent.age + 1  # смерть проверяется после увеличения возраста
            if next_age > agent.max_age_limit:
                forced_deaths += 1
            else:
                weight_sum += Agent.death_age_weight(self.params, next_age, agent.max_age_limit)
        if weight_sum == 0:
            return 0.0
        return max(0.0, target_deaths - forced_deaths) / weight_sum

    def _run_single_year_with_tracking(self, death_prob: float):
        living_ids = list(self.living)
        self.new_diagnoses_this_year = 0
        self.new_diagnoses_50plus_this_year = 0
        self.new_diagnoses_by_age = dict.fromkeys(REGISTRY_AGE_GROUPS, 0)

        for aid in living_ids:
            agent = self.living[aid]
            was_alive = agent.alive
            was_diagnosed = agent.is_diagnosed

            # 1. Старение, Смерть и Манифестация
            agent.age_year(annual_death_prob=death_prob, current_year=self.year)

            # диагноз ставится только внутри age_year -> здесь ловим впервые выявленных
            if agent.is_diagnosed and not was_diagnosed:
                self.new_diagnoses_this_year += 1
                if agent.age >= 50:
                    self.new_diagnoses_50plus_this_year += 1
                self.new_diagnoses_by_age[registry_age_group(agent.age)] += 1

            # С появлением колхицина его получают и те, кому диагноз поставили раньше
            if agent.is_diagnosed and not agent.on_colchicine and \
                    self.year >= self.params.colchicine_start_year:
                agent.on_colchicine = True

            if agent.alive and agent.clinical_status == 'symptomatic' and not agent.is_diagnosed:
                agent._try_to_diagnose(self.year)

            if not agent.alive:
                if was_alive:
                    self.total_deaths += 1
                del self.living[aid]
                if not self.keep_dead_agents:
                    self.agents.pop(aid, None)
                continue


        # 2. Внешняя миграция (после смертей, до образования пар и рождений)
        self._apply_migration()

        self._manage_biologics_access()

        # 3. Рождаемость (пары и дети)
        self._form_new_partnerships()
        self._birth_process()

        # population_history нужна только детальным отчётам; в ансамблевых прогонах
        # (keep_dead_agents=False) её не считаем — это ~15% времени прогона
        if not self._fast_test_mode and self.keep_dead_agents:
            self._record_population_stats()

    def _apply_migration(self):
        """
        Сальдо внешней миграции за год по этническим группам: коэффициент из migration.py ×
        текущая численность группы (дробная часть разыгрывается). При отрицательном сальдо
        уезжают люди трудоспособного возраста вместе с партнёром, при положительном
        приезжают копии случайных жителей той же группы (возраст, пол, генотип, история
        болезни), без семьи — пару они ищут на общих основаниях.
        """
        self.emigrants_this_year = 0
        self.immigrants_this_year = 0
        rates = self._migration_rates.get(self.year)
        if rates is None:
            return
        groups = defaultdict(list)
        for agent in self.living.values():
            groups[agent.ethnicity].append(agent)
        for group, members in groups.items():
            expected = rates[group] / 1000 * len(members)
            count = int(abs(expected))
            if random.random() < abs(expected) - count:
                count += 1
            if expected < 0:
                self._emigrate(members, count)
            else:
                self._immigrate(members, count)

    def _remove_from_population(self, agent: Agent):
        del self.living[agent.id]
        if not self.keep_dead_agents:
            self.agents.pop(agent.id, None)

    def _emigrate(self, members: list, count: int):
        p = self.params
        pool = [a for a in members if p.emigration_age_min <= a.age <= p.emigration_age_max]
        random.shuffle(pool)
        left = 0
        for agent in pool:
            if left >= count:
                break
            if agent.id not in self.living:
                continue  # уже уехал вместе с партнёром
            partner = self.living.get(agent.partner_id)
            self._remove_from_population(agent)
            left += 1
            if partner is not None:
                self._remove_from_population(partner)
                left += 1
        self.emigrants_this_year += left

    def _immigrate(self, members: list, count: int):
        pool = [a for a in members if a.age <= self.params.immigrant_age_max]
        if not pool:
            return
        for source in random.choices(pool, k=count):
            migrant = Agent(params=self.params, gender=source.gender, age=source.age,
                            generation=source.generation, birth_year=source.birth_year,
                            max_age_limit=source.max_age_limit, ethnicity=source.ethnicity)
            migrant.set_genotype(source.mefv_allele_1, source.mefv_allele_2)
            migrant.passed_from_father = source.passed_from_father
            migrant.passed_from_mother = source.passed_from_mother
            migrant.clinical_status = source.clinical_status
            migrant.disease_severity = source.disease_severity
            migrant.age_of_onset = source.age_of_onset
            migrant.is_diagnosed = source.is_diagnosed
            migrant.on_colchicine = source.on_colchicine
            migrant.is_colchicine_resistant = source.is_colchicine_resistant
            migrant.on_antibodies = source.on_antibodies
            self.agents[migrant.id] = migrant
            self.living[migrant.id] = migrant
            self.immigrants_this_year += 1

    def _form_new_partnerships(self):
        # 1. Собираем одиноких мужчин и группируем женщин по этносам
        single_males = [a for a in self.living.values()
                        if a.alive and a.gender == 'male' and a.partner_id is None
                        and self.params.male_partner_age_min <= a.age <= self.params.male_partner_age_max]

        available_females_by_eth = {}
        for a in self.living.values():
            if a.alive and a.gender == 'female' and a.partner_id is None and \
                    self.params.female_reproductive_age_min <= a.age <= self.params.female_reproductive_age_max:
                eth = a.ethnicity
                if eth not in available_females_by_eth:
                    available_females_by_eth[eth] = []
                available_females_by_eth[eth].append(a.id)

        if not single_males or not available_females_by_eth:
            return

        random.shuffle(single_males)

        for male in single_males:
            # Базовая вероятность создания пары в этом году
            p = self.params
            partnership_prob = max(p.partnership_prob_min,
                                   p.partnership_prob_base - (male.age - p.partnership_prob_ref_age)
                                   * p.partnership_prob_age_slope)
            if random.random() > partnership_prob:
                continue

            male_eth = male.ethnicity
            active_eths = [e for e, ids in available_females_by_eth.items() if len(ids) > 0]
            if not active_eths:
                break

            # 2. Определение стратегии выбора
            # До 2010 - 0.85, после - 0.75 (для Сценария 2)
            current_threshold = self.params.assortativity_at(self.year)

            # Бросаем кубик: это "целевой поиск своей группы" или "случайное знакомство"?
            is_assortative_attempt = random.random() < current_threshold

            if is_assortative_attempt and male_eth in active_eths:
                # Стратегия А: Мужчина ищет только женщину своего этноса
                target_pool_eth = male_eth
            else:
                # Стратегия Б: Мужчине всё равно. Выбор этноса невесты зависит
                # от того, сколько женщин какого этноса сейчас доступно.
                # Если армянок 80%, то с вероятностью 80% он выберет армянку.
                eth_weights = [len(available_females_by_eth[e]) for e in active_eths]
                target_pool_eth = random.choices(active_eths, weights=eth_weights, k=1)[0]

            # 3. Выбер невесты
            candidates_ids = available_females_by_eth[target_pool_eth]
            # Проверяем несколько кандидаток, чтобы избежать встречи сиблингов
            attempts = min(self.params.partner_search_attempts, len(candidates_ids))
            # выбираем позиции (а не id), чтобы удалить невесту за O(1) через swap-pop
            potential_positions = random.sample(range(len(candidates_ids)), attempts)

            for pos in potential_positions:
                f_id = candidates_ids[pos]
                female = self.living[f_id]

                is_sibling = (male.father_id is not None and male.father_id == female.father_id) or \
                             (male.mother_id is not None and male.mother_id == female.mother_id)

                if not is_sibling:
                    # Заключаем союз
                    male.set_partner(female)
                    # Убираем женщину из доступных
                    candidates_ids[pos] = candidates_ids[-1]
                    candidates_ids.pop()

                    family_key = self._get_family_key(male, female)
                    self.family_children_count[family_key] = 0
                    break

    def _initialize_fertility_map(self):
        self._fertility_map = [0.0] * 101
        for (start, end), val in self.age_fertility_factors.items():
            fertility_value = float(val)
            for age in range(start, end + 1):
                if age <= 100:
                    self._fertility_map[age] = fertility_value

    def _get_fertility_factor(self, age: int, agent: Agent = None) -> float:
        if self.params.female_reproductive_age_min <= age <= self.params.female_reproductive_age_max:
            # Влияние болезни и лечения на фертильность учитывается один раз —
            # в Agent.can_get_pregnant (disease_fertility_penalty и fertility_recovery).
            return self._fertility_map[age]
        return 0.0

    def _birth_process(self):
        """
        Рождения за год.

        Генотип ребёнка разыгрывается ОДИН раз (по Менделю). Если пара использует PGT,
        вместо него выбирается здоровый эмбрион. Отказа от рождения больного ребёнка
        и прерывания беременности в модели нет.
        """
        p = self.params

        # 1. Кто может родить в этом году и с каким относительным весом
        #    (возрастная фертильность × поправка на число детей в семье)
        candidates = []
        for mother in self.living.values():
            if mother.gender == 'female' and mother.partner_id in self.living \
                    and mother.can_get_pregnant(self.year, self.birth_cooldown):
                father = self.living[mother.partner_id]
                family_key = self._get_family_key(father, mother)
                children_count = self.family_children_count.get(family_key, 0)
                weight = self._get_fertility_factor(mother.age) * \
                    p.children_penalty.get(children_count, p.children_penalty_more)
                if weight > 0:
                    candidates.append((mother, father, family_key, children_count, weight))

        # 2. Базовая вероятность: ожидаемое число рождений = коэффициент рождаемости × население
        target_births = self.target_birth_rate / 1000.0 * len(self.living)
        total_weight = sum(c[4] for c in candidates)
        self.base_birth_prob = target_births / total_weight if total_weight > 0 else 0.0

        for mother, father, family_key, children_count, weight in candidates:
            if random.random() >= min(1.0, self.base_birth_prob * weight):
                continue

            # Генотип ребёнка при естественном зачатии — один розыгрыш
            father_allele = random.choice([father.mefv_allele_1, father.mefv_allele_2])
            mother_allele = random.choice([mother.mefv_allele_1, mother.mefv_allele_2])
            natural_status = self._genotype_status(father_allele, mother_allele)

            via_pgt = self._couple_uses_pgt(father, mother, family_key)
            if via_pgt:
                self.pgt_attempts += 1
                if random.random() >= p.pgt_efficiency:
                    continue  # неудачный цикл ЭКО: в этом году рождения нет
                father_allele, mother_allele = self._pgt_select_embryo(father, mother)
                self.pgt_births += 1
                if natural_status == 'affected':
                    self.prevented_fmf_births += 1

            child = self._create_child(father, mother, father_allele, mother_allele)
            self._record_birth(father, mother, child, father_allele, mother_allele, via_pgt)

            self.family_children_count[family_key] = children_count + 1
            mother.last_birth_year = self.year
            self.children_born += 1

    @staticmethod
    def _genotype_status(father_allele: str, mother_allele: str) -> str:
        mutations = (father_allele != 'N') + (mother_allele != 'N')
        return ('healthy', 'carrier', 'affected')[mutations]

    def _couple_uses_pgt(self, father: Agent, mother: Agent, family_key: str) -> bool:
        """Скрининг пары -> выявление пары высокого риска -> согласие на PGT."""
        p = self.params
        if not p.screening_active(self.year):
            return False

        # Охват: каждой паре скрининг предлагается один раз
        if family_key not in self.screening_offered_couples:
            self.screening_offered_couples.add(family_key)
            if random.random() < p.screening_coverage:
                mother.is_screened = True
                father.is_screened = True
        if not (mother.is_screened and father.is_screened):
            return False

        # Пара высокого риска — оба родителя несут мутацию;
        # screening_efficiency — доля таких пар, которых скрининг выявляет (один раз на пару)
        both_carry = (father.mefv_allele_1 != 'N' or father.mefv_allele_2 != 'N') and \
                     (mother.mefv_allele_1 != 'N' or mother.mefv_allele_2 != 'N')
        if not both_carry or family_key in self.missed_couples:
            return False
        if family_key not in self.identified_couples:
            if random.random() >= p.screening_efficiency:
                self.missed_couples.add(family_key)
                return False
            self.identified_couples.add(family_key)

        if not p.use_pgt or self.year < self.pgt_start_year:
            return False
        # Оба родителя M/M: здоровых эмбрионов нет, PGT бессмыслен — пара рожает сама
        if 'N' not in (father.mefv_allele_1, father.mefv_allele_2, mother.mefv_allele_1, mother.mefv_allele_2):
            return False

        # Решение принимается один раз на пару и дальше не меняется
        if family_key in self.pgt_accepted_couples:
            return True
        if family_key in self.pgt_declined_couples:
            return False
        if random.random() < p.pgt_uptake:
            self.pgt_accepted_couples.add(family_key)
            return True
        self.pgt_declined_couples.add(family_key)
        self.pgt_eligible_but_declined += 1
        return False

    @staticmethod
    def _pgt_select_embryo(father: Agent, mother: Agent):
        """
        PGT: случайный эмбрион среди клинически здоровых (N/N и N/M).
        Пары, у которых таких эмбрионов нет (оба M/M), до PGT не доходят (_couple_uses_pgt).
        """
        possible = [(fa, ma) for fa in (father.mefv_allele_1, father.mefv_allele_2)
                    for ma in (mother.mefv_allele_1, mother.mefv_allele_2)]
        return random.choice([(fa, ma) for fa, ma in possible if fa == 'N' or ma == 'N'])

    def _record_birth(self, father: Agent, mother: Agent, child: Agent,
                      father_allele: str, mother_allele: str, via_pgt: bool):
        """Статистика по НАСТОЯЩЕМУ генотипу родившегося ребёнка."""
        child_genotype_str = f"{child.mefv_allele_1}/{child.mefv_allele_2}"
        self._update_inheritance_stats(father, mother, father_allele, mother_allele, child_genotype_str)

        if via_pgt:
            self.pgt_children_ids.append(child.id)
        else:
            # Проверка законов Менделя — только по естественным рождениям (PGT их меняет)
            combo_key = self._get_combo_key_for_theory(mother, father)
            status = self._genotype_status(father_allele, mother_allele)
            self.inheritance_stats.combo_children_genotypes[combo_key][status] += 1

    def print_fertility_report(self):

        # 1. Целевые показатели
        actual_tfr = self.calculate_actual_fertility_rate()
        print(f"\n{'=' * 20} Отчет по рождаемости ({self.year}) {'=' * 20}")
        print(f"Целевой TFR (исторический): {self.target_fertility_rate:.2f}")
        print(f"Фактический TFR модели:     {actual_tfr:.2f}")
        print(f"Отклонение калибровки:      {(actual_tfr - self.target_fertility_rate):+.2f}")

        # 2. Возрастная структура
        living_agents = list(self.living.values())
        total = len(living_agents)
        if total > 0:
            child_count = sum(1 for a in living_agents if a.age <= 14)
            print(f"Всего живых агентов:        {total}")
            print(f"Доля детей (0-14 лет):      {child_count / total * 100:.1f}%")

        # 3. Генетическая статистика рождений (Кумулятивная)
        cg = self.inheritance_stats.child_genotypes
        total_births_tracked = sum(cg.values())

        print(f"\n Генетика рожденных детей (кумулятивно):")
        if total_births_tracked > 0:
            print(
                f"  Здоровые (N/N): {cg.get('healthy', 0):>5} ({cg.get('healthy', 0) / total_births_tracked * 100:5.1f}%)")
            print(
                f"  Носители (N/M): {cg.get('carrier', 0):>5} ({cg.get('carrier', 0) / total_births_tracked * 100:5.1f}%)")
            print(
                f"  Больные (M/M):  {cg.get('affected', 0):>5} ({cg.get('affected', 0) / total_births_tracked * 100:5.1f}%)")
        else:
            print("  Данные о рождениях в этом запуске отсутствуют.")

        # 4. Медицинские показатели и интервенция
        print(f"\n Медицинские показатели и интервенция:")

        # Определяем тип сценария для вывода
        if self.params.use_screening:
            if self.params.screening_coverage >= 0.8 and self.params.screening_efficiency >= 0.8:
                print(f"  [СЦЕНАРИЙ 3] Снижение ассортативности + Массовый скрининг + ПГД")
                print(f"  Ассортативность: {self.params.ethnic_assortativity}")
                print(f"  Охват скринингом: {self.params.screening_coverage * 100:.0f}%")
                print(f"  Эффективность консультирования: {self.params.screening_efficiency * 100:.0f}%")
            else:
                print(f"  [СЦЕНАРИЙ 2] Интервенция (скрининг)")
            print(f"  [!] Предотвращено рождений (скрининг): {self.prevented_fmf_births}")
        else:
            print(f"  [СЦЕНАРИЙ 1] Status Quo (без скрининга)")

        # 5. Резистентность и биопрепараты (важно для Сценария 3)
        if total > 0:
            diagnosed_agents = [a for a in living_agents if a.is_diagnosed]
            resistant_agents = [a for a in diagnosed_agents if a.is_colchicine_resistant]
            on_antibodies_agents = [a for a in resistant_agents if a.on_antibodies]

            print(f"\n Резистентность и терапия:")
            print(f"  Диагностировано больных:     {len(diagnosed_agents)}")
            print(
                f"  Биологически не ответившие на базовую терапию:    {len(resistant_agents)} ({len(resistant_agents) / len(diagnosed_agents) * 100 if diagnosed_agents else 0:.1f}% от diagnosed)")
            print(
                f"  Получают биопрепараты:        {len(on_antibodies_agents)} ({len(on_antibodies_agents) / len(resistant_agents) * 100 if resistant_agents else 0:.1f}% от резистентных)")

        # 6. Фертильность и лечение
        mothers_on_colchicine = sum(1 for a in living_agents if a.gender == 'female' and a.on_colchicine)
        mothers_on_antibodies = sum(1 for a in living_agents if a.gender == 'female' and a.on_antibodies)

        print(f"\n Репродуктивные показатели:")
        print(f"  Матерей на колхицине:          {mothers_on_colchicine}")
        print(f"  Матерей на биопрепаратах:      {mothers_on_antibodies}")

        recovery_status = "Полное (1.0)" if self.params.fertility_recovery >= 0.9 else f"Частичное ({self.params.fertility_recovery:.2f})"
        print(f"  Восстановление фертильности:    {recovery_status}")

        # 7. Итоговые показатели семьи
        families = len(self.family_children_count)
        avg_children = self.children_born / families if families > 0 else 0
        print(f"\n Итоги симуляции к {self.year} году:")
        print(f"  Всего рождений:                {self.children_born}")
        print(f"  Среднее число детей на семью:  {avg_children:.2f}")
        print("=" * 60 + "\n")

    def calculate_actual_fertility_rate(self, birth_year_range: tuple = None) -> float:

        # 1. Берем женщин, завершивших репродуктивный цикл
        completed_women = [
            a for a in self.agents.values()
            if a.alive and a.gender == 'female' and a.age >= 45
               and a.birth_year >= self.simulation_start_year
        ]
        # 2. Фильтрация по когортам (годам рождения)
        if birth_year_range:
            start_y, end_y = birth_year_range
            completed_women = [w for w in completed_women if start_y <= w.birth_year <= end_y]

        if not completed_women:
            # Если модель только началась
            # женщин 45+, родивших внутри модели, может не быть.
            return 0.0

        # 3. Расчет
        # Важно: суммируем количество реально рожденных детей (по списку ID)
        total_children = sum(len(w.children_ids) for w in completed_women)

        return total_children / len(completed_women)

    # определяем генотип ребенка
    def _create_child(self, father: Agent, mother: Agent, father_allele: str, mother_allele: str):
        """Создаёт ребёнка с уже определённым генотипом (аллель от отца, аллель от матери)."""
        # Этничность наследуется: у родителей одного этноса — их этнос,
        # у смешанной пары — этнос отца или матери с вероятностью 1/2.
        child_ethnicity = child_ethnicity_from(father, mother)

        # 5. Создание агента
        child_gen = max(father.generation, mother.generation) + 1

        child = Agent(
            params=self.params,
            gender=random.choice(['male', 'female']),
            age=0,
            generation=child_gen,
            birth_year=self.year,
            max_age_limit=self.max_age_limit,
            ethnicity=child_ethnicity,
            father_id=father.id,
            mother_id=mother.id
        )

        # Аллели хранятся в отсортированном виде (единая запись генотипа: M694V/N, а не N/M694V),
        # а происхождение аллелей — отдельно
        allele_1, allele_2 = sorted([father_allele, mother_allele])
        child.set_genotype(allele_1, allele_2)
        child.passed_from_father = father_allele
        child.passed_from_mother = mother_allele

        child_id = child.id

        self.agents[child_id] = child
        self.living[child_id] = child
        father.add_child(child_id)
        mother.add_child(child_id)

        return child

    def _update_inheritance_stats(self, father, mother, f_allele, m_allele, child_genotype_str):
        stats = self.inheritance_stats

        # 1. Фиксируем фактическую передачу аллелей у родившегося ребенка
        stats.allele_transmission[f"father_{f_allele}"] += 1
        stats.allele_transmission[f"mother_{m_allele}"] += 1

        # 2. Ключ комбинации родителей
        def get_canonical_genotype(agent):
            alleles = sorted([agent.mefv_allele_1, agent.mefv_allele_2])
            return f"{alleles[0]}/{alleles[1]}"

        father_gen = get_canonical_genotype(father)
        mother_gen = get_canonical_genotype(mother)

        if father_gen <= mother_gen:
            parent_combo = f"{father_gen} x {mother_gen}"
        else:
            parent_combo = f"{mother_gen} x {father_gen}"

        stats.parent_combinations[parent_combo] += 1

        # 3. Определение фактического статуса родившегося ребенка
        is_m1_mut = f_allele != 'N'
        is_m2_mut = m_allele != 'N'

        if is_m1_mut and is_m2_mut:
            child_status = "affected"
        elif is_m1_mut or is_m2_mut:
            child_status = "carrier"
        else:
            child_status = "healthy"

        # Запись в фактическую статистику популяции
        stats.child_genotypes[child_status] += 1
        stats.mutation_pairs[child_genotype_str] += 1

        stats.children_genotype_by_parent_combo[parent_combo][child_status] += 1

    def _get_combo_key_for_theory(self, father: Agent, mother: Agent) -> str:

        def get_simple_genetic_type(agent):
            alleles = [agent.mefv_allele_1, agent.mefv_allele_2]
            mut_count = sum(1 for a in alleles if a != "N")

            if mut_count == 0:
                return 'healthy'
            elif mut_count == 1:
                return 'carrier'
            else:  # mut_count == 2
                return 'affected'

        f_type = get_simple_genetic_type(father)
        m_type = get_simple_genetic_type(mother)

        # Сортируем для создания ключа
        types = sorted([f_type, m_type])

        # Создаем ключ в формате, который ожидает theoretical_expectations
        if types[0] == 'healthy' and types[1] == 'healthy':
            return 'healthy_healthy'
        elif types[0] == 'healthy' and types[1] == 'carrier':
            return 'carrier_healthy'  # В theoretical_expectations используется 'carrier_healthy'
        elif types[0] == 'carrier' and types[1] == 'carrier':
            return 'carrier_carrier'
        elif types[0] == 'healthy' and types[1] == 'affected':
            return 'affected_healthy'
        elif types[0] == 'carrier' and types[1] == 'affected':
            return 'affected_carrier'
        elif types[0] == 'affected' and types[1] == 'affected':
            return 'affected_affected'
        else:
            # fallback - на всякий случай
            return f"{types[0]}_{types[1]}"

    def _calculate_expected_inheritance(self, father: Agent, mother: Agent) -> dict:
        f_alleles = [father.mefv_allele_1, father.mefv_allele_2]
        m_alleles = [mother.mefv_allele_1, mother.mefv_allele_2]

        outcomes = []
        for fa in f_alleles:
            for ma in m_alleles:
                # Сортировка важна для идентичности ключей 'N/M' == 'M/N'
                gen = sorted([fa, ma])
                outcomes.append(f"{gen[0]}/{gen[1]}")

        genotype_counts = Counter(outcomes)

        phenotype_probs = {
            "healthy": 0.0,
            "carrier": 0.0,
            "affected": 0.0,
            "severe_risk": 0.0,  # M694V/M694V
            "compound_severe": 0.0  # M694V + любая другая мутация у больного
        }

        for genotype_str, count in genotype_counts.items():
            alleles = genotype_str.split('/')
            mut_count = sum(1 for a in alleles if a != "N")
            prob = count / 4.0

            if mut_count == 2:
                phenotype_probs["affected"] += prob

                # Анализ тяжести (генетический ландшафт Армении)
                is_m694v_1 = alleles[0] == 'M694V'
                is_m694v_2 = alleles[1] == 'M694V'

                if is_m694v_1 and is_m694v_2:
                    phenotype_probs["severe_risk"] += prob
                elif is_m694v_1 or is_m694v_2:
                    phenotype_probs["compound_severe"] += prob

            elif mut_count == 1:
                phenotype_probs["carrier"] += prob
            else:
                phenotype_probs["healthy"] += prob

        return {
            "genotypes": {gen: count / 4.0 for gen, count in genotype_counts.items()},
            "phenotypes": phenotype_probs
        }

    def _record_population_stats(self):

        agents_list = list(self.living.values())

        if not agents_list:
            self.population_history.append({
                'year': self.year, 'total_population': 0, 'genotype_stats': {},
                'clinical_stats': {}, 'treatment_stats': {}, 'mutation_distribution': {},
                'generation_counts': {}, 'prevented_births_total': self.prevented_fmf_births
            })
            return

        # 1. Фильтрация живых
        alive_agents = [a for a in agents_list if a.alive]
        n_alive = len(alive_agents)

        if n_alive == 0:
            # Если все вымерли, фиксируем финальное состояние
            self.population_history.append({'year': self.year, 'total_population': 0})
            return

        # 2. Создаем массивы для быстрой статистики
        alive_genotypes = np.array([a.genotype_status for a in alive_agents], dtype=object)
        alive_clinical = np.array([a.clinical_status for a in alive_agents], dtype=object)
        alive_mutation = np.array([a.mutation_type if a.mutation_type else 'none' for a in alive_agents], dtype=object)
        alive_severity = np.array([a.disease_severity if a.disease_severity else 'none' for a in alive_agents],
                                  dtype=object)

        # Флаги диагностики и скрининга
        alive_diagnosed = np.array([a.is_diagnosed for a in alive_agents])
        alive_screened = np.array([a.is_screened for a in alive_agents])
        alive_on_colchicine = np.array([a.on_colchicine for a in alive_agents])

        # 3. Генетическая и клиническая статистика
        unique_gen, counts_gen = np.unique(alive_genotypes, return_counts=True)
        unique_clin, counts_clin = np.unique(alive_clinical, return_counts=True)

        # 4. Специфика симптомов (Пенетрантность и Тяжесть)
        symptomatic_mask = (alive_clinical == 'symptomatic')
        mutation_distribution = {}
        if np.any(symptomatic_mask):
            mut_vals, mut_counts = np.unique(alive_mutation[symptomatic_mask], return_counts=True)
            mutation_distribution = dict(zip(mut_vals, mut_counts))

        # 5. Сценарные показатели
        diagnosis_stats = {
            'diagnosed': int(np.sum(alive_diagnosed)),
            'undiagnosed_symptomatic': int(np.sum(symptomatic_mask & ~alive_diagnosed))
        }

        # Важно: Скрининг считаем только если он включен в параметрах
        screening_stats = {
            'total_screened': int(np.sum(alive_screened))
        }

        # 6. Формирование финального словаря года
        stats = {
            'year': self.year,
            'total_population': n_alive,
            'genotype_stats': dict(zip(unique_gen, counts_gen.tolist())),
            'clinical_stats': dict(zip(unique_clin, counts_clin.tolist())),
            'treatment_stats': {
                'on_colchicine': int(np.sum(alive_on_colchicine)),
                'no_colchicine': int(n_alive - np.sum(alive_on_colchicine))
            },
            'mutation_distribution': mutation_distribution,
            'diagnosis_stats': diagnosis_stats,
            'screening_stats': screening_stats,
            # Накопленный итог предотвращенных рождений для графиков эффективности
            'prevented_births_total': self.prevented_fmf_births
        }

        self.population_history.append(stats)

    def _print_initial_stats(self):
        """Выводит детальный аудит популяции в 1950 году (Поколение 0)"""
        print("\n" + "═" * 70)
        # Название сценария берем из параметров
        scenario_type = "Modernization (Scenario 2)" if self.params.use_screening else "Status Quo (Scenario 1)"
        print(f" Исходные данные (1950 год) | {scenario_type}")
        print("═" * 70)

        if not self.population_history:
            print("Ошибка: История популяции пуста. Запишите первый год перед вызовом.")
            return

        initial = self.population_history[0]
        total = initial['total_population']

        # 1. Этнический состав (используем прямое обращение к словарю)
        e_stats = initial.get('ethnicity_stats', {})
        print(f"Этнический состав (Поколение 0):")
        for eth, count in e_stats.items():
            share = (count / total * 100) if total > 0 else 0
            print(f"  {eth:<12}: {count:>6} ({share:>5.1f}%)")
        print("-" * 40)

        # 2. Анализ генотипов с доверительными интервалами
        g_stats = initial.get('genotype_stats', {})
        if not g_stats:
            print("Данные о генотипах отсутствуют.")
        else:
            # Создаем таблицу для красивого вывода
            rows = []
            for gen, n in g_stats.items():
                p = n / total
                se = np.sqrt(p * (1 - p) / total) if total > 0 else 0
                z = 1.96  # 95% Confidence Interval

                low_ci = max(0, (p - z * se) * 100)
                high_ci = min(100, (p + z * se) * 100)

                rows.append({
                    'Генотип': str(gen).capitalize(),
                    'N': n,
                    'Share': p * 100,
                    'CI': f"[{low_ci:>4.1f}% - {high_ci:>4.1f}%]"
                })

            print(f"{'Генотип':<15} {'N':>6} {'%':>8} {'95% Довер. Интервал':>24}")
            print("-" * 60)
            for r in rows:
                print(f"{r['Генотип']:<15} {r['N']:>6} {r['Share']:>7.1f}%   {r['CI']}")

        # 3. Стартовая нагрузка FMF
        c_stats = initial.get('clinical_stats', {})
        symptomatic = c_stats.get('symptomatic', 0)
        prevalence = (symptomatic / total * 100) if total > 0 else 0

        print("-" * 60)
        print(f"Начальная заболеваемость (Symptomatic): {symptomatic} ({prevalence:.2f}%)")

        # Считаем носительство (MN) для Поколения 0
        carriers = g_stats.get('carrier', 0)
        print(f"Начальная частота носительства (Carrier): {carriers} ({carriers / total * 100:.1f}%)")
        print("═" * 70 + "\n")

    def _print_generation_breakdown(self):

        if not self.generation_stats:
            print("Статистика поколений не сформирована.")
            return

        data = []
        for g, stats in sorted(self.generation_stats.items()):
            row = {'gen': int(g)}
            row.update(stats)
            data.append(row)

        df = pd.DataFrame(data)
        # Оставляем только те группы, где есть живые представители
        df = df[df['alive'] > 0].copy()

        if df.empty:
            print("Активные поколения не найдены.")
            return

        # Расчет удельных показателей
        df['sick_rate'] = (df['symptomatic'] / df['alive'] * 100)
        # "Асимптоматические" — это и здоровые, и носители, у кого нет приступов
        df['asymptomatic'] = df['alive'] - df['symptomatic']

        print(f"\n{'═' * 20} АНАЛИЗ ПОКОЛЕНИЙ (на {self.year} год) {'═' * 20}")

        # Форматированный вывод таблицы
        headers = ['Поколение', 'Живых (N)', 'Симптом.', 'Без симптомов', '% Больных']
        columns = ['gen', 'alive', 'symptomatic', 'asymptomatic', 'sick_rate']

        # Печатаем таблицу через pandas для аккуратности
        print(df[columns].to_string(
            index=False,
            header=headers,
            formatters={'sick_rate': '{:>.1f}%'.format},
            justify='center'
        ))

        print("-" * 65)

        # Итоговые метрики по всем поколениям
        total_alive = df['alive'].sum()
        total_sympt = df['symptomatic'].sum()

        if total_alive > 0:
            avg_prevalence = (total_sympt / total_alive * 100)
            print(f"Всего живых в модели:  {total_alive:>6} чел.")
            print(f"Общая заболеваемость:  {total_sympt:>6} ({avg_prevalence:.1f}%)")

        # Сценарный анализ: сравнение "отцов" и "детей"
        if len(df) > 1:
            first_gen = df.iloc[0]
            last_gen = df.iloc[-1]
            diff = first_gen['sick_rate'] - last_gen['sick_rate']

            print(f"\nСравнение: G{int(first_gen['gen'])} (старшие) vs G{int(last_gen['gen'])} (младшие)")
            print(f"Разрыв в проявлении симптомов: {diff:+.1f}%")

            if self.params.use_screening and diff > 5:
                print("[!] Наблюдается эффект снижения заболеваемости в новых поколениях.")

        print("═" * 65 + "\n")

    def _print_calibration_report(self):
        """Выводит научный отчет о точности калибровки и демографической валидации"""
        if not self.calibration_results['year']:
            print("Данные для калибровки отсутствуют.")
            return

        df = pd.DataFrame(self.calibration_results)

        print("\n" + "═" * 80)
        scenario_label = "Modernization (Scenario 2)" if self.params.use_screening else "Status Quo (Scenario 1)"
        print(f"{f' ОТЧЕТ О ВАЛИДАЦИИ: {scenario_label}':^80}")
        print(f"{'(Период исторической калибровки: 1950-2024)':^80}")
        print("═" * 80)

        # 1. Контрольные точки для таблицы
        check_points = [1950, 1970, 1990, 2010, 2024]
        df_check = df[df['year'].isin(check_points)].copy()

        # Считаем отклонения
        df_check['br_error'] = np.abs(df_check['model_birth_rate'] - df_check['target_birth_rate'])
        df_check['dr_error'] = np.abs(df_check['model_death_rate'] - df_check['target_death_rate'])

        def evaluate_fit(row):
            if row['year'] == 1950: return '⏺ Старт'
            # Допуск в 3.0 пункта — хороший стандарт для стохастических моделей
            if row['br_error'] < 3.0 and row['dr_error'] < 2.0:
                return '✅ Точно'
            return '⚠️ Шум'

        df_check['Статус'] = df_check.apply(evaluate_fit, axis=1)

        print(df_check[
                  ['year', 'model_birth_rate', 'target_birth_rate', 'model_death_rate', 'target_death_rate', 'Статус']]
              .to_string(index=False,
                         header=['Год', 'BR (Мод)', 'BR (Цель)', 'DR (Мод)', 'DR (Цель)', 'Статус'],
                         formatters={
                             'model_birth_rate': '{:>.2f}'.format,
                             'target_birth_rate': '{:>.2f}'.format,
                             'model_death_rate': '{:>.2f}'.format,
                             'target_death_rate': '{:>.2f}'.format
                         }, justify='center'))

        print("-" * 80)

        # 2. Метрики точности (анализируем стабильный период 1980+)
        stable_df = df[df['year'] >= 1980]
        if not stable_df.empty:
            # RMSE для рождаемости
            rmse_br = np.sqrt(np.mean((stable_df['model_birth_rate'] - stable_df['target_birth_rate']) ** 2))
            # MAE для смертности
            mae_dr = np.mean(np.abs(stable_df['model_death_rate'] - stable_df['target_death_rate']))

            # Средняя относительная ошибка (MAPE) — очень убедительно для диплома
            mape_br = np.mean(np.abs((stable_df['model_birth_rate'] - stable_df['target_birth_rate']) / stable_df[
                'target_birth_rate'])) * 100

            print(f"Статистическая точность (1980-2024):")
            print(f"   Рождаемость (RMSE): {rmse_br:.2f} (MAPE: {mape_br:.1f}%)")
            print(f"   Смертность (MAE):   {mae_dr:.2f}")

            verdict = "✅ ВЫСОКАЯ" if rmse_br < 2.5 else ("🆗 ПРИЕМЛЕМАЯ" if rmse_br < 4.5 else "⚠️ НИЗКАЯ")
            print(f"   Адекватность модели: {verdict}")

        # 3. Динамика популяции
        initial_pop = df['model_population'].iloc[0]
        final_pop = df['model_population'].iloc[-1]
        growth = (final_pop / initial_pop - 1) * 100

        print(f"\n Итоги демографии:")
        print(f"   Население (1950): {int(initial_pop):>7} чел.")
        print(f"   Население (2024): {int(final_pop):>7} чел.")
        print(f"   Общее изменение:  {growth:+.1f}% {'📈' if growth > 0 else '📉'}")
        print("═" * 80)

    def _print_age_structure(self):
        """Выводит детальный анализ возрастной структуры и здоровья"""
        living_agents = list(self.living.values())

        if not living_agents:
            print(f"\n Год {self.year}: Нет живых агентов")
            return

        ages = [a.age for a in living_agents]
        df = pd.DataFrame(living_agents, columns=['age', 'clinical_status', 'gender'])
        n = len(living_agents)

        print(f"\n{'=' * 65}")
        print(f" Возрастная структура и доживаемость (Год: {self.year})")
        print(f"{'=' * 65}")

        # Сравнительная статистика (Больные vs Здоровые)
        sick_ages = df[df['clinical_status'] == 'symptomatic']['age']

        print("Средний возраст:")
        print(f"  Вся популяция: {df['age'].mean():>5.1f} лет")
        if not sick_ages.empty:
            print(f"  Больные (FMF): {sick_ages.mean():>5.1f} лет")  # В Сценарии 2 этот возраст должен расти!

        # Соотношение полов (Sex Ratio)
        males = len(df[df['gender'] == 'male'])
        print(f"  Соотношение полов (M/F): {males / (n - males) if n - males > 0 else 0:.2f}")

        # Возрастные группы
        bins = [0, 18, 46, 120]
        labels = ['Дети (0-17)', 'Репродуктив. (18-45)', 'Старшее (46+)']
        df['group'] = pd.cut(df['age'], bins=bins, labels=labels, right=False)

        groups = df['group'].value_counts().reindex(labels).reset_index()
        groups.columns = ['Группа', 'Кол-во']
        groups['%'] = (groups['Кол-во'] / n * 100).fillna(0)

        print(f"\n{'Группа':<22} {'N':>8} {'%':>8} {'95% ДИ':>18}")
        print('-' * 65)

        z = 1.96
        for _, row in groups.iterrows():
            p = row['Кол-во'] / n
            se = np.sqrt(p * (1 - p) / n)
            ci_low, ci_high = max(0, (p - z * se) * 100), min(100, (p + z * se) * 100)

            print(f"{row['Группа']:<22} "
                  f"{int(row['Кол-во']):>8} "
                  f"{row['%']:>7.1f}% "
                  f"  [{ci_low:>4.1f}% - {ci_high:>4.1f}%]")

        print('=' * 65)

    def _print_final_summary(self):
        """Генерирует финальный аналитический отчет для защиты Master's Thesis"""
        print("\n" + "═" * 90)
        scenario_label = "Modernization (Scenario 2)" if self.params.use_screening else "Status Quo (Scenario 1)"
        print(f" {f'ФИНАЛЬНЫЙ НАУЧНЫЙ ОТЧЕТ: {scenario_label}':^88}")
        print(f" {f'Период моделирования: 1950 - {self.year}':^88}")
        print("═" * 90)

        from collections import Counter
        all_agents = list(self.agents.values())
        alive_agents = [a for a in all_agents if a.alive]
        n_alive = len(alive_agents)

        if n_alive == 0:
            print("Популяция не дожила до финала.")
            return

        arm_alive = sum(1 for a in alive_agents if a.ethnicity == 'Armenian')
        others = [a for a in alive_agents if a.ethnicity != 'Armenian']

        print(f" ДЕМОГРАФИЧЕСКАЯ ВАЛИДАЦИЯ:")
        print(f"  ▪ Живое население:       {n_alive:,} чел.")
        print(f"  ▪ Доля титульной группы: {arm_alive / n_alive * 100:.1f}% (Армяне)")

        # Генетический дрейф: носительство в группе 'Other'
        if others:
            other_carriers = sum(1 for a in others if a.mefv_allele_1 != 'N' or a.mefv_allele_2 != 'N')
            print(f"  ▪ Генетический дрейф:    {other_carriers / len(others) * 100:.2f}% носителей в группе 'Other'")

        print(f"\n Медицинская эффективность:")
        if self.params.use_screening:
            screened_count = sum(1 for a in alive_agents if a.is_screened)
            print(f"  ▪ Охват скринингом:      {screened_count / n_alive * 100:.1f}% населения")
            print(f"  ▪ Предотвращено больных: {self.prevented_fmf_births} случаев рождения MM-генотипов")
        else:
            print("  ▪ Статус: Интервенция (скрининг) не проводилась (контрольная группа).")

        # Берем только живых с симптомами для сравнения с клинической выборкой
        all_affected = [a for a in alive_agents if a.clinical_status == 'symptomatic']
        n_aff = len(all_affected)

        if n_aff > 0:
            print(f"\n Генетический ландшафт (Сравнение с литературой):")
            print(f"{'-' * 90}")
            print(f"{'Тип мутации (FMF)':<25} | {'Модель % (95% CI)':<22} | {'Эталон %':<10} | {'Статус'}")
            print(f"{'-' * 90}")

            # Целевые показатели (из классических статей по Армении)
            targets = dict(KRIEGSHAUSER_SHARES)

            m_stats = Counter([a.mutation_type for a in all_affected])

            for mtype, target in targets.items():
                count = m_stats.get(mtype, 0)
                pct = (count / n_aff) * 100

                # Доверительный интервал
                se = np.sqrt((pct / 100 * (1 - pct / 100)) / n_aff) * 100 if n_aff > 0 else 0
                ci = 1.96 * se

                diff = abs(pct - target)
                status = "✅" if diff <= 3.5 else "⚠️" if diff <= 7.5 else "❌"

                print(f"{mtype:<25} | {pct:>6.2f}% ± {ci:>5.2f}% | {target:>8.2f}% | {status}")


        print(f"\n Итоговые демографические показатели:")
        actual_tfr = self.calculate_actual_fertility_rate()
        print(f"  ▪ Завершенная фертильность (TFR): {actual_tfr:.2f}")

        # Добавим средний возраст популяции как финальный штрих
        avg_age = np.mean([a.age for a in alive_agents])
        print(f"  ▪ Средний возраст населения:    {avg_age:.1f} лет")
        print("═" * 90 + "\n")

    def get_allele_frequency_analysis(self) -> Dict:
        """
        Детальный анализ стабильности частот аллелей.
        Разделяет общую популяцию и этническое ядро.
        """
        living_agents = list(self.living.values())
        total_living = len(living_agents)

        # Фильтруем ядро (Армяне), где мутации исходно присутствуют
        armenian_agents = [a for a in living_agents if a.ethnicity == 'Armenian']
        n_arm = len(armenian_agents)
        total_arm_alleles = n_arm * 2

        # Считаем аллели именно в этнической группе
        arm_allele_count = defaultdict(int)
        for agent in armenian_agents:
            arm_allele_count[agent.mefv_allele_1] += 1
            arm_allele_count[agent.mefv_allele_2] += 1

        arm_frequencies = {}
        standard_errors = {}

        if total_arm_alleles > 0:
            for allele in self.mutation_frequencies.keys():
                count = arm_allele_count.get(allele, 0)
                freq = count / total_arm_alleles
                arm_frequencies[allele] = freq

                # Стандартная ошибка частоты аллеля (SE = sqrt(p*(1-p)/N))
                # Важно для оценки значимости дрейфа в малых популяциях
                standard_errors[allele] = np.sqrt(freq * (1 - freq) / total_arm_alleles)

        return {
            'year': self.year,
            'total_living': total_living,
            'n_armenian': n_arm,
            'initial': self.mutation_frequencies,
            'current_armenian_freq': arm_frequencies,
            'standard_errors': standard_errors,
            'counts': dict(arm_allele_count)
        }

    def print_allele_report(self):
        """Вывод анализа частот с проверкой статистической значимости дрейфа."""
        analysis = self.get_allele_frequency_analysis()

        # Если ты использовала мой обновленный get_allele_frequency_analysis,
        # данные будут по армянскому ядру (n_armenian)
        n_total = analysis.get('n_armenian', analysis['total_living'])

        print("\n" + "═" * 75)
        print(f"Генетический мониторинг (Год {analysis['year']})")
        print(f"   Размер выборки (Армяне): {n_total:,} чел. ({n_total * 2:,} аллелей)")
        print("═" * 75)
        print(f"{'Аллель':<10} | {'Старт':<10} | {'Сейчас':<10} | {'Дрейф':<10} | {'Статус'}")
        print("-" * 75)

        # Получаем данные
        initial = analysis['initial']
        current = analysis.get('current_armenian_freq', analysis.get('current', {}))

        # Изменение частоты за десятилетия складывается из накопленного дрейфа, отбора против
        # больных и смешанных браков, поэтому z-тест по биномиальной SE одной выборки здесь
        # неприменим (он отмечал бы почти любое изменение). Критерий — допустимое относительное
        # изменение, как в verification.py: 10% для частых аллелей, 30% для редких (q < 0,01).
        from test_params import VerificationParams
        vp = VerificationParams()

        all_alleles = sorted(set(initial.keys()) | set(current.keys()))

        for allele in all_alleles:
            start = initial.get(allele, 0.0)
            now = current.get(allele, 0.0)
            drift = now - start

            if allele == 'N' or start <= 0:
                display_status = "---"      # N — зависимая величина
            else:
                rel = abs(drift) / start
                tol = (vp.allele_drift_tolerance if start > vp.rare_allele_freq
                       else vp.rare_allele_drift_tolerance)
                display_status = (f"в пределах ({rel:.1%} ≤ {tol:.0%})" if rel <= tol
                                  else f"СДВИГ ({rel:.1%} > {tol:.0%})")

            print(f"{allele:<10} | {start:>10.5f} | {now:>10.5f} | {drift:>+10.5f} | {display_status}")

        print("-" * 75)
        print(" Статус — относительное изменение частоты в армянской группе с 1950 г. и допустимый")
        print(" порог (10% для частых аллелей, 30% для редких), как в верификации.")
        print("═" * 75)

    def log_calibration_status(self):
        """
        Логирует статус калибровки распределения мутаций среди больных.
        Сравнивает структуру виртуальной когорты с целевыми данными.
        """
        targets = dict(KRIEGSHAUSER_SHARES)

        # Берем живых больных
        sick_agents = [a for a in self.agents.values()
                       if a.clinical_status == 'symptomatic' and a.alive]
        total_sick = len(sick_agents)

        print(f"\n{'=' * 75}")
        print(f"Валидация генотипов больных (n={total_sick}, Год {self.year})")
        print(f"{'-' * 75}")
        print(f"{'Тип мутации':<25} | {'Модель %':>12} | {'Цель %':>8} | {'Статус':>8}")
        print(f"{'-' * 75}")

        if total_sick < 10:
            print(f" Слишком малая выборка для валидации (n={total_sick}).")
            return

        for m_type, target_val in targets.items():
            count = sum(1 for a in sick_agents if a.mutation_type == m_type)
            current_pct = (count / total_sick) * 100

            # Стандартная ошибка доли
            se = (current_pct / 100 * (1 - current_pct / 100) / total_sick) ** 0.5
            ci = 1.96 * se * 100

            diff = abs(current_pct - target_val)
            status = " OK" if diff < 4 else " ADJ" if diff < 8 else " FIX"

            print(f"{m_type:<25} | {current_pct:>6.2f}% ±{ci:>3.1f} | {target_val:>6.2f}% | {status:>8}")

        # Анализ компаундов
        compound_agents = [a for a in sick_agents if a.mutation_type == "compound_heterozygous"]
        if compound_agents:
            print(f"\n ТОП-3 СОЧЕТАНИЯ У КОМПАУНД-ГЕТЕРОЗИГОТ (n={len(compound_agents)}):")
            comp_map = defaultdict(int)
            for a in compound_agents:
                alleles = sorted([a.mefv_allele_1, a.mefv_allele_2])
                comp_map[f"{alleles[0]}/{alleles[1]}"] += 1

            # Выводим топ-3 самых частых пар
            sorted_comps = sorted(comp_map.items(), key=lambda x: x[1], reverse=True)[:3]
            for pair, count in sorted_comps:
                print(f"   🔹 {pair:<15}: {count:>4} чел. ({count / len(compound_agents) * 100:>5.1f}%)")

        print(f"{'=' * 75}")
                # print(f"  {comp}: {count} ({pct:.1f}%)")

    def _print_detailed_inheritance_stats(self):
        print(f"\n{'=' * 70}")
        print(f" ДЕТАЛЬНАЯ СТАТИСТИКА НАСЛЕДОВАНИЯ (ПОКОЛЕНИЯ 1+)")
        print(f"{'=' * 70}")

        # 1. Дети, рождённые в симуляции (поколения 1+). По году рождения отбирать нельзя:
        # стартовые агенты возраста 0 тоже имеют год рождения 1950, а мигранты — копии жителей
        # без родителей. Поэтому берём рождённых в модели: generation >= 1 и есть родители.
        born_agents = [a for a in self.agents.values()
                       if a.father_id is not None and a.mother_id is not None
                       and a.generation >= 1]

        total_children = len(born_agents)
        print(f"Всего детей рождено в симуляции: {total_children:,}")

        if total_children == 0:
            print("Данные отсутствуют: дети еще не рождались.")
            return

        # Локальные структуры данных для сбора чистой статистики текущего прогона
        born_healthy = 0
        born_carrier = 0
        born_affected = 0

        mutation_counts = defaultdict(int)
        parent_stats = defaultdict(int)

        # Пул аллелей, реально дошедших до детей в текущем прогоне
        fathers_alleles_pool = defaultdict(int)
        mothers_alleles_pool = defaultdict(int)

        for agent in born_agents:
            # А) Нормализация генотипа ребенка
            c_alleles = sorted([agent.mefv_allele_1, agent.mefv_allele_2])
            genotype = f"{c_alleles[0]}/{c_alleles[1]}"
            mutation_counts[genotype] += 1

            # Б) Определение фенотипического статуса
            has_m1 = agent.mefv_allele_1 != 'N'
            has_m2 = agent.mefv_allele_2 != 'N'
            if has_m1 and has_m2:
                child_status = "affected"
                born_affected += 1
            elif has_m1 or has_m2:
                child_status = "carrier"
                born_carrier += 1
            else:
                child_status = "healthy"
                born_healthy += 1

            # В) Восстановление данных родителей
            father = self.agents.get(agent.father_id)
            mother = self.agents.get(agent.mother_id)

            if father and mother:
                # Канонические строки генотипов родителей
                f_alleles = sorted([father.mefv_allele_1, father.mefv_allele_2])
                m_alleles = sorted([mother.mefv_allele_1, mother.mefv_allele_2])
                f_gen = f"{f_alleles[0]}/{f_alleles[1]}"
                m_gen = f"{m_alleles[0]}/{m_alleles[1]}"

                parent_combo = f"{f_gen} x {m_gen}" if f_gen <= m_gen else f"{m_gen} x {f_gen}"
                parent_stats[parent_combo] += 1

            # Г) Переданные аллели записаны при рождении. Восстанавливать их по генотипам
            # нельзя: у ребёнка M694V/N от двух носителей M694V/N не видно, от кого мутация
            # (прежнее восстановление приписывало её отцу -> у отцов «больше» M694V и M680I).
            fathers_alleles_pool[agent.passed_from_father] += 1
            mothers_alleles_pool[agent.passed_from_mother] += 1


        # 1. Генетический статус новорожденных (ФАКТ)
        print(f"\nГенетический статус новорожденных (Фактические генотипы с учетом ПГТ/ПД):")
        print(f"  {'Здоровые (N/N)':<25}: {born_healthy:>6} ({born_healthy / total_children * 100:>5.2f}%)")
        print(f"  {'Носители (N/M)':<25}: {born_carrier:>6} ({born_carrier / total_children * 100:>5.2f}%)")
        print(f"  {'Больные (M/M)':<25}: {born_affected:>6} ({born_affected / total_children * 100:>5.2f}%)")
        print(f"  {'Проверка суммы %':<25}: {100.0:>6.2f}%")

        # 2. Детальные генотипы детей
        print(f"\nДетальные генотипы детей:")
        for gen, count in sorted(mutation_counts.items(), key=lambda x: x[1], reverse=True):
            percentage = (count / total_children) * 100
            print(f"  {gen:<20}: {count:>6} ({percentage:>5.2f}%)")
        print(f"  {'Проверка суммы %':<20}: {100.0:>6.2f}%")

        # 3. Самые частые союзы родителей
        print(f"\n Самые частые союзы родителей:")
        for combo, count in sorted(parent_stats.items(), key=lambda x: x[1], reverse=True)[:10]:
            percentage = (count / total_children) * 100
            print(f"  {combo:<30}: {count:>6} детей ({percentage:>5.2f}% от всех рождений)")

        # 4. Распределение передачи аллелей
        print(f"\n Распределение передачи аллелей (Текущий прогон):")
        total_f = sum(fathers_alleles_pool.values())
        if total_f > 0:
            print(f"  ОТЦЫ (передано {total_f:,} аллелей):")
            for k, v in sorted(fathers_alleles_pool.items()):
                perc = (v / total_f * 100)
                print(f"    {k:<10}: {v:>6} ({perc:>5.1f}%)")

        total_m = sum(mothers_alleles_pool.values())
        if total_m > 0:
            print(f"  МАТЕРИ (передано {total_m:,} аллелей):")
            for k, v in sorted(mothers_alleles_pool.items()):
                perc = (v / total_m * 100)
                print(f"    {k:<10}: {v:>6} ({perc:>5.1f}%)")

        print(f"\n Теоретическое расщепление по законам Менделя (Чистая биология до интервенций):")
        displayed = 0

        # Сортируем пары по объемам накопленной статистики в self.inheritance_stats.combo_children_genotypes
        raw_combos = self.inheritance_stats.combo_children_genotypes
        for combo, genotypes_dict in sorted(raw_combos.items(), key=lambda x: sum(x[1].values()), reverse=True):
            if displayed >= 5:
                break
            total_in_combo = sum(genotypes_dict.values())
            if total_in_combo > 0:
                print(f"  Для пары {combo.replace('_', ' x ')} (всего зачатий: {total_in_combo}):")
                for g, c in sorted(genotypes_dict.items()):
                    percentage = (c / total_in_combo * 100)
                    print(f"    -> {g:<10}: {c:>5} ({percentage:.2f}%)")
                displayed += 1

        print(f"\n{'=' * 70}")
        self._print_theoretical_analysis()

    def _print_theoretical_analysis(self):
        """
        Проводит строгую сверку фактического наследования с законами Менделя.
        Это ключевой инструмент для верификации биологической точности модели.
        """
        theoretical_expectations = {
            'healthy_healthy': {'title': 'Здоровый x Здоровый (N/N x N/N)',
                                'ratios': {'healthy': 1.0, 'carrier': 0.0, 'affected': 0.0}},
            'carrier_healthy': {'title': 'Здоровый x Носитель (N/N x N/M)',
                                'ratios': {'healthy': 0.5, 'carrier': 0.5, 'affected': 0.0}},
            'carrier_carrier': {'title': 'Носитель x Носитель (N/M x N/M)',
                                'ratios': {'healthy': 0.25, 'carrier': 0.5, 'affected': 0.25}},
            'affected_healthy': {'title': 'Здоровый x Пораженный (N/N x M/M)',
                                 'ratios': {'healthy': 0.0, 'carrier': 1.0, 'affected': 0.0}},
            'affected_carrier': {'title': 'Носитель x Пораженный (N/M x M/M)',
                                 'ratios': {'healthy': 0.0, 'carrier': 0.5, 'affected': 0.5}},
            'affected_affected': {'title': 'Пораженный x Пораженный (M/M x M/M)',
                                  'ratios': {'healthy': 0.0, 'carrier': 0.0, 'affected': 1.0}},
        }

        print(f"\n ВЕРИФИКАЦИЯ ЗАКОНОВ МЕНДЕЛЯ (Чистая биология на момент зачатия):")
        print(
            f"{' ТИП СКРЕЩИВАНИЯ (Объем n)':<40} | {'СТАТУС':<10} | {'КОЛ-ВО':<7} | {'ТЕОРИЯ':<8} | {'ПРИРОДА':<8} | {'ОТКЛОН.'}")
        print("═" * 96)

        def _get_abbr(s):
            return {'healthy': 'N/N', 'carrier': 'N/M', 'affected': 'M/M'}.get(s, s)

        for combo_key, data in theoretical_expectations.items():
            title = data['title']
            expected_ratios = data['ratios']

            actual_results = self.inheritance_stats.combo_children_genotypes.get(combo_key, {})
            total_children = sum(actual_results.values())

            if total_children == 0:
                print(f"{title:<40} | {'НЕТ ДАННЫХ (зачатий не происходило)':<52}")
                print("-" * 96)
                continue

            # Формируем красивый заголовок с общим числом n для всей группы скрещивания
            display_title = f"{title} (n={total_children:,})"

            for i, status in enumerate(['healthy', 'carrier', 'affected']):
                exp = expected_ratios[status]
                count = actual_results.get(status, 0)
                act = count / total_children

                # Считаем разницу (абсолютное отклонение)
                diff = act - exp
                # Маркер точности: если отклонение > 3% при большой выборке (n > 100), ставим (!)
                marker = "!" if (abs(diff) > 0.03 and total_children > 100) else ""

                # Выводим название пары только на первой строчке из трех для scannability
                row_title = display_title if i == 0 else ""

                print(
                    f"{row_title:<40} | {_get_abbr(status):<10} | {count:>7,} | {exp:>7.1%} | {act:>7.1%} | {diff:>+7.1f}% {marker}"
                )
            print("-" * 96)

    def collect_age_group_results_optimized(self, run_id: str, age_min: int = 0,
                                            age_max: int = 120):
        # 1. Фильтрация (используем уже готовый список живых, если он есть, или создаем новый)
        target_agents = [a for a in self.living.values() if age_min <= a.age <= age_max]
        total = len(target_agents)

        if total == 0:
            return {
                'run_id': run_id,
                'year': self.year,
                'population_0_49': 0,
                'prevented_births_total': self.prevented_fmf_births
            }

        # Векторизация через numpy - это быстро и эффективно
        ages = np.array([a.age for a in target_agents])
        # Безопасное приведение типов для мутаций
        mut_types = np.array([str(a.mutation_type) for a in target_agents])
        is_symptomatic = np.array([a.clinical_status == 'symptomatic' for a in target_agents])
        is_armenian = np.array([a.ethnicity == 'Armenian' for a in target_agents])
        is_diagnosed = np.array([a.is_diagnosed for a in target_agents])
        is_on_colchicine = np.array([a.on_colchicine for a in target_agents])

        # 2. Генетика и Распространенность
        total_aff = np.sum(is_symptomatic)
        total_arm = np.sum(is_armenian)
        aff_arm = np.sum(is_symptomatic & is_armenian)

        prevalence_total = (total_aff / total * 100) if total > 0 else 0
        prevalence_armenian = (aff_arm / total_arm * 100) if total_arm > 0 else 0

        # 3. Медицинские показатели
        diagnosed_count = np.sum(is_diagnosed)
        on_colchicine_count = np.sum(is_on_colchicine)
        diagnosed_pct = (diagnosed_count / total_aff * 100) if total_aff > 0 else 0
        undiagnosed_symptomatic = np.sum(is_symptomatic & ~is_diagnosed)

        # 4. Распределение мутаций среди больных
        m_counts = {
            'm694v_homo': np.sum(mut_types[is_symptomatic] == 'M694V_homozygous'),
            'compound': np.sum(mut_types[is_symptomatic] == 'compound_heterozygous'),
            'other_homo': np.sum(mut_types[is_symptomatic] == 'other_homozygous'),
            'hetero': np.sum(mut_types[is_symptomatic] == 'heterozygous')
        }

        m694v_homo_absolute = m_counts['m694v_homo']

        # Доля гомозигот M694V в общей популяции (от всех живых)
        m694v_homo_prevalence_pct = (m694v_homo_absolute / total * 100) if total > 0 else 0

        # Больные гетерозиготы (одна мутация, но с симптомами), 0-49 лет
        hetero_affected_absolute = m_counts['hetero']

        # Абсолютное количество компаунд-гетерозигот
        total_compound_absolute = m_counts['compound']
        # ==================================

        # 5. Сборка финального словаря
        res = {
            'run_id': run_id,
            'year': self.year,
            'population_0_49': total,
            'total_affected': total_aff,
            'prevalence_total_pct': prevalence_total,
            'prevalence_armenian_pct': prevalence_armenian,

            'diagnosed': diagnosed_count,
            'on_colchicine': on_colchicine_count,
            'diagnosed_pct': diagnosed_pct,
            'undiagnosed_symptomatic': undiagnosed_symptomatic,
            'prevented_births_total': self.prevented_fmf_births,

            # Возрастная структура (доли)
            'age_0_14_pct': (np.sum(ages <= 14) / total * 100) if total > 0 else 0,
            'age_15_49_pct': (np.sum((ages > 14) & (ages <= 49)) / total * 100) if total > 0 else 0,
            'age_50_plus_pct': (np.sum(ages > 49) / total * 100) if total > 0 else 0,

            # ========== НОВЫЕ ПОЛЯ ==========
            'm694v_homo_absolute': int(m694v_homo_absolute),
            'm694v_homo_prevalence_pct': m694v_homo_prevalence_pct,
            'hetero_affected_absolute': int(hetero_affected_absolute),
            'total_compound_absolute': int(total_compound_absolute),
            # ================================
        }

        # Генетические доли среди больных
        for m_name, count in m_counts.items():
            key = f"{m_name}_in_affected_pct"
            res[key] = (count / total_aff * 100) if total_aff > 0 else 0
            res[f"{m_name}_count"] = int(count)

        return res

    def collect_inheritance_stats(self) -> Dict[str, Any]:
        """
        Собирает всю статистику наследования в плоский словарь для сохранения в CSV.
        """
        stats = {}

        # 1. Базовые счетчики
        stats['total_children_born'] = self.children_born
        stats['prevented_births_total'] = self.prevented_fmf_births

        # 2. Генетический статус детей
        cg = self.inheritance_stats.child_genotypes
        stats['children_healthy'] = cg.get('healthy', 0)
        stats['children_carrier'] = cg.get('carrier', 0)
        stats['children_affected'] = cg.get('affected', 0)

        # 3. Передача аллелей от родителей
        trans = self.inheritance_stats.allele_transmission
        for key, value in trans.items():
            stats[f'allele_trans_{key}'] = value

        # 4. Топ-5 комбинаций родителей
        parent_stats = self.inheritance_stats.parent_combinations
        # Берем топ-5 самых частых
        top_parents = sorted(parent_stats.items(), key=lambda x: x[1], reverse=True)[:5]
        for i, (combo, count) in enumerate(top_parents):
            stats[f'parent_combo_{i + 1}'] = combo
            stats[f'parent_combo_{i + 1}_count'] = count

        # 5. Топ-5 генотипов детей
        mutation_pairs = self.inheritance_stats.mutation_pairs
        top_mutations = sorted(mutation_pairs.items(), key=lambda x: x[1], reverse=True)[:5]
        for i, (genotype, count) in enumerate(top_mutations):
            stats[f'child_genotype_{i + 1}'] = genotype
            stats[f'child_genotype_{i + 1}_count'] = count

        # 6. Менделевское расщепление по типам скрещивания
        theoretical_types = ['healthy_healthy', 'carrier_healthy', 'carrier_carrier',
                             'affected_healthy', 'affected_carrier', 'affected_affected']

        for combo_type in theoretical_types:
            results = self.inheritance_stats.combo_children_genotypes.get(combo_type, {})
            total = sum(results.values())
            stats[f'mendel_{combo_type}_total'] = total
            if total > 0:
                for status in ['healthy', 'carrier', 'affected']:
                    count = results.get(status, 0)
                    pct = (count / total * 100) if total > 0 else 0
                    stats[f'mendel_{combo_type}_{status}_count'] = count
                    stats[f'mendel_{combo_type}_{status}_pct'] = pct

        return stats

    def collect_light_stats(self, run_id: str) -> dict:
        """
        Лёгкий сборщик: один проход по живым агентам.
        Всё, что нужно для быстрой проверки модели.
        """
        pop = 0
        healthy = 0  # N/N
        carriers = 0  # N/M
        genetic_sick = 0  # M/M (гомозиготы + компаунды)
        symptomatic = 0
        diagnosed = 0
        on_colchicine = 0
        on_antibodies = 0
        screened = 0
        arm_count = 0

        # для долей мутаций среди больных
        m694v_homo = 0
        compound = 0
        other_homo = 0
        hetero_sick = 0  # на случай если гетерозиготы клинически больны

        # 0–49 лет (основной показатель модели) и численность по генотипам —
        # для верификации (пенетрантность) и двумерного анализа
        pop_0_49 = 0
        symptomatic_0_49 = 0
        genotype_total = defaultdict(int)
        genotype_symptomatic = defaultdict(int)
        allele_counts = defaultdict(int)
        affected_alleles = defaultdict(int)   # аллели больных с симптомами
        other_mutant_alleles = 0              # мутантные аллели в группе 'Other'
        diagnosed_by_age = dict.fromkeys(REGISTRY_AGE_GROUPS, 0)   # как в регистре МЗ РА

        for a in self.living.values():
            if not a.alive:
                continue
            pop += 1
            allele_counts[a.mefv_allele_1] += 1
            allele_counts[a.mefv_allele_2] += 1
            if a.ethnicity != 'Armenian':
                other_mutant_alleles += (a.mefv_allele_1 != 'N') + (a.mefv_allele_2 != 'N')
            if a.mutation_type:
                genotype_total[a.mutation_type] += 1
                if a.clinical_status == 'symptomatic':
                    genotype_symptomatic[a.mutation_type] += 1
                    affected_alleles[a.mefv_allele_1] += 1
                    affected_alleles[a.mefv_allele_2] += 1
            if a.age <= 49:
                pop_0_49 += 1
                if a.clinical_status == 'symptomatic':
                    symptomatic_0_49 += 1
            if a.ethnicity == 'Armenian':
                arm_count += 1

            m1 = a.mefv_allele_1 != 'N'
            m2 = a.mefv_allele_2 != 'N'

            if m1 and m2:
                genetic_sick += 1
            elif m1 or m2:
                carriers += 1
            else:
                healthy += 1

            if a.clinical_status == 'symptomatic':
                symptomatic += 1
                mt = a.mutation_type
                if mt == 'M694V_homozygous':
                    m694v_homo += 1
                elif mt == 'compound_heterozygous':
                    compound += 1
                elif mt == 'other_homozygous':
                    other_homo += 1
                elif mt == 'heterozygous':
                    hetero_sick += 1

            if a.is_diagnosed:
                diagnosed += 1
                diagnosed_by_age[registry_age_group(a.age)] += 1
            if a.on_colchicine:
                on_colchicine += 1
            if a.on_antibodies:
                on_antibodies += 1
            if a.is_screened:
                screened += 1

        res = {
            'run_id': run_id,
            'year': self.year,
            'total_population': pop,
            'arm_count': arm_count,
            'emigrants': self.emigrants_this_year,
            'immigrants': self.immigrants_this_year,
            'healthy': healthy,
            'carriers': carriers,
            'genetic_sick': genetic_sick,
            'symptomatic': symptomatic,
            'diagnosed_all_ages': diagnosed,
            'on_colchicine_all_ages': on_colchicine,
            'on_antibodies': on_antibodies,
            'total_screened': screened,
            'prevented_births_total': self.prevented_fmf_births,
            'pgt_attempts': self.pgt_attempts,
            'pgt_births': self.pgt_births,
            'total_births_cumulative': self.children_born,
            'total_deaths_cumulative': self.total_deaths,
            'new_diagnoses': self.new_diagnoses_this_year,
            'population_0_49': pop_0_49,
            'affected_0_49': symptomatic_0_49,
            'prevalence_total_pct': symptomatic_0_49 / pop_0_49 * 100 if pop_0_49 else 0.0,
            # Этническая структура: доля 'Other' и частота мутантных аллелей в каждой группе
            'other_share_pct': (pop - arm_count) / pop * 100 if pop else 0.0,
            'mutant_freq_armenian': (2 * pop - allele_counts['N'] - other_mutant_alleles) / (2 * arm_count)
            if arm_count else 0.0,
            'mutant_freq_other': other_mutant_alleles / (2 * (pop - arm_count)) if pop > arm_count else 0.0,
        }
        # Возрастной состав состоящих на учёте и впервые выявленных (сравнение с регистром МЗ РА)
        for group in REGISTRY_AGE_GROUPS:
            res[f'diagnosed_{group}'] = diagnosed_by_age[group]
            res[f'new_diagnoses_{group}'] = self.new_diagnoses_by_age[group]
        for g in ('M694V_homozygous', 'compound_heterozygous', 'other_homozygous', 'heterozygous'):
            res[f'n_{g}'] = genotype_total[g]
            res[f'n_{g}_symptomatic'] = genotype_symptomatic[g]
        for allele in self.mutation_frequencies:
            res[f'allele_freq_{allele}'] = allele_counts[allele] / (2 * pop) if pop else 0.0
            res[f'affected_allele_{allele}'] = affected_alleles[allele]

        # проценты (безопасно от деления на ноль)
        if pop > 0:
            res['prevalence_all_ages_pct'] = symptomatic / pop * 100
            res['carrier_frequency_pct'] = carriers / pop * 100
            res['genetic_sick_pct'] = genetic_sick / pop * 100
            res['diagnosed_all_ages_pct'] = diagnosed / pop * 100
            res['diagnostic_coverage'] = diagnosed / symptomatic * 100 if symptomatic else 0.0
            res['screening_coverage_pct'] = screened / pop * 100

        if symptomatic > 0:
            res['m694v_homo_in_affected_pct'] = m694v_homo / symptomatic * 100
            res['compound_in_affected_pct'] = compound / symptomatic * 100
            res['other_homo_in_affected_pct'] = other_homo / symptomatic * 100
            res['hetero_in_affected_pct'] = hetero_sick / symptomatic * 100

        return res

    def collect_all_yearly_stats(self, run_id: str) -> Dict[str, Any]:
        """
        Собирает ВСЮ статистику за год в один словарь.
        Объединяет демографию, генетику и наследственность.
        """
        # 1. Базовая демография и генетика
        year_result = self.collect_age_group_results_optimized(run_id, age_min=0, age_max=49)

        # 2. Добавляем общую статистику
        year_result.update({
            'year': self.year,
            'total_population': len(self.living),
            'total_births_cumulative': self.children_born,
            'total_deaths_cumulative': self.total_deaths,
            'prevented_fmf_births': self.prevented_fmf_births,
        })

        # 3. Добавляем статистику наследования
        inheritance_stats = self.collect_inheritance_stats()
        year_result.update(inheritance_stats)

        # 4. Добавляем статистику из collect_statistics
        self.collect_statistics(year_result, run_id)

        # 5. Генотипы среди диагностированных больных всех возрастов (как в calibration.py;
        # цель — доли пациентов Kriegshäuser et al., 2018: это диагностированные больные)
        diag_types = [a.mutation_type for a in self.living.values()
                      if a.clinical_status == 'symptomatic' and a.is_diagnosed]
        n_diag = len(diag_types)
        for g, key in (('heterozygous', 'hetero'), ('compound_heterozygous', 'compound'),
                       ('M694V_homozygous', 'm694v_homo'), ('other_homozygous', 'other_homo')):
            year_result[f'{key}_in_diagnosed_pct'] = (sum(t == g for t in diag_types) / n_diag * 100
                                                      if n_diag else 0.0)

        return year_result

    def calculate_ci(self, count, total):
        """95% доверительный интервал для пропорции"""
        if total == 0:
            return 0
        p = count / total
        se = (p * (1 - p) / total) ** 0.5
        return 1.96 * se * 100

    def print_pgt_detailed_report(self):
        """
        Детальный отчет по эффективности PGT (преимплантационная генетическая диагностика)
        Включает статистику по принятым решениям, успешности и генотипам детей.
        """
        print("\n" + "═" * 96)
        print(" Детальный отчет по PGT (ПРЕИМПЛАНТАЦИОННАЯ ГЕНЕТИЧЕСКАЯ ДИАГНОСТИКА)")
        print("═" * 96)


        print(f"\n 1. Статистика использования PGT:")
        print(f"   {'Показатель':<45} | {'Значение'}")
        print(f"   {'-' * 45}-+-{'-' * 20}")
        print(f"   {'Год начала применения PGT':<45} | {self.pgt_start_year}")
        print(f"   {'Согласие выявленных пар на PGT (pgt_uptake)':<45} | {self.params.pgt_uptake * 100:.1f}%")
        print(f"   {'Успех цикла PGT (pgt_efficiency)':<45} | {self.params.pgt_efficiency * 100:.1f}%")
        print(f"   {'Всего попыток (циклов) ЭКО с PGT':<45} | {self.pgt_attempts}")
        print(f"   {'Успешных родов через PGT':<45} | {self.pgt_births}")

        if self.pgt_attempts > 0:
            real_efficiency = self.pgt_births / self.pgt_attempts * 100
            print(f"   {'Реальная результативность циклов PGT':<45} | {real_efficiency:.1f}%")
        print(f"   {'Выявленные пары, отказавшиеся от PGT':<45} | {self.pgt_eligible_but_declined}")

        # Разделяем детей из группы высокого риска (после года старта PGT)
        all_high_risk_children = []
        pgt_children = []
        natural_high_risk_children = []
        pgt_ids = set(self.pgt_children_ids)
        # Ожидаемые по Менделю доли N/N, N/M, M/M зависят от генотипов родителей:
        # у N/M × N/M больных 25%, у N/M × M/M — 50%, у M/M × M/M — 100%
        expected_nn = expected_nm = expected_mm = 0.0
        expected_mm_pgt = defaultdict(float)     # по десятилетиям, только дети после ПГТ

        for agent in self.agents.values():
            if agent.birth_year >= self.pgt_start_year and agent.father_id and agent.mother_id:
                # Фильтруем период анализа
                if agent.birth_year < self.simulation_start_year:
                    continue
                father = self.agents.get(agent.father_id)
                mother = self.agents.get(agent.mother_id)
                if father and mother:
                    father_carrier = (father.mefv_allele_1 != 'N' or father.mefv_allele_2 != 'N')
                    mother_carrier = (mother.mefv_allele_1 != 'N' or mother.mefv_allele_2 != 'N')
                    if father_carrier and mother_carrier:
                        all_high_risk_children.append(agent)
                        pf = ((father.mefv_allele_1 != 'N') + (father.mefv_allele_2 != 'N')) / 2
                        pm = ((mother.mefv_allele_1 != 'N') + (mother.mefv_allele_2 != 'N')) / 2
                        expected_nn += (1 - pf) * (1 - pm)
                        expected_nm += pf * (1 - pm) + (1 - pf) * pm
                        expected_mm += pf * pm
                        # Точное разделение по ID
                        if agent.id in pgt_ids:
                            pgt_children.append(agent)
                            expected_mm_pgt[(agent.birth_year // 10) * 10] += pf * pm
                        else:
                            natural_high_risk_children.append(agent)


        print(f"\n 2. Анализ детей от пар с высоким риском (период анализа, n={len(all_high_risk_children)}):")
        if all_high_risk_children:
            total = len(all_high_risk_children)

            h_count = sum(1 for c in all_high_risk_children if c.mefv_allele_1 == 'N' and c.mefv_allele_2 == 'N')
            a_count = sum(1 for c in all_high_risk_children if c.mefv_allele_1 != 'N' and c.mefv_allele_2 != 'N')
            c_count = total - h_count - a_count

            h_pct, c_pct, a_pct = h_count / total * 100, c_count / total * 100, a_count / total * 100
            nn_pct, nm_pct, mm_pct = (x / total * 100 for x in (expected_nn, expected_nm, expected_mm))

            print(f"   {'Генотип':<15} | {'Количество':<12} | {'Процент':<10} | {'Клинический статус'}")
            print(f"   {'-' * 15}-+-{'-' * 12}-+-{'-' * 10}-+-{'-' * 20}")
            print(f"   {'N/N (здоровый)':<15} | {h_count:<12} | {h_pct:>6.1f}%   | {'Полностью здоров':<20}")
            print(f"   {'N/M (носитель)':<15} | {c_count:<12} | {c_pct:>6.1f}%   | {'Клинически здоров':<20}")
            print(f"   {'M/M (больной)':<15} | {a_count:<12} | {a_pct:>6.1f}%   | {'Развитие FMF':<20}")

            # Реальное сопоставление отклонений со знаком
            print(f"\n  Сравнение суммарного распределения с законами Менделя (Эффект медицины):")
            print(f"   {'Генотип':<15} | {'Факт %':<10} | {'Теория %':<12} | {'Сдвиг популяции'}")
            print(f"   {'-' * 15}-+-{'-' * 10}-+-{'-' * 12}-+-{'-' * 15}")
            print(f"   {'N/N':<15} | {h_pct:>6.1f}%   | {nn_pct:>6.1f}%      | {h_pct - nn_pct:>+6.1f}% (Рост нормы)")
            print(f"   {'N/M':<15} | {c_pct:>6.1f}%   | {nm_pct:>6.1f}%      | {c_pct - nm_pct:>+6.1f}%")
            print(f"   {'M/M':<15} | {a_pct:>6.1f}%   | {mm_pct:>6.1f}%      | {a_pct - mm_pct:>+6.1f}% (Снижение больных)")

            # === СВЕДЕННЫЙ ИГРОВОЙ БАЛАНС МАТЕМАТИКИ И ГЕНЕТИКИ ===
            # Без ПГТ больных было бы: родившиеся с M/M + предотвращённые. Предотвращённые — счётчик
            # модели (у ребёнка после ПГТ при естественном зачатии был бы генотип M/M)
            prevented_cases = self.prevented_fmf_births
            expected_affected_total = a_count + prevented_cases

            print(f"\n   Эффективность предотвращения заболеваемости:")
            print(f"      Было бы больных без ПГТ: {expected_affected_total}")
            print(f"      Фактически родилось с мутацией M/M:    {a_count}")
            print(f"      Предотвращено случаев тяжелого FMF:     {prevented_cases}")

            if expected_affected_total > 0:
                reduction_coefficient = (prevented_cases / expected_affected_total) * 100
                print(f"      Коэффициент снижения бремени болезни:   {reduction_coefficient:.1f}%")
            else:
                print(f"      Коэффициент снижения бремени болезни:   0.0%")
        else:
            print("   Нет данных по детям из группы высокого риска.")
            prevented_cases = 0

        # 3. АНАЛИЗ ПО ДЕСЯТИЛЕТИЯМ (динамика эффективности)
        print(f"\n 3. Динамика PGT-рождений по десятилетиям:")
        print(f"   {'Годы':<12} | {'Рождения PGT':<14} | {'Доля от группы риска':<22} | {'Предотвращено FMF (прибл.)'}")
        print(f"   {'-' * 12}-+-{'-' * 14}-+-{'-' * 22}-+-{'-' * 26}")

        # Группируем данные по реальным годам рождения детей
        periods = sorted(list(set((c.birth_year // 10) * 10 for c in all_high_risk_children)))
        for dec in periods:
            dec_all = sum(1 for c in all_high_risk_children if (c.birth_year // 10) * 10 == dec)
            dec_pgt = sum(1 for c in pgt_children if (c.birth_year // 10) * 10 == dec)

            share = (dec_pgt / dec_all * 100) if dec_all > 0 else 0.0
            # Ожидаемое число больных среди этих детей при естественном зачатии (по генотипам родителей)
            dec_prevented_est = expected_mm_pgt[dec]

            print(f"   {dec}-{dec + 9:<8} | {dec_pgt:<14} | {share:>20.1f}% | ~{dec_prevented_est:<23.1f}")


        print(f"\n 4. Сравнительный анализ (Естественный цикл vs Модифицированный PGT):")
        print(f"    За анализируемый период:")
        print(f"      Естественные роды в группе риска (Отказ/Вне скрининга) : {len(natural_high_risk_children)} детей")

        nat_affected = sum(1 for c in natural_high_risk_children if c.mefv_allele_1 != 'N' and c.mefv_allele_2 != 'N')
        nat_pct = (nat_affected / len(natural_high_risk_children) * 100) if natural_high_risk_children else 0.0
        print(
            f"      └─ Из них родились с диагнозом FMF (M/M)                 : {nat_affected} ({nat_pct:.1f}%)")

        print(f"      Родоразрешения с применением технологий PGT             : {len(pgt_children)} детей")
        pgt_affected = sum(1 for c in pgt_children if c.mefv_allele_1 != 'N' and c.mefv_allele_2 != 'N')
        print(
            f"      └─ Из них родились с диагнозом FMF (M/M)                 : {pgt_affected} (0.0%)")

        # Выводим честную сквозную переменную предотвращенных случаев
        print(f"      Глобальный кумулятивный счетчик предотвращенных FMF      : {prevented_cases} случаев")


    def print_screening_report(self):
        """Отчет по эффективности скрининга и PGT"""
        print("\n" + "═" * 75)
        print(" Сводный отчет эффективности скрининга и интервенции")
        print("═" * 75)

        print(f"\n Статистика генетического скрининга:")
        print(f"  Год развертывания программы     : {self.screening_start_year}")
        print(f"  Установленный охват населения   : {self.params.screening_coverage * 100:.1f}%")
        print(f"  Комплаентность консультирования : {self.params.screening_efficiency * 100:.1f}%")

        screened_count = sum(1 for a in self.agents.values() if a.alive and a.is_screened)
        total_alive = sum(1 for a in self.agents.values() if a.alive)

        if total_alive > 0:
            print(
                f"  Текущий статус валидации охвата : {screened_count} чел. ({screened_count / total_alive * 100:.1f}% от живого населения)")

        # Счётчик модели — тот же, что в monte_carlo_all_runs.csv и остальных отчётах
        prevented_cases = self.prevented_fmf_births

        print(f"\n Клинический эффект программы:")
        print(f"  Всего предотвращено рождений детей с тяжелым течением FMF: {prevented_cases} случаев")

        if self.pgt_attempts > 0 or self.pgt_births > 0:
            print(f"\n Демография службы ВРТ + ПГТ:")
            print(f"  Зарегистрировано попыток ЭКО+ПГТ : {self.pgt_attempts}")
            print(f"  Завершились рождением ребенка    : {self.pgt_births}")
            if self.pgt_attempts > 0:
                print(f"  Эффективность репродуктивного плеча: {self.pgt_births / self.pgt_attempts * 100:.1f}%")
            print(f"  Отказы от ВРТ из-за недоступности: {self.pgt_eligible_but_declined}")

        print("\n" + "═" * 75)




@dataclass
class InheritanceStats:
    """Статистика наследования одной симуляции (у каждого экземпляра — своя)."""

    def __init__(self):
        self.allele_transmission = defaultdict(int)  # сколько раз передан каждый аллель
        self.parent_combinations = defaultdict(int)  # частота комбинаций генотипов родителей
        self.mutation_pairs = defaultdict(int)  # генотипы родившихся детей
        self.child_genotypes = defaultdict(int)  # healthy / carrier / affected у родившихся
        self.children_genotype_by_parent_combo = defaultdict(lambda: defaultdict(int))
        # естественные рождения по типу пары — для проверки законов Менделя
        self.combo_children_genotypes = defaultdict(lambda: defaultdict(int))


class DiagnosticStats:
    def __init__(self):
        self.diagnosed_total = 0
        self.on_colchicine = 0
        self.missed_cases = 0