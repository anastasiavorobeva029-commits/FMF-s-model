import dataclasses
from dataclasses import dataclass, field
from typing import Dict


@dataclass
class ModelParams:
    """
    Все параметры и допущения модели FMF в одном месте.

    Первые 9 полей задают сценарий (см. scenario_1/2/3). Остальные — общие для всех
    сценариев допущения модели; меняются только при калибровке или в анализе
    чувствительности.
    """

    # ================= ПАРАМЕТРЫ СЦЕНАРИЯ =================
    ethnic_assortativity: float          # доля браков внутри своего этноса (целевая для сценария)
    do_diagnosing: bool                  # работает ли системная клиническая диагностика
    use_screening: bool                  # есть ли программа генетического скрининга
    use_pgt: bool                        # доступна ли преимплантационная диагностика (PGT)
    pgt_efficiency: float                # вероятность успеха PGT (здоровый эмбрион и беременность)
    screening_coverage: float            # доля пар (и больных), до которых доходит программа скрининга
    screening_efficiency: float          # чувствительность скрининга: доля выявленных среди охваченных
    fertility_recovery: float            # доля снижения фертильности, которую снимает эффективное лечение
    ethnic_distribution: dict            # целевой этнический состав новорождённых

    # ---- параметры сценария со значением по умолчанию ----
    name: str = 'custom'                 # название сценария (пишется в колонку scenario результатов)
    pgt_uptake: float = 0.0              # доля выявленных пар высокого риска, выбирающих PGT
    bio_access_prob: float = 0.0         # годовая вероятность получить биопрепарат при резистентности

    # ================= ВРЕМЯ =================
    systemic_diagnosis_start_year: int = 1990
    screening_start_year: int = 2010
    pgt_start_year: int = 2018
    # Колхицин начали применять при периодической болезни в 1972 г. Диагноз можно
    # получить и раньше, но лечение (и проявление резистентности) — только с этого года.
    colchicine_start_year: int = 1972
    # Точка расхождения сценариев. До этого года ВСЕ сценарии живут по историческим
    # значениям (= сценарий 1). С этого года социальные параметры (ассортативность,
    # этнический состав) плавно переходят к значениям сценария за social_transition_years,
    # а параметры лечения (fertility_recovery, bio_access_prob) действуют сразу.
    intervention_start_year: int = 2010
    social_transition_years: int = 30

    # ================= ЗАПУСК =================
    # 6 прогонов × половина популяции = та же точность средних, что 3 прогона × полная популяция
    num_runs: int = 6
    # Половина населения Армении 1950 г. (1_347_200 / 2). Масштаб 1:2 — абсолютные числа × 2.
    # Для пробного запуска — 10_000.
    initial_population_size: int = 673_600

    # ================= ДЕМОГРАФИЯ =================
    max_age_limit: int = 85
    # Число рождений и смертей каждый год точно следует официальным коэффициентам
    # (birth_rate / death_rate на 1000 населения). Возрастные множители ниже задают
    # только РАСПРЕДЕЛЕНИЕ рождений и смертей по возрастам, а не их общее число.
    # Минимальный интервал между родами, лет
    birth_cooldown: int = 2
    # Репродуктивный возраст женщин
    female_reproductive_age_min: int = 18
    female_reproductive_age_max: int = 45
    # Возраст мужчин, ищущих пару
    male_partner_age_min: int = 18
    male_partner_age_max: int = 60
    # Возраст мужчин при формировании стартовых пар 1950 г.
    initial_male_partner_age_max: int = 50
    # Множитель вероятности рождения в зависимости от числа детей в семье
    children_penalty: dict = field(default_factory=lambda: {0: 1.0, 1: 1.0, 2: 0.8, 3: 0.4})
    children_penalty_more: float = 0.1     # 4 и больше детей
    # Вероятность создать пару за год: max(min, base - (возраст - 25) * slope)
    partnership_prob_base: float = 0.3
    partnership_prob_age_slope: float = 0.01
    partnership_prob_min: float = 0.1
    partnership_prob_ref_age: int = 25
    # Сколько кандидаток проверяется (чтобы не создать пару сиблингов)
    partner_search_attempts: int = 5
    # Возрастные множители годовой смертности
    death_weight_infant: float = 2.0       # < 1 года
    death_weight_child: float = 0.15       # 1–14
    death_weight_adult: float = 0.3        # 15–44
    death_weight_middle: float = 1.2       # 45–64
    death_weight_old_base: float = 2.5     # 65+: base + (возраст-65)/(max-65) * slope
    death_weight_old_slope: float = 4.0

    # ================= СОЦИАЛЬНОЕ ПОВЕДЕНИЕ =================
    # Пересмотр стратегии брака взрослыми (18–60 лет)
    mating_revision_prob: float = 0.01
    mating_switch_rate: float = 0.05
    mating_cohort_shift_max: float = 0.2   # максимальный сдвиг к экзогамии у молодых когорт
    mating_cohort_shift_divisor: float = 100.0
    mating_revision_age_min: int = 18
    mating_revision_age_max: int = 60
    # Стратегия брака ребёнка
    mixed_parents_exogamy_bonus: float = 0.1
    year_exogamy_effect_divisor: float = 1000.0
    year_exogamy_effect_max: float = 0.15
    child_endogamy_min: float = 0.05
    child_endogamy_max: float = 0.95

    # ================= ГЕНЕТИКА =================
    # Частоты аллелей MEFV у армян в 1950 г.
    allele_frequencies: dict = field(default_factory=lambda: {
        'N': 0.90427, 'M694V': 0.0437, 'V726A': 0.0292,
        'M680I': 0.0192, 'R761H': 0.00363
    })

    # ================= КЛИНИКА =================
    # Годовая вероятность появления симптомов по генотипу
    onset_prob: dict = field(default_factory=lambda: {
        'M694V_homozygous': 0.025,
        'compound_heterozygous': 0.051,
        'heterozygous': 0.00045,
        'other_homozygous': 0.005,
    })
    # Снижение вероятности появления симптомов с возрастом
    onset_age_young_max: int = 25          # до 25 лет — множитель 1.0
    onset_age_middle_max: int = 40         # 25–39 — onset_mult_middle, 40+ — onset_mult_late
    onset_mult_middle: float = 0.3
    onset_mult_late: float = 0.11
    # Распределение тяжести [лёгкая, средняя, тяжёлая]
    severity_weights_m694v_homo: list = field(default_factory=lambda: [0.1, 0.3, 0.6])
    severity_weights_compound_m694v: list = field(default_factory=lambda: [0.2, 0.4, 0.4])
    severity_weights_compound_other: list = field(default_factory=lambda: [0.4, 0.4, 0.2])
    severity_weights_other: list = field(default_factory=lambda: [0.6, 0.3, 0.1])
    # Колхицинорезистентность — врождённое свойство болезни: зависит от генотипа
    # (чаще всего у гомозигот M694V), а не от длительности лечения. Разыгрывается один раз
    # при появлении симптомов и проявляется только у получающих колхицин
    # (с colchicine_start_year). Общий уровень откалиброван под ~5% истинной резистентности
    # среди наблюдающихся (диагностированных) пациентов в клиниках Армении; неполный ответ
    # и псевдорезистентность учтены агрегированно через fertility_recovery.
    resistance_prob_by_genotype: dict = field(default_factory=lambda: {
        'M694V_homozygous': 0.15,      # гомозиготы M694V
        'compound_M694V': 0.06,        # компаунд-гетерозиготы с M694V
        'compound_other': 0.015,       # компаунд-гетерозиготы без M694V
        'other': 0.015,                # другие гомозиготы и гетерозиготы
    })
    # Снижение фертильности больной женщины (доля лет, когда беременность невозможна).
    # Эффективное лечение снимает долю fertility_recovery от этого снижения.
    disease_fertility_penalty: float = 0.3
    # Отказа от рождения больного ребёнка и прерывания беременности в модели нет:
    # пары высокого риска либо используют PGT (выбор здорового эмбриона при ЭКО),
    # либо рожают естественным путём.

    # ================= ДИАГНОСТИКА =================
    # Откалибрована по регистру МЗ РА 2012–2024 (сценарий 1 = статус-кво):
    # доля состоящих на учёте (все возрасты) 0,175% -> 0,246% населения.
    # Вероятность системной диагностики = slope * год + intercept (= slope * (год - 1986)),
    # умножается на множители возраста и тяжести. Прежние значения: slope 0.01235,
    # intercept -24.52535, min_prob 0.05, случайная находка 0.02 — давали
    # ~87% диагностированных среди больных (в 2,7 раза больше регистра).
    diagnosis_slope: float = 0.0013
    diagnosis_intercept: float = -2.581616
    diagnosis_min_prob: float = 0.0
    diagnosis_max_prob: float = 0.98
    diagnosis_child_age_max: int = 18
    diagnosis_child_multiplier: float = 1.3
    diagnosis_adult_multiplier: float = 0.8
    # Множители системной диагностики по тяжести
    diagnosis_severity_multiplier: dict = field(default_factory=lambda: {'mild': 0.05, 'moderate': 0.6, 'severe': 1.5})
    # Ежегодная вероятность случайной находки (в любой год, в т.ч. до 1990)
    diagnosis_incidental_prob: float = 0.008
    # У лёгких форм случайная находка реже
    diagnosis_incidental_mild_multiplier: float = 0.1

    # ======================================================
    @staticmethod
    def scenario_1():
        return ModelParams(
            name='scenario_1',
            ethnic_assortativity=0.85,
            do_diagnosing=True,
            use_screening=False,
            screening_coverage=0,
            screening_efficiency=0,
            fertility_recovery=0.5,
            ethnic_distribution={'Armenian': 0.9, 'Other': 0.1},
            use_pgt=False,
            pgt_efficiency=0.0
        )

    @staticmethod
    def scenario_2():
        return ModelParams(
            name='scenario_2',
            ethnic_assortativity=0.75,
            do_diagnosing=True,
            use_screening=True,
            screening_coverage=0.6,
            screening_efficiency=0.3,
            fertility_recovery=0.85,
            ethnic_distribution={'Armenian': 0.8, 'Other': 0.20},
            use_pgt=True,
            pgt_efficiency=0.5,
            pgt_uptake=0.5,
            bio_access_prob=0.05,
        )

    @staticmethod
    def scenario_3():
        return ModelParams(
            name='scenario_3',
            ethnic_assortativity=0.55,
            do_diagnosing=True,
            use_screening=True,
            screening_coverage=0.8,
            screening_efficiency=0.8,
            fertility_recovery=0.95,
            ethnic_distribution={'Armenian': 0.6, 'Other': 0.4},
            use_pgt=True,
            pgt_efficiency=0.85,
            pgt_uptake=0.85,
            bio_access_prob=0.15,
        )

    # ================= ЗНАЧЕНИЯ ПО ГОДАМ =================
    # Единое правило для всех мест модели: до intervention_start_year — исторические
    # значения (сценарий 1), потом — значения сценария.
    @staticmethod
    def historical() -> 'ModelParams':
        global _HISTORICAL
        if _HISTORICAL is None:
            _HISTORICAL = ModelParams.scenario_1()
        return _HISTORICAL

    def social_progress(self, year: int) -> float:
        """0 до intervention_start_year, затем линейно до 1 за social_transition_years."""
        if year <= self.intervention_start_year:
            return 0.0
        return min(1.0, (year - self.intervention_start_year) / self.social_transition_years)

    def assortativity_at(self, year: int) -> float:
        h = self.historical().ethnic_assortativity
        return h + (self.ethnic_assortativity - h) * self.social_progress(year)

    def ethnic_weights_at(self, year: int) -> Dict[str, float]:
        hist = self.historical().ethnic_distribution
        t = self.social_progress(year)
        keys = list(dict.fromkeys(list(hist) + list(self.ethnic_distribution)))
        return {k: hist.get(k, 0.0) * (1 - t) + self.ethnic_distribution.get(k, 0.0) * t for k in keys}

    def fertility_recovery_at(self, year: int) -> float:
        if year < self.intervention_start_year:
            return self.historical().fertility_recovery
        return self.fertility_recovery

    def bio_access_at(self, year: int) -> float:
        if year < self.intervention_start_year:
            return self.historical().bio_access_prob
        return self.bio_access_prob

    @staticmethod
    def from_dictionary(d: Dict):
        """Создает ModelParams из словаря (для анализа чувствительности): сценарий 1 + переопределения."""
        base = ModelParams.scenario_1().to_dictionary()
        names = {f.name for f in dataclasses.fields(ModelParams)}
        base.update({k: v for k, v in d.items() if k in names})

        # Включаем программу, если её параметры заданы > 0.
        # PGT возможен только при скрининге (его получают выявленные скринингом пары).
        if base['screening_coverage'] > 0.01 or base['screening_efficiency'] > 0.01:
            base['use_screening'] = True
        if (base['pgt_efficiency'] > 0.01 or base['pgt_uptake'] > 0.01) and base['use_screening']:
            base['use_pgt'] = True

        return ModelParams(**base)

    def to_dictionary(self) -> Dict:
        """Преобразует объект в словарь (все поля)"""
        return dataclasses.asdict(self)

    def items(self):
        """Возвращает параметры модели в виде списка (key, value)"""
        return list(self.to_dictionary().items())


_HISTORICAL = None
