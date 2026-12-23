import dataclasses
from dataclasses import dataclass, field
from typing import Dict, Optional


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

    # ---- параметры сценария со значением по умолчанию ----
    name: str = 'custom'                 # название сценария (пишется в колонку scenario результатов)
    pgt_uptake: float = 0.0              # доля выявленных пар высокого риска, выбирающих PGT
    bio_access_prob: float = 0.0         # годовая вероятность получить биопрепарат при резистентности

    # ================= ВРЕМЯ =================
    systemic_diagnosis_start_year: int = 1990
    screening_start_year: int = 2010
    pgt_start_year: int = 2018
    # Год закрытия программы (скрининг и ПГТ с этого года не проводятся); None — программа постоянная
    programme_end_year: Optional[int] = None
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
    # 3 прогона × полная популяция (вариант: 6 прогонов × половина, 673_600 — та же точность
    # средних, доверительные интервалы уже, но абсолютные числа нужно умножать на 2)
    num_runs: int = 3
    # Население Армении 1950 г. (масштаб 1:1). Для пробного запуска — 10_000.
    initial_population_size: int = 1_347_200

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

    # ================= ЭТНИЧЕСКАЯ СТРУКТУРА =================
    # Этнический состав населения 1950 г. Дальше состав не задаётся: этничность
    # наследуется (у родителей одного этноса — их этнос, у смешанной пары — этнос
    # отца или матери с вероятностью 1/2), поэтому состав складывается из браков
    # и рождений. Сценарии меняют только ассортативность (долю браков внутри этноса).
    # Группа 'Other' стартует без мутаций MEFV; мутации попадают в неё только через
    # смешанные браки.
    # Доля армян 88% — по ближайшей переписи 1959 г. (прежнее значение 0,9 без источника).
    founder_ethnic_distribution: dict = field(default_factory=lambda: {'Armenian': 0.88, 'Other': 0.12})

    # ================= МИГРАЦИЯ =================
    # Внешняя миграция задаётся сальдо по этническим группам (migration.py): между опорными
    # точками численность меняется на естественный прирост по коэффициентам модели плюс
    # миграцию, подобранную так, чтобы попасть в следующую точку. После 2024 г. миграции нет.
    use_migration: bool = True
    # Численность населения на начало года и доля армян. 1950 — оценка ЦСУ (Wikipedia,
    # «Население Армении»); 1959, 1970, 1979, 1989 — переписи СССР (Демоскоп); 2001, 2011,
    # 2022 — переписи РА (Armstat); 2024 — оценка Armstat на 1 января. Доля армян 1950 г.
    # принята по переписи 1959 г.
    population_anchors: dict = field(default_factory=lambda: {
        1950: (1_347_200, 0.880),
        1959: (1_763_048, 0.880),
        1970: (2_491_873, 0.886),
        1979: (3_037_259, 0.897),
        1989: (3_304_776, 0.933),
        2001: (3_213_011, 0.979),
        2011: (3_018_854, 0.981),
        2022: (2_932_731, 0.981),
        2024: (3_039_700, 0.981),
    })
    # Относительные веса лет внутри межпереписного периода по группам (по умолчанию 1).
    # Армяне: пик эмиграции 1992–1994 гг. — по Арутюнян, Гамбарян, 2024, рис. 1: около 215,
    # 140 и 122 тыс. против примерно 25 тыс. в обычный год 1995–2010 гг.
    # Другие: допущение — отток азербайджанского населения пришёлся на 1988–1990 гг.,
    # русского — на начало 1990-х.
    migration_year_weights: dict = field(default_factory=lambda: {
        'Armenian': {1992: 8.6, 1993: 5.6, 1994: 4.9},
        'Other': {1988: 10.0, 1989: 5.0, 1990: 3.0, 1991: 2.0, 1992: 2.0, 1993: 2.0},
    })
    # Уезжают люди трудоспособного возраста (там же, рис. 6), вместе с партнёром;
    # приезжают люди любого возраста до 62 лет — копии случайных жителей своей группы.
    emigration_age_min: int = 16
    emigration_age_max: int = 62
    immigrant_age_max: int = 62

    # ================= ГЕНЕТИКА =================
    # Частоты аллелей MEFV у армян в 1950 г.
    allele_frequencies: dict = field(default_factory=lambda: {
        'N': 0.90427, 'M694V': 0.0437, 'V726A': 0.0292,
        'M680I': 0.0192, 'R761H': 0.00363
    })

    # ================= КЛИНИКА =================
    # Годовая вероятность появления симптомов по генотипу.
    # Калибровка, этап 1 (calibration.py, 108 ячеек × 3 прогона, поверхность отклика):
    # распространённость среди всего населения 0,547% (Amaryan et al., 2024) и доли генотипов
    # среди больных (Kriegshäuser et al., 2018, табл. 1, пересчёт на 4 мутации модели).
    # Прежние значения (цели 0,51% в 0–49 лет без источника и доли генотипов без пересчёта,
    # где компаунды с E148Q и др. считались компаундами): 0.02 / 0.046 / 0.0004 / 0.014.
    # Оптимум поверхности (0.0255 / 0.0326 / 0.00052 / 0.014) при 3 прогонах на ячейку неточен для
    # малой группы гомозигот M694V: в проверке 10 прогонами их доля 14,1% вместо 11,8%. Значения
    # уточнены по проверочным прогонам (20 прогонов × 50 000 агентов): для M694V — интерполяция
    # между 0,0255 (14,1%) и 0,02 (10,3%), для остальных — поправка по средним.
    # После добавления миграции (доля армян 88% -> 98%) перекалибровано (calibration.py, оптимум
    # поверхности отклика, 50 000 агентов × 3 прогона: 0.021 / 0.0284 / 0.00048 / 0.0124) и
    # уточнено проверочными прогонами (24 × 50 000): оптимум давал 0,531% вместо 0,547%, все
    # значения ×1,03. Было 0.022 / 0.0353 / 0.00053 / 0.0133.
    onset_prob: dict = field(default_factory=lambda: {
        'M694V_homozygous': 0.0216,
        'compound_heterozygous': 0.0293,
        'heterozygous': 0.000494,
        'other_homozygous': 0.0128,
    })
    # Снижение вероятности появления симптомов с возрастом
    onset_age_young_max: int = 25          # до 25 лет — множитель 1.0
    onset_age_middle_max: int = 40         # 25–39 — onset_mult_middle, 40+ — onset_mult_late
    onset_mult_middle: float = 0.3
    # Начало после 40 лет редкое: 2–3,4% пациентов (Kriegshäuser 2018; турецкая когорта, 2022).
    # При 0.11 за жизнь (до 85 лет) после 40 заболевали 6–14% пациентов, а компаунд без
    # симптомов к 40 годам ещё заболевал с вероятностью 20%. При 0.03 — 2–4% пациентов.
    onset_mult_late: float = 0.03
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
    # Пересчитано (×0,68) после смягчения множителя лёгких форм 0,05 -> 0,6:
    # прежние slope 0.0013, intercept -2.581616.
    # После перекалибровки onset_prob (больных стало меньше) наклон уточнён по регистру
    # (calibration.py refine: шаг 0,00005, 20 прогонов): было 0.000884 / -1.755499.
    # Год начала роста тот же: intercept = -slope × 1985.858.
    # После перекалибровки onset_prob по пересчитанным целям (больше лёгких форм у гетерозигот)
    # наклон снова уточнён (сетка 0,001–0,00125, 20 прогонов): было 0.00095 / -1.886565.
    # После добавления миграции и перекалибровки onset_prob наклон уточнён по регистру
    # (calibration.py refine: 0,0012–0,0014, 20 прогонов × 50 000): при 0,0012 на учёте 0,173%
    # (2012) и 0,252% (2024) против 0,175% и 0,246% в регистре, RMS-ошибка 3,8% — наименьшая.
    # Было 0.00105 / -2.085151.
    diagnosis_slope: float = 0.0012
    diagnosis_intercept: float = -2.38303
    diagnosis_min_prob: float = 0.0
    diagnosis_max_prob: float = 0.98
    diagnosis_child_age_max: int = 18
    diagnosis_child_multiplier: float = 1.3
    diagnosis_adult_multiplier: float = 0.8
    # Множители системной диагностики по тяжести. Лёгкие формы диагностируются так же часто,
    # как средние: при прежнем 0,05 диагноз получал лишь каждый пятый больной гетерозигота,
    # и их доля среди диагностированных (16%) не сходилась с пациентами центра
    # (25,3%, Kriegshäuser et al., 2018). С 0,6 — около 21% (выше поднять нельзя: лёгкие
    # формы не могут диагностироваться чаще средних).
    diagnosis_severity_multiplier: dict = field(default_factory=lambda: {'mild': 0.6, 'moderate': 0.6, 'severe': 1.5})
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

    def screening_active(self, year: int) -> bool:
        """Проводится ли скрининг (и ПГТ по его результатам) в этом году."""
        return (self.use_screening and year >= self.screening_start_year
                and (self.programme_end_year is None or year < self.programme_end_year))

    def social_progress(self, year: int) -> float:
        """0 до intervention_start_year, затем линейно до 1 за social_transition_years."""
        if year <= self.intervention_start_year:
            return 0.0
        return min(1.0, (year - self.intervention_start_year) / self.social_transition_years)

    def assortativity_at(self, year: int) -> float:
        h = self.historical().ethnic_assortativity
        return h + (self.ethnic_assortativity - h) * self.social_progress(year)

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
