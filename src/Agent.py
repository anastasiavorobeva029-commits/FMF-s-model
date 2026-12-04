import itertools
import random
from typing import Optional

from ModelParams import ModelParams


# Последовательный счётчик ID: уникален внутри процесса (uuid[:8] давал коллизии
# при миллионах агентов — агенты молча перезаписывали друг друга в словаре).
_ID_COUNTER = itertools.count()


class Agent:
    """
    Класс агента для симуляции популяции с семейной средиземноморской лихорадкой (FMF).
    Содержит демографические, генетические и клинические параметры, а также
    логику жизненного цикла: старение, заболеваемость, диагностика и репродукция.
    """

    # __slots__: в ~3 раза меньше памяти на агента и более быстрый доступ к атрибутам
    __slots__ = (
        'params', 'id', 'gender', 'age', 'birth_year', 'max_age_limit', 'generation',
        'ethnicity', 'alive', 'clinical_status', 'disease_severity',
        'age_of_onset', 'on_colchicine', 'is_diagnosed', 'is_screened',
        'incidental_diagnosis_chance', 'is_colchicine_resistant', 'on_antibodies',
        'mefv_allele_1', 'mefv_allele_2', 'genotype_status', 'mutation_type',
        'father_id', 'mother_id', 'partner_id', 'children_ids', 'last_birth_year',
        'passed_from_father', 'passed_from_mother',
    )

    def __init__(self, params: ModelParams, gender: str, age: int,
                 generation: int,
                 birth_year: int,
                 max_age_limit: int = 85,
                 ethnicity: str = 'Armenian',
                 father_id: Optional[str] = None,
                 mother_id: Optional[str] = None):

        self.params = params

        # Уникальный короткий идентификатор для удобства логирования и экономии памяти
        self.id = format(next(_ID_COUNTER), 'x')
        self.gender = gender
        self.age = age
        self.birth_year = birth_year
        self.max_age_limit = max_age_limit
        self.generation = generation
        self.ethnicity = ethnicity
        self.alive = True

        # Клинические параметры и фенотип
        self.clinical_status = 'asymptomatic'  # Текущий статус: 'asymptomatic' или 'symptomatic'
        self.disease_severity = None  # Тяжесть течения: 'mild', 'moderate', 'severe'
        self.age_of_onset = None  # Возраст, в котором проявились первые симптомы
        self.on_colchicine = False  # Находится ли пациент на базовой терапии колхицином
        self.is_diagnosed = False  # Поставлен ли официальный клинический диагноз
        self.is_screened = False  # Прошел ли агент популяционный скрининг
        self.incidental_diagnosis_chance = params.diagnosis_incidental_prob  # Вероятность случайной находки
        self.is_colchicine_resistant = False  # Наличие резистентности к колхицину
        self.on_antibodies = False  # Получает ли таргетную биологическую терапию (ИЛ-1)

        # Генетический паспорт (ген MEFV)
        self.mefv_allele_1 = 'N'  # 'N' — норма, либо конкретный тип мутации (напр. 'M694V')
        self.mefv_allele_2 = 'N'
        self.genotype_status = 'healthy'  # 'healthy', 'carrier', 'at_risk'
        self.mutation_type = None  # Тип мутации (гетерозигота, гомозигота, компаунд)

        # Семейные связи и репродуктивная история
        self.father_id = father_id
        self.mother_id = mother_id
        self.partner_id = None
        self.children_ids = []
        self.last_birth_year = -100  # Нужно для контроля интервала между родами (cooldown)

        # Метки происхождения аллелей (гарантируют отсутствие AttributeError в логгерах)
        self.passed_from_father = 'N'
        self.passed_from_mother = 'N'

    def set_genotype(self, allele_1: str, allele_2: str):
        """
        Принудительно устанавливает генотип (например, при рождении)
        и автоматически фиксирует, какой аллель пришел от какого родителя.
        """
        self.mefv_allele_1 = allele_1
        self.mefv_allele_2 = allele_2

        # Автоматический маркер происхождения: первый аргумент всегда отцовский, второй — материнский
        self.passed_from_father = allele_1
        self.passed_from_mother = allele_2

        self.update_genotype_status()

    def reset_clinical_history(self):
        """Стирает историю болезни (статус, тяжесть, диагноз, лечение) — как у новорождённого."""
        self.clinical_status = 'asymptomatic'
        self.disease_severity = None
        self.age_of_onset = None
        self.on_colchicine = False
        self.is_diagnosed = False
        self.is_screened = False
        self.is_colchicine_resistant = False
        self.on_antibodies = False

    def update_genotype_status(self):
        """
        Интерпретирует сочетание аллелей и классифицирует генетический статус агента.
        Сюда заложена базовая медицинская логика оценки риска манифестации.
        """
        alleles = [self.mefv_allele_1, self.mefv_allele_2]
        mutant_count = sum(1 for allele in alleles if allele != "N")

        if mutant_count == 0:
            self.genotype_status = "healthy"
            self.mutation_type = None

        elif mutant_count == 1:
            self.genotype_status = "carrier"
            self.mutation_type = "heterozygous"

        else:
            self.genotype_status = "at_risk"
            if len(set(alleles)) == 1:
                allele_type = alleles[0]
                if allele_type == "M694V":
                    self.mutation_type = "M694V_homozygous"
                else:
                    self.mutation_type = "other_homozygous"
            else:
                self.mutation_type = "compound_heterozygous"

    def age_year(self, annual_death_prob: float, current_year: int):
        """Основной шаг симуляции для агента за один календарный год."""
        if not self.alive:
            return

        self.age += 1

        if self.age > self.max_age_limit:
            self.alive = False
            return

        if random.random() < annual_death_prob * self._get_age_weight():
            self.alive = False
            return

        if self.clinical_status == 'asymptomatic' and self.mutation_type:
            prob = self._calculate_annual_onset_probability()
            p = self.params
            age_modifier = 1.0 if self.age < p.onset_age_young_max else (
                p.onset_mult_middle if self.age < p.onset_age_middle_max else p.onset_mult_late)

            if random.random() < (prob * age_modifier):
                self.clinical_status = 'symptomatic'
                self.age_of_onset = self.age
                self._determine_disease_severity()

        if self.clinical_status == 'symptomatic' and not self.is_diagnosed:
            detection_success = False

            if current_year >= self.params.screening_start_year and self.params.use_screening:
                chance = self.params.screening_coverage * self.params.screening_efficiency
                if random.random() < chance:
                    detection_success = True

            if not detection_success and self.params.do_diagnosing and current_year >= self.params.systemic_diagnosis_start_year:
                if self._try_to_diagnose(current_year):
                    detection_success = True

            if not detection_success:
                chance = self.incidental_diagnosis_chance
                if self.disease_severity == "mild":
                    chance *= self.params.diagnosis_incidental_mild_multiplier
                if random.random() < chance:
                    detection_success = True

            if detection_success:
                self._start_basic_therapy(current_year)

    def _start_basic_therapy(self, current_year: int):
        """Диагноз ставится сразу; колхицин — только если он уже применяется."""
        self.is_diagnosed = True
        self.on_colchicine = current_year >= self.params.colchicine_start_year

    def _get_age_weight(self) -> float:
        return Agent.death_age_weight(self.params, self.age, self.max_age_limit)

    @staticmethod
    def death_age_weight(p: ModelParams, age: int, max_age_limit: int) -> float:
        """Относительный риск смерти в данном возрасте (профиль, а не уровень смертности)."""
        if age < 1:
            return p.death_weight_infant
        if age < 15:
            return p.death_weight_child
        if age < 45:
            return p.death_weight_adult
        if age < 65:
            return p.death_weight_middle
        return p.death_weight_old_base + ((age - 65) / (max_age_limit - 65)) * p.death_weight_old_slope

    def _try_to_diagnose(self, current_year: int) -> bool:
        base_k = self.params.diagnosis_slope * current_year + self.params.diagnosis_intercept

        if self.age <= self.params.diagnosis_child_age_max:
            access_rate = base_k * self.params.diagnosis_child_multiplier
        else:
            access_rate = base_k * self.params.diagnosis_adult_multiplier

        # Тяжесть влияет на клиническую диагностику во всех сценариях;
        # скрининг — отдельный канал выявления (см. age_year).
        severity = self.disease_severity if self.disease_severity in ('severe', 'moderate') else 'mild'
        access_rate *= self.params.diagnosis_severity_multiplier[severity]

        return random.random() < max(self.params.diagnosis_min_prob, min(access_rate, self.params.diagnosis_max_prob))

    def _calculate_annual_onset_probability(self) -> float:
        if self.clinical_status != 'asymptomatic':
            return 0.0
        return self.params.onset_prob.get(self.mutation_type, 0.0)

    def _determine_disease_severity(self):
        p = self.params
        if self.mutation_type == "M694V_homozygous":
            weights = p.severity_weights_m694v_homo
            genotype_group = 'M694V_homozygous'
        elif self.mutation_type == "compound_heterozygous":
            if "M694V" in [self.mefv_allele_1, self.mefv_allele_2]:
                weights = p.severity_weights_compound_m694v
                genotype_group = 'compound_M694V'
            else:
                weights = p.severity_weights_compound_other
                genotype_group = 'compound_other'
        else:
            weights = p.severity_weights_other
            genotype_group = 'other'

        self.disease_severity = random.choices(["mild", "moderate", "severe"], weights=weights)[0]

        # Резистентность — по генотипу (врождённая), один розыгрыш
        resistance_chance = p.resistance_prob_by_genotype[genotype_group]
        if random.random() < resistance_chance:
            self.is_colchicine_resistant = True

    def set_partner(self, partner: 'Agent'):
        self.partner_id = partner.id
        partner.partner_id = self.id

    def add_child(self, child_id: str):
        if child_id not in self.children_ids:
            self.children_ids.append(child_id)

    def get_children_count(self) -> int:
        return len(self.children_ids)

    def can_get_pregnant(self, current_year: int, birth_cooldown: int) -> bool:
        if self.age < self.params.female_reproductive_age_min or self.age > self.params.female_reproductive_age_max:
            return False

        if current_year - self.last_birth_year < birth_cooldown:
            return False

        if self.clinical_status == 'symptomatic':
            base_penalty = self.params.disease_fertility_penalty
            if self.on_colchicine:
                if not self.is_colchicine_resistant or self.on_antibodies:
                    penalty = base_penalty * (1.0 - self.params.fertility_recovery_at(current_year))
                else:
                    penalty = base_penalty
            else:
                penalty = base_penalty

            if random.random() < penalty:
                return False

        return True