"""
Параметры калибровки (calibration.py): целевые значения из данных, сетки подбираемых
параметров и масштаб прогонов. Устроены как ModelParams: объект создаётся в скрипте
(CalibrationParams()) и передаётся в функции; значения можно поменять у объекта.
Значения самой модели — в ModelParams.py.
"""
import os
from dataclasses import dataclass, field

THESIS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Доли генотипов среди пациентов, %: Kriegshäuser et al., 2018, табл. 1 (10 370 армянских пациентов),
# пересчитанные на 4 мутации модели (M694V, V726A, M680I, R761H). В статье генотипировано 12 мутаций:
# мутации, которых нет в модели (E148Q, F479L, P369S, A744S, K695R, M694I), считаются нормальным
# аллелем N. Например, M694V/E148Q в статье — компаунд, в модели — гетерозигота M694V/N.
# 524 пациента (5,06%) без мутаций модели (E148Q/−, E148Q/P369S и т. п.) исключены: в модели они
# здоровы. Доли — от 9 846 пациентов с мутациями модели. Общие для калибровки и верификации.
# В статье (без пересчёта): гетерозиготы 25,33%, компаунд 58,26%, гомозиготы M694V 11,12%, другие 5,13%.
KRIEGSHAUSER_SHARES = {
    'heterozygous': 33.21,
    'compound_heterozygous': 49.76,
    'M694V_homozygous': 11.76,
    'other_homozygous': 5.26,
}


@dataclass
class CalibrationParams:
    output_dir: str = os.path.join(THESIS_ROOT, 'calibration')
    registry_file: str = os.path.join(THESIS_ROOT, 'FMF_data2.csv')     # регистр МЗ РА

    # ---------------- Масштаб ----------------
    population: int = 50_000            # агентов в прогоне
    runs: int = 3                       # прогонов на ячейку сетки (сиды 0, 1, …)

    # ---------------- Годы ----------------
    end_year: int = 2024                # последний год прогона
    prevalence_years: tuple = tuple(range(2012, 2025))           # превалентность усредняется (годы регистра)
    registry_years: tuple = tuple(range(2012, 2025))             # годы регистра МЗ РА

    # ---------------- Цели ----------------
    # %, больные FMF среди всего населения: 54,7 на 10 000 (Amaryan et al., 2024, по армянским
    # популяционным исследованиям). Прежняя цель — 0,51% в 0–49 лет — источника не имела.
    target_prevalence: float = 0.547
    genotype_shares: dict = field(default_factory=lambda: dict(KRIEGSHAUSER_SHARES))
    fitted_genotypes: tuple = ('heterozygous', 'compound_heterozygous', 'M694V_homozygous', 'other_homozygous')
    genotype_labels: dict = field(default_factory=lambda: {
        'heterozygous': 'гетерозиготы', 'compound_heterozygous': 'компаунд',
        'M694V_homozygous': 'гомозиготы M694V', 'other_homozygous': 'другие гомозиготы'})

    # ---------------- Этап 1: появление симптомов (onset_prob) ----------------
    # Сетка вокруг оценки нового оптимума. Прежний оптимум (цели без пересчёта на 4 мутации):
    # 0,0004 / 0,046 / 0,02 / 0,014. Новые цели требуют больше больных гетерозигот (×1,28)
    # и меньше компаундов (×0,83): ожидаемый оптимум ≈ 0,0005 / 0,032 / 0,021 / 0,014.
    # С миграцией (доля армян 88% -> 98% к 2001 г.) больных при прежних onset_prob примерно
    # на 7% больше цели; ожидаемый оптимум ≈ ×0,93 от текущего — внутри этой же сетки.
    onset_grid: dict = field(default_factory=lambda: {
        'heterozygous': [0.0004, 0.0005, 0.0006],
        'compound_heterozygous': [0.026, 0.032, 0.038],
        'M694V_homozygous': [0.016, 0.021, 0.026],
        'other_homozygous': [0.010, 0.012, 0.014, 0.018],
    })
    # Поверхность отклика: шагов мелкой сетки на параметр при поиске оптимума
    surface_steps: int = 21

    # ---------------- Этап 2: диагностика ----------------
    # Вероятность системной диагностики = slope × (год − diagnosis_zero_year):
    # год начала роста фиксирован, подбирается скорость роста.
    diagnosis_zero_year: float = 1985.858
    slope_grid: list = field(default_factory=lambda: [0.0006, 0.0007, 0.0008, 0.0009, 0.0010, 0.0011, 0.0013])
    mild_grid: list = field(default_factory=lambda: [0.05, 0.15, 0.3, 0.45, 0.6])   # не выше средних форм (0,6)

    # ---------------- Этап 2, уточнение ----------------
    # Грубая сетка дала плоский минимум при наклоне 0,0008–0,001 и множителе 0,6:
    # различия ячеек там меньше шума трёх прогонов. Уточнение — мелкий шаг и больше прогонов.
    # После добавления миграции минимум ожидается около текущего 0,0013.
    refine_slope_grid: list = field(default_factory=lambda: [0.0012, 0.00125, 0.0013, 0.00135, 0.0014])
    refine_mild_grid: list = field(default_factory=lambda: [0.6])
    refine_runs: int = 20

    @property
    def target_shares(self) -> dict:
        """Целевые доли генотипов, по которым идёт подбор, %."""
        return {g: self.genotype_shares[g] for g in self.fitted_genotypes}
