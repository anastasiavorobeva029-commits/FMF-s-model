"""
Параметры калибровки (calibration.py): целевые значения из данных, сетки подбираемых
параметров и масштаб прогонов. Устроены как ModelParams: объект создаётся в скрипте
(CalibrationParams()) и передаётся в функции; значения можно поменять у объекта.
Значения самой модели — в ModelParams.py.
"""
import os
from dataclasses import dataclass, field

THESIS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Доли генотипов среди пациентов, %: Kriegshäuser et al., 2018, табл. 1 (10 370 армянских пациентов).
# Общие для калибровки и верификации.
KRIEGSHAUSER_SHARES = {
    'heterozygous': 25.33,
    'compound_heterozygous': 58.26,
    'M694V_homozygous': 11.12,
    'other_homozygous': 5.13,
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
    prevalence_years: tuple = (2020, 2021, 2022, 2023, 2024)     # превалентность усредняется
    registry_years: tuple = tuple(range(2012, 2025))             # годы регистра МЗ РА

    # ---------------- Цели ----------------
    target_prevalence: float = 0.51     # %, больные FMF 0–49 лет (эпидемиологическая оценка)
    genotype_shares: dict = field(default_factory=lambda: dict(KRIEGSHAUSER_SHARES))
    fitted_genotypes: tuple = ('heterozygous', 'compound_heterozygous', 'M694V_homozygous', 'other_homozygous')
    genotype_labels: dict = field(default_factory=lambda: {
        'heterozygous': 'гетерозиготы', 'compound_heterozygous': 'компаунд',
        'M694V_homozygous': 'гомозиготы M694V', 'other_homozygous': 'другие гомозиготы'})

    # ---------------- Этап 1: появление симптомов (onset_prob) ----------------
    onset_grid: dict = field(default_factory=lambda: {
        'heterozygous': [0.0003, 0.00045, 0.0006],
        'compound_heterozygous': [0.04, 0.051, 0.06],
        'M694V_homozygous': [0.02, 0.025, 0.03],
        # при 0,005 доля среди больных ≈ 3% (среди диагностированных ≈ 1%) против 5,13% в статье;
        # пробный прогон: 0,015 → 5,9%, 0,025 → 9,1%
        'other_homozygous': [0.005, 0.01, 0.0125, 0.015],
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
    refine_slope_grid: list = field(default_factory=lambda: [0.0008, 0.00085, 0.0009, 0.00095, 0.001])
    refine_mild_grid: list = field(default_factory=lambda: [0.6])
    refine_runs: int = 20

    @property
    def target_shares(self) -> dict:
        """Целевые доли генотипов, по которым идёт подбор, %."""
        return {g: self.genotype_shares[g] for g in self.fitted_genotypes}
