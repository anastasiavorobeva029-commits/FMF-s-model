"""
Параметры калибровки (calibration.py): целевые значения из данных, сетки подбираемых
параметров и масштаб прогонов. Значения модели — в ModelParams.py.
"""
import os

THESIS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(THESIS_ROOT, 'calibration')
REGISTRY_FILE = os.path.join(THESIS_ROOT, 'FMF_data2.csv')     # регистр МЗ РА

# ---------------- Масштаб ----------------
POPULATION = 50_000                 # агентов в прогоне
RUNS = 3                            # прогонов на ячейку сетки (сиды 0, 1, …)

# ---------------- Годы ----------------
END_YEAR = 2024                     # последний год прогона
PREVALENCE_WINDOW = range(2020, 2025)   # превалентность усредняется за эти годы
REGISTRY_YEARS = range(2012, 2025)      # годы регистра МЗ РА

# ---------------- Цели ----------------
TARGET_PREVALENCE = 0.51            # %, больные FMF 0–49 лет (эпидемиологическая оценка)

# Доли генотипов среди пациентов, %: Kriegshäuser et al., 2018, табл. 1 (10 370 армянских пациентов)
KRIEGSHAUSER_SHARES = {
    'heterozygous': 25.33,
    'compound_heterozygous': 58.26,
    'M694V_homozygous': 11.12,
    'other_homozygous': 5.13,
}
# Подбираются по первым трём; другие гомозиготы (≈ 5%) — onset_prob 0,005 из ModelParams
FITTED_GENOTYPES = ['heterozygous', 'compound_heterozygous', 'M694V_homozygous']

# ---------------- Этап 1: появление симптомов (onset_prob) ----------------
ONSET_GRID = {
    'heterozygous': [0.0003, 0.00045, 0.0006],
    'compound_heterozygous': [0.04, 0.051, 0.06],
    'M694V_homozygous': [0.02, 0.025, 0.03],
}

# ---------------- Этап 2: диагностика ----------------
# Вероятность системной диагностики = slope × (год − DIAGNOSIS_ZERO_YEAR):
# год начала роста фиксирован, подбирается скорость роста.
DIAGNOSIS_ZERO_YEAR = 1985.858
SLOPE_GRID = [0.0006, 0.0007, 0.0008, 0.0009, 0.0010, 0.0011, 0.0013]
MILD_GRID = [0.05, 0.15, 0.3, 0.45, 0.6]       # не выше множителя средних форм (0,6)
