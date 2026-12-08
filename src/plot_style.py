"""
Единый стиль графиков модели FMF: названия сценариев, цвета, подписи показателей,
отметки вмешательств и оформление осей. Все графики (сравнение сценариев, анализ
чувствительности, валидация) берут подписи и цвета отсюда, поэтому они одинаковы везде.

Стиль академический: белый фон, Times New Roman (как в тексте работы), десятичная
запятая, рамка осей, без заголовков внутри рисунка (название — в подписи под рисунком).
Сценарии различаются оттенком и типом линии, поэтому читаются и при чёрно-белой печати.
"""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import ScalarFormatter

# ---------------- Цвета ----------------
SURFACE = 'white'        # фон графика
INK = 'black'            # основной текст и линии
INK_2 = '#333333'        # второстепенный текст
MUTED = '#808080'        # отметки, вспомогательные линии
GRID = '#e6e6e6'         # линии сетки
AXIS = '#b3b3b3'         # вспомогательные вертикали

REAL_COLOR = INK         # реальные данные МЗ РА
# Последовательная шкала для тепловых карт (оттенки серого, светлый -> тёмный)
SEQUENTIAL = ['#f2f2f2', '#d9d9d9', '#bdbdbd', '#969696', '#737373', '#525252', '#252525']
NEGATIVE = '#404040'     # торнадо: параметр уменьшает показатель
POSITIVE = '#bfbfbf'     # торнадо: параметр увеличивает показатель
HIGHLIGHT = '#404040'    # выделенные столбцы (ячейки гипотезы)
PLAIN = '#bfbfbf'        # остальные столбцы

SCENARIOS = {
    'S1': {'label': 'Сценарий 1 (статус-кво)', 'short': 'S1',
           'color': '#7f7f7f', 'linestyle': '-'},
    'S2': {'label': 'Сценарий 2 (умеренный скрининг и ПГТ)', 'short': 'S2',
           'color': INK, 'linestyle': (0, (6, 3))},
    'S3': {'label': 'Сценарий 3 (массовый скрининг и ПГТ)', 'short': 'S3',
           'color': INK, 'linestyle': '-'},
}
SCENARIO_KEYS = {'scenario_1': 'S1', 'scenario_2': 'S2', 'scenario_3': 'S3'}

# Полоса вокруг линии: 2,5–97,5 перцентили значений по прогонам. При нескольких
# прогонах это фактически размах от минимума до максимума, а не доверительный интервал.
BAND_LABEL = 'размах между прогонами'
BAND_COLOR = '#d9d9d9'

# Отметки на оси времени
INTERVENTION_YEAR = 2010
PGT_YEAR = 2018
PLOT_START = 1980        # 1950–1980 — установление модели, на графиках не показывается
PLOT_END = 2124

# ---------------- Подписи показателей ----------------
METRIC_LABELS = {
    'prevalence_total_pct': 'Распространённость FMF, %',
    'prevalence_all_ages_pct': 'Распространённость FMF, все возрасты, %',
    'on_colchicine': 'Пациенты на колхицине, чел.',
    'prevented_births_total': 'Предотвращённые рождения больных детей (накопленно)',
    'diagnosed_pct': 'Доля диагностированных среди больных, %',
    'diagnostic_coverage': 'Доля диагностированных среди больных, все возрасты, %',
    'diagnosed_all_ages_pct': 'Диагностированные, % населения',
    'population_0_49': 'Население 0–49 лет, чел.',
    'total_population': 'Численность населения, чел.',
    'm694v_homo_in_affected_pct': 'Доля гомозигот M694V среди больных, %',
    'compound_in_affected_pct': 'Доля компаунд-гетерозигот среди больных, %',
    'hetero_in_affected_pct': 'Доля гетерозигот среди больных, %',
    'other_homo_in_affected_pct': 'Доля других гомозигот среди больных, %',
    'm694v_homo_absolute': 'Больные гомозиготы M694V, чел.',
    'm694v_homo_prevalence_pct': 'Больные гомозиготы M694V, % населения',
    'affected_all_ages': 'Больные FMF с симптомами, все возрасты, чел.',
    'carriers_all_ages': 'Носители одной мутации (N/M), все возрасты, чел.',
    'allele_freq_M694V': 'Частота аллеля M694V',
}

PARAM_LABELS = {
    'ethnic_assortativity': 'Ассортативность браков',
    'screening_coverage': 'Охват скринингом',
    'screening_efficiency': 'Чувствительность скрининга',
    'pgt_efficiency': 'Успех цикла ПГТ',
    'pgt_uptake': 'Согласие пар на ПГТ',
    'fertility_recovery': 'Восстановление фертильности',
}


def metric_label(key: str) -> str:
    return METRIC_LABELS.get(key, key.replace('_', ' '))


def param_label(key: str) -> str:
    return PARAM_LABELS.get(key, key.replace('_', ' '))


# ---------------- Оформление ----------------
def apply_style():
    plt.rcParams.update({
        'figure.facecolor': SURFACE,
        'axes.facecolor': SURFACE,
        'savefig.facecolor': SURFACE,
        'axes.edgecolor': INK,
        'axes.linewidth': 0.8,
        'axes.labelcolor': INK,
        'axes.titlecolor': INK,
        'axes.titlesize': 12,
        'axes.titleweight': 'normal',
        'axes.grid': False,
        'axes.spines.top': True,
        'axes.spines.right': True,
        'grid.color': GRID,
        'grid.linewidth': 0.6,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.top': True,
        'xtick.major.pad': 6,
        'ytick.major.pad': 6,
        'ytick.right': True,
        'xtick.color': INK,
        'ytick.color': INK,
        'text.color': INK,
        'font.family': 'Times New Roman',
        'mathtext.fontset': 'stix',
        'font.size': 12,
        'legend.frameon': True,
        'legend.edgecolor': INK,
        'legend.fancybox': False,
        'legend.framealpha': 1,
        'legend.fontsize': 11,
    })


def new_figure(figsize=(7, 4.2)):
    apply_style()
    fig, ax = plt.subplots(figsize=figsize)
    return fig, ax


def add_timeline_marks(ax, pgt: bool = True):
    """2010 — начало вмешательств, 2018 — доступен ПГТ: тонкие вертикали с короткими подписями."""
    marks = [(INTERVENTION_YEAR, 'скрининг')]
    if pgt:
        marks.append((PGT_YEAR, 'ПГТ'))
    for i, (year, text) in enumerate(marks):
        ax.axvline(year, color=MUTED, lw=0.6, zorder=1)
        ax.text(year + 1, 0.97 - 0.07 * i, text, transform=ax.get_xaxis_transform(),
                fontsize=10, color=INK_2, va='top', ha='left')


def plot_scenario(ax, years, median, key: str, low=None, high=None, start_year: int = None):
    """
    Линия сценария и полоса размаха между прогонами (серая).
    start_year — рисовать с этого года (до вмешательств сценарии одинаковы, общую историю
    показывает первый сценарий на графике).
    """
    s = SCENARIOS[key]
    if start_year is not None:
        import numpy as np
        keep = np.asarray(years) >= start_year
        years = np.asarray(years)[keep]
        median = np.asarray(median)[keep]
        if low is not None and high is not None:
            low, high = np.asarray(low)[keep], np.asarray(high)[keep]
    if low is not None and high is not None:
        ax.fill_between(years, low, high, color=BAND_COLOR, alpha=0.7, lw=0, zorder=2)
    ax.plot(years, median, color=s['color'], ls=s['linestyle'], lw=1.5, zorder=3, label=s['label'])


def scenario_legend(ax, keys, band: bool = True, extra=None, loc='best'):
    """Легенда в рамке внутри графика."""
    handles = [Line2D([0], [0], color=SCENARIOS[k]['color'], ls=SCENARIOS[k]['linestyle'], lw=1.5,
                      label=SCENARIOS[k]['label']) for k in keys]
    if band:
        handles.append(Patch(facecolor=BAND_COLOR, lw=0, label=BAND_LABEL))
    if extra:
        handles.extend(extra)
    return ax.legend(handles=handles, loc=loc)


class _CommaFormatter(ScalarFormatter):
    """Обычные подписи делений, но с десятичной запятой."""
    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace('.', ',')

    def get_offset(self):
        return super().get_offset().replace('.', ',')


def _use_decimal_comma(fig):
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if type(axis.get_major_formatter()) is ScalarFormatter:
                axis.set_major_formatter(_CommaFormatter())


def save(fig, path: str):
    _use_decimal_comma(fig)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
