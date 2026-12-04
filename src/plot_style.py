"""
Единый стиль графиков модели FMF: названия сценариев, цвета, подписи показателей,
отметки вмешательств и оформление осей. Все графики (сравнение сценариев, анализ
чувствительности, валидация) берут подписи и цвета отсюда, поэтому они одинаковы везде.

Палитра: S2 и S3 — первые слоты проверенной категориальной палитры (синий, оранжевый;
различимы при нарушениях цветового зрения). S1 — базовый сценарий, нейтральный серый
пунктир. Реальные данные — почти чёрный.
"""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# ---------------- Цвета ----------------
SURFACE = '#fcfcfb'      # фон графика
INK = '#0b0b0b'          # основной текст
INK_2 = '#52514e'        # второстепенный текст
MUTED = '#898781'        # подписи осей, отметки
GRID = '#e1e0d9'         # линии сетки
AXIS = '#c3c2b7'         # оси
WASH = '#f0efec'         # заливка фоновых периодов

REAL_COLOR = INK         # реальные данные МЗ РА
# Последовательная шкала для тепловых карт (один оттенок, светлый -> тёмный)
SEQUENTIAL_BLUE = ['#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b']
NEGATIVE = '#2a78d6'     # торнадо: параметр уменьшает показатель
POSITIVE = '#e34948'     # торнадо: параметр увеличивает показатель

SCENARIOS = {
    'S1': {'label': 'S1: статус-кво (без скрининга и ПГТ)', 'short': 'S1',
           'color': '#898781', 'linestyle': (0, (5, 3))},
    'S2': {'label': 'S2: умеренный скрининг + ограниченный ПГТ', 'short': 'S2',
           'color': '#2a78d6', 'linestyle': '-'},
    'S3': {'label': 'S3: массовый скрининг + широкий ПГТ', 'short': 'S3',
           'color': '#eb6834', 'linestyle': '-'},
}
SCENARIO_KEYS = {'scenario_1': 'S1', 'scenario_2': 'S2', 'scenario_3': 'S3'}

# Полоса вокруг линии: 2,5–97,5 перцентили значений по прогонам. При нескольких
# прогонах это фактически размах от минимума до максимума, а не доверительный интервал.
BAND_LABEL = 'размах между прогонами'

# Отметки на оси времени
INTERVENTION_YEAR = 2010
PGT_YEAR = 2018
BURN_IN_END = 1980       # до этого года модель выходит на устойчивое состояние после старта

# ---------------- Подписи показателей ----------------
METRIC_LABELS = {
    'prevalence_total_pct': 'Превалентность FMF, 0–49 лет (%)',
    'prevalence_all_ages_pct': 'Превалентность FMF, все возрасты (%)',
    'on_colchicine': 'Пациенты на колхицине, 0–49 лет (чел.)',
    'prevented_births_total': 'Предотвращённые рождения больных детей (накопленно)',
    'diagnosed_pct': 'Доля диагностированных среди больных, 0–49 лет (%)',
    'diagnostic_coverage': 'Доля диагностированных среди больных, все возрасты (%)',
    'diagnosed_all_ages_pct': 'Диагностированные, % населения',
    'population_0_49': 'Население 0–49 лет (чел.)',
    'total_population': 'Численность населения (чел.)',
    'm694v_homo_in_affected_pct': 'Доля гомозигот M694V среди больных, 0–49 лет (%)',
    'compound_in_affected_pct': 'Доля компаунд-гетерозигот среди больных, 0–49 лет (%)',
    'hetero_in_affected_pct': 'Доля гетерозигот среди больных, 0–49 лет (%)',
    'other_homo_in_affected_pct': 'Доля других гомозигот среди больных, 0–49 лет (%)',
    'm694v_homo_absolute': 'Больные гомозиготы M694V, 0–49 лет (чел.)',
    'm694v_homo_prevalence_pct': 'Больные гомозиготы M694V, % населения 0–49 лет',
    'affected_all_ages': 'Больные FMF с симптомами, все возрасты (чел.)',
    'carriers_all_ages': 'Носители одной мутации (N/M), все возрасты (чел.)',
    'allele_freq_M694V': 'Частота аллеля M694V',
}

PARAM_LABELS = {
    'ethnic_assortativity': 'Ассортативность браков',
    'screening_coverage': 'Охват скринингом',
    'screening_efficiency': 'Чувствительность скрининга',
    'pgt_efficiency': 'Успех цикла ПГТ',
    'pgt_uptake': 'Согласие пар на ПГТ',
    'fertility_recovery': 'Восстановление фертильности при лечении',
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
        'axes.edgecolor': AXIS,
        'axes.linewidth': 0.8,
        'axes.labelcolor': INK_2,
        'axes.titlecolor': INK,
        'axes.grid': True,
        'axes.grid.axis': 'y',
        'axes.spines.top': False,
        'axes.spines.right': False,
        'grid.color': GRID,
        'grid.linewidth': 0.8,
        'grid.linestyle': '-',
        'xtick.color': MUTED,
        'ytick.color': MUTED,
        'xtick.labelcolor': INK_2,
        'ytick.labelcolor': INK_2,
        'text.color': INK,
        'font.family': 'DejaVu Sans',
        'font.size': 11,
        'legend.frameon': False,
        'legend.fontsize': 10,
        'lines.solid_capstyle': 'round',
        'lines.dash_capstyle': 'round',
    })


def new_figure(figsize=(12, 6.5)):
    apply_style()
    fig, ax = plt.subplots(figsize=figsize)
    return fig, ax


def set_titles(ax, title: str, subtitle: str = None):
    """Заголовок слева, под ним — пояснение мелким серым шрифтом."""
    if subtitle:
        # под заголовком оставляем столько строк, сколько в подзаголовке
        ax.set_title(title + '\n' * (subtitle.count('\n') + 1), loc='left', fontsize=14,
                     fontweight='bold', color=INK, pad=6)
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=10, color=INK_2, va='bottom')
    else:
        ax.set_title(title, loc='left', fontsize=14, fontweight='bold', color=INK, pad=10)


def add_timeline_marks(ax, burn_in: bool = True, pgt: bool = True):
    """2010 — начало вмешательств, 2018 — доступен ПГТ; 1950–1980 — установление модели."""
    if burn_in:
        ax.axvspan(1950, BURN_IN_END, color=WASH, zorder=0, lw=0)
        ax.text(1951, 0.98, 'установление\nмодели', transform=ax.get_xaxis_transform(),
                fontsize=8.5, color=MUTED, va='top', ha='left')
    marks = [(INTERVENTION_YEAR, 'начало вмешательств')]
    if pgt:
        marks.append((PGT_YEAR, 'доступен ПГТ'))
    for i, (year, text) in enumerate(marks):
        ax.axvline(year, color=MUTED, lw=0.9, ls=(0, (2, 2)), zorder=1)
        ax.text(year + 1, 0.98 - 0.06 * i, f'{year}: {text}', transform=ax.get_xaxis_transform(),
                fontsize=8.5, color=INK_2, va='top', ha='left')


def plot_scenario(ax, years, median, key: str, low=None, high=None, end_label: bool = True,
                  start_year: int = None):
    """
    Линия сценария (2px), полоса размаха между прогонами (~12%) и подпись S1/S2/S3 в конце линии.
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
        ax.fill_between(years, low, high, color=s['color'], alpha=0.12, lw=0, zorder=2)
    ax.plot(years, median, color=s['color'], ls=s['linestyle'], lw=2, zorder=3, label=s['label'])
    if end_label and len(years):
        x, y = list(years)[-1], list(median)[-1]
        ax.plot([x], [y], 'o', ms=6, color=s['color'], mec=SURFACE, mew=2, zorder=4)
        ax.annotate(s['short'], (x, y), xytext=(6, 0), textcoords='offset points',
                    fontsize=9, color=INK_2, va='center')


def scenario_legend(ax, keys, band: bool = True, extra=None, ncol=2):
    """Легенда под графиком: не перекрывает данные и подписи 2010/2018."""
    handles = [Line2D([0], [0], color=SCENARIOS[k]['color'], ls=SCENARIOS[k]['linestyle'], lw=2,
                      label=SCENARIOS[k]['label']) for k in keys]
    if band:
        handles.append(Patch(facecolor=MUTED, alpha=0.25, lw=0, label=BAND_LABEL))
    if extra:
        handles.extend(extra)
    leg = ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=ncol)
    for t in leg.get_texts():
        t.set_color(INK_2)
    return leg


def save(fig, path: str):
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
