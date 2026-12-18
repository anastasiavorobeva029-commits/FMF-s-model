"""
Единый стиль графиков модели FMF: названия сценариев, цвета, подписи показателей,
отметки вмешательств и оформление осей. Все графики (сравнение сценариев, анализ
чувствительности, валидация) берут подписи и цвета отсюда, поэтому они одинаковы везде.

Стиль академический: белый фон, Times New Roman (как в тексте работы), десятичная
запятая, рамка осей, без заголовков внутри рисунка (название — в подписи под рисунком).
Сценарии различаются оттенком и типом линии, поэтому читаются и при чёрно-белой печати.
Внутри области графика нет текста: отметки 2010 и 2018 гг. объяснены в легенде, а легенда
стоит под графиком и не закрывает линии.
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
    'prevalence_total_pct': 'Распространённость FMF, 0–49 лет, %',
    'prevalence_all_ages_pct': 'Распространённость, все возрасты, %',
    'on_colchicine': 'Пациенты на колхицине, чел.',
    'prevented_births_total': 'Предотвращено рождений больных, чел.',
    'diagnosed_pct': 'Диагностировано среди больных, %',
    'diagnostic_coverage': 'Диагностировано, все возрасты, %',
    'diagnosed_all_ages_pct': 'Диагностированные, % населения',
    'population_0_49': 'Население 0–49 лет, чел.',
    'total_population': 'Численность населения, чел.',
    'm694v_homo_in_affected_pct': 'Гомозиготы M694V среди больных, %',
    'compound_in_affected_pct': 'Компаунд-гетерозиготы у больных, %',
    'hetero_in_affected_pct': 'Гетерозиготы среди больных, %',
    'other_homo_in_affected_pct': 'Другие гомозиготы среди больных, %',
    'm694v_homo_absolute': 'Больные гомозиготы M694V, чел.',
    'm694v_homo_prevalence_pct': 'Гомозиготы M694V с FMF, % населения',
    'affected_all_ages': 'Больные FMF, все возрасты, чел.',
    'carriers_all_ages': 'Носители (N/M), все возрасты, чел.',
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
# Рисунки делаются в размер полосы набора (~16,5 см = 6,5 дюйма) и вставляются без
# масштабирования, поэтому кегль на рисунке равен кеглю на странице: 12 pt — подписи осей
# и заголовки панелей, 11 pt — деления, легенда, надписи внутри графика.
TEXT_WIDTH = 6.5         # дюймов: ширина рисунка во всю полосу
FONT_SIZE = 12
FONT_SIZE_SMALL = 11


def apply_style():
    plt.rcParams.update({
        'figure.facecolor': SURFACE,
        'axes.facecolor': SURFACE,
        'savefig.facecolor': SURFACE,
        'axes.edgecolor': INK,
        'axes.linewidth': 0.8,
        'axes.labelcolor': INK,
        'axes.titlecolor': INK,
        'axes.titlesize': FONT_SIZE,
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
        'font.size': FONT_SIZE,
        'axes.labelsize': FONT_SIZE,
        'xtick.labelsize': FONT_SIZE_SMALL,
        'ytick.labelsize': FONT_SIZE_SMALL,
        'legend.frameon': True,        # легенды внутри графика — в рамке; под графиком — без
        'legend.edgecolor': INK,
        'legend.fancybox': False,
        'legend.framealpha': 1,
        'legend.fontsize': FONT_SIZE_SMALL,
        'legend.handlelength': 2.6,
        'legend.columnspacing': 1.5,
    })


def new_figure(figsize=(TEXT_WIDTH, 4.0)):
    apply_style()
    fig, ax = plt.subplots(figsize=figsize)
    return fig, ax


# Отметки на оси времени: (год, подпись в легенде, тип линии)
TIMELINE_MARKS = [(INTERVENTION_YEAR, f'начало скрининга ({INTERVENTION_YEAR} г.)', (0, (1, 2))),
                  (PGT_YEAR, f'начало ПГТ ({PGT_YEAR} г.)', (0, (4, 2, 1, 2)))]


def timeline_handles(pgt: bool = True) -> list:
    """Элементы легенды для отметок 2010 и 2018 гг."""
    return [Line2D([0], [0], color=MUTED, lw=0.9, ls=ls, label=label)
            for year, label, ls in TIMELINE_MARKS if pgt or year != PGT_YEAR]


def add_timeline_marks(ax, pgt: bool = True):
    """2010 — начало скрининга, 2018 — доступен ПГТ: тонкие серые вертикали без подписей."""
    for year, _, ls in TIMELINE_MARKS:
        if pgt or year != PGT_YEAR:
            ax.axvline(year, color=MUTED, lw=0.9, ls=ls, zorder=1)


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


def scenario_legend(ax, keys, band: bool = True, extra=None, marks: bool = True, pgt: bool = True):
    """
    Легенда под графиком в два столбца: слева сценарии, справа полоса и отметки
    2010/2018 гг. Внутри области данных ничего не закрывает.
    """
    left = [Line2D([0], [0], color=SCENARIOS[k]['color'], ls=SCENARIOS[k]['linestyle'], lw=1.5,
                   label=SCENARIOS[k]['label']) for k in keys]
    right = [Patch(facecolor=BAND_COLOR, lw=0, label=BAND_LABEL)] if band else []
    if marks:
        right += timeline_handles(pgt)
    if extra:
        right += extra
    return legend_below(ax, left, right)


def legend_below(ax, left: list, right: list = (), ncol: int = None):
    """
    Легенда под осью: два столбца (left, right), пустые места заполняются невидимыми элементами.
    Точное место (сразу под подписью оси X) выставляется в save(), когда известны размеры текста.
    """
    rows = max(len(left), len(right))
    blank = Line2D([0], [0], color='none', label=' ')
    handles = list(left) + [blank] * (rows - len(left)) + list(right) + [blank] * (rows - len(right))
    if not right:
        handles = list(left)
    leg = ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.16),
                    ncol=ncol or (2 if right else 1), borderaxespad=0, frameon=False)
    leg._fmf_below = True
    return leg


def _place_legends_below(fig, gap_pt: float = 8):
    """Легенды из legend_below — вплотную под подписями оси X (не наезжают при любом кегле)."""
    legends = [(ax, ax.get_legend()) for ax in fig.axes
               if ax.get_legend() is not None and getattr(ax.get_legend(), '_fmf_below', False)]
    if not legends:
        return
    renderer = fig.canvas.get_renderer()
    for ax, leg in legends:
        bottom = ax.xaxis.get_tightbbox(renderer).y0           # нижний край делений и подписи оси, px
        y = bottom - gap_pt * fig.dpi / 72
        y_axes = ax.transAxes.inverted().transform((0, y))[1]
        leg.set_bbox_to_anchor((0.5, y_axes), transform=ax.transAxes)


class _CommaFormatter(ScalarFormatter):
    """Обычные подписи делений, но с десятичной запятой и пробелом между разрядами (500 000)."""
    def __call__(self, x, pos=None):
        # разряды отделяются, если на оси есть числа от 10 000 — тогда у всех чисел от 1000
        # (иначе на одной оси «8000» и «10 000» выглядят по-разному)
        big = any(abs(v) >= 10_000 for v in getattr(self, 'locs', []))
        if big and abs(x) >= 1000 and float(x).is_integer():
            return f'{int(x):,}'.replace(',', '\u2009').replace('-', '−')
        return super().__call__(x, pos).replace('.', ',')

    def get_offset(self):
        return super().get_offset().replace('.', ',')


def _use_decimal_comma(fig):
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if type(axis.get_major_formatter()) is ScalarFormatter:
                axis.set_major_formatter(_CommaFormatter(useOffset=False))


def _wrap_long_labels(fig):
    """
    Подпись оси Y, которая длиннее высоты графика, переносится на две строки (по
    измеренной длине текста, а не по числу знаков), иначе её край обрезается.
    """
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        label = ax.yaxis.label
        text = label.get_text()
        if not text or '\n' in text:
            continue
        if label.get_window_extent(renderer).height > ax.get_window_extent(renderer).height * 0.98:
            label.set_text(_split_in_two(text))


def _split_in_two(text: str) -> str:
    """Делит подпись на две строки по пробелу так, чтобы длинная строка была как можно короче."""
    words = text.split(' ')
    best = min(range(1, len(words)),
               key=lambda i: max(len(' '.join(words[:i])), len(' '.join(words[i:]))), default=None)
    return text if best is None else ' '.join(words[:best]) + '\n' + ' '.join(words[best:])


def save(fig, path: str):
    _use_decimal_comma(fig)
    # tight_layout уменьшает ось под легенду, поэтому длину подписи сверяем уже после него
    fig.tight_layout()
    _wrap_long_labels(fig)
    fig.tight_layout()
    _place_legends_below(fig)
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
