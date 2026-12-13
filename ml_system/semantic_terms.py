"""Small offline English/Russian vocabulary for the ML evidence index."""

from functools import lru_cache
import re
import unicodedata

from nltk.stem.snowball import SnowballStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


_STOP = ENGLISH_STOP_WORDS | frozenset("""
    able need use using used data dataset task method build new model compare test train training
    better good result different just really want help improve predict prediction like set value
    input output make given available possible find problem example run fit
    без бы был были будет в во все вот где да для до его если есть еще же за зачем из или
    как какие какой кто когда ли мне на надо нам не нет но нужно он от по под при про что
    чем чём чем только уже это эта эти для чтобы есть со тут где почему нам так пусть
    данные данных задачу задача модель модели обучить улучшить сделать можно предсказать
""".split())
_EN = SnowballStemmer("english")
_RU = SnowballStemmer("russian")


def words(text):
    tokens = re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold().replace("ё", "е"))
    return [t for t in tokens if len(t) > 1 and t not in _STOP and not t.isdigit()]


@lru_cache(maxsize=16384)
def _stem(token):
    return (_RU if "а" <= token[0] <= "я" else _EN).stem(token)


# Facets can overlap. They connect language, observables and familiar method families.
# Query and document use the same mapping. No catalogue or benchmark IDs are features.
_GROUPS = """
forecast future horizon ahead forecasting прогноз прогнозирование будущее горизонт вперед
history past preceding yesterday recent trailing история прошлое предыдущий недавний вчера ретроспектива
lag offset delayed delay лаг сдвиг задержка запаздывание
recursive autoregressive rollout feedback рекурсивный авторегрессия пошаговый
direct independent separate separately independently отдельный отдельно прямой независимо
window lookback rolling moving окно скользящий
series sequence sequential temporal chronology time временной время последовательность ряд хронология
calendar schedule scheduled holiday promotion known calendar event dates календарь расписание выходной праздник акция промо дата
cutoff origin issuance release publication available availability known beforehand отсечка публикация заранее доступность известный
season periodic seasonal annually cycle cyclic seasonality period seasonal период сезон годовой периодичность циклический
hour hourly intraday morning evening daily час часовой утро вечер сутки суточный
weekday weekend workingday workday weekdays будни рабочий выходной будний
demand sales count traffic demand потребление спрос продажи поток нагрузка
trend drift shift regime change distribution смещение сдвиг дрейф режим изменение распределение тренд
scale normalization normalize standardize rescale magnitude amplitude scaling масштаб нормализация амплитуда нормировать
residual error mistake wrong fail residuals ошибки ошибка промах остаток
channel multivariate cross parallel simultaneous synchronized channels synchronized канал многомерный одновременно синхронный
peer neighbors neighbour nearby nearest similar similarity related сосед ближайший похожий сходство близкий
aggregate sum total hierarchy reconcile coherent alignment parent subtotal child согласование иерархия сумма итог общий уровень
group subject user patient client customer person author session entity identity individual device repeated человек пользователь клиент пациент автор группа объект сессия устройство повторный
split fold validation validate disjoint holdout unseen held separate leakage утечка валидация разбиение выборка отложенный фолд проверка
domain shift source site hospital environment location unseen источник домен площадка сайт больница условия новый
copy duplicate overlap repeated replication same identical near twins template matched дубль дубликат копия повтор повторяться совпадение шаблон одинаковый
repository code programming commit project software bug patch repository репозиторий код проект программа коммит исправление
agent search mle experiment iteration agentic diagnostic history memory агент поиск эксперимент история память диагностика
verified receipt audit record check reproducible проверка подтверждение журнал воспроизводимость
ranking order rerank ranked relevance relevance best priority position rank sorting sort ранжирование ранг список релевантность порядок сортировка позиция
candidate pool shortlist options option alternatives items slate choices вариант кандидат список выбор элемент
query request question prompt запрос вопрос
answer option choice multiple response ответ вариант
retrieval retrieve search nearest recall document corpus passage index искать поиск найти документ индекс выдача полнота
dense semantic embedding vector вектор плотный эмбеддинг смысловой семантический
sparse lexical keyword bm25 разреженный лексический ключевой
interaction align token late pair pairwise correspondence alignment соответствие пара взаимодействие сопоставление
negative hard confusable difficult incorrect negative distractor negative отрицательный трудный сложный неверный
positive true correct положительный верный
classification classifier class classes category categorical nominal discrete категория класс классификация категориальный
table tabular row record column structured feature field табличный таблица строка столбец поле признак
rare unseen infrequent tail cardinality unique singleton rare sparse редкий хвост уникальный частота
frequency count occurrence statistic support rate частота счетчик статистика количество доля
small few scarce tiny low limited little handful малый мало немного небольшой малоразмерный
context demo demonstration shot prompt example пример контекст демонстрация
tree forest boosting boosted catboost lightgbm random partition split дерево лес бустинг разбиение
linear ridge logistic regression regression линейный регрессия логистический
probability probabilistic confidence uncertain uncertainty entropy reliability likelihood шанс вероятность уверенность неопределенность
calibration calibrate reliability temperature overconfident adjust bias bias corrected калибровка откалибровать завышенный смещение поправка
quantile coverage confidence bound interval range conformal bounds lower upper интервал покрытие квантиль граница диапазон
ensemble combine blend mixture fuse fusion joint merge vote voting average averaging ансамбль смесь объединить объединение усреднение среднее голосование
weight weighted coefficient contribution negative nonnegative вес коэффициент взвешенный
stack stacking oof logit outoffold стек стекинг логит
multiple multitask auxiliary multioutput several joint output target многозадачный несколько цель целевой
label annotation supervision annotated labeled groundtruth разметка метка подписанный размеченный
partial incomplete missing masked unknown mask ignore absent subset частичный неполный пропуск отсутствовать маска неизвестный
unlabeled unlabeled unlabelled self pretrain pretraining transductive предобучение неразмеченный самообучение
privileged training auxiliary unavailable teacher privileged вспомогательный дополнительный недоступный учитель
text document writing article review email message comment phrase literary short текст сообщение отзыв письмо фраза статья
character char characterwise letter spelling misspelling typo punctuation symbol символ буква опечатка орфография
word token vocabulary dictionary ngram lexical слово словарь токен лексика
cap limit memory bounded finite size fixed budget budgeted cheap limited restrict лимит ограничение бюджет объем размер память дешевый
runtime latency inference compute cost resource expensive speed fast early expensive скорость задержка время стоимость дорогой вычисление ресурс
adaptive allocate selective routing threshold easy hard difficulty confidence adapt адаптивный порог сложность простой сложный распределить
fallback failure exception crash invalid robust malformed broken retry reserve сбой ошибка резервный отказ сломанный
image visual vision picture photograph frame photo rgb color pixel scene изображение картинка цвет кадр снимок фотография пиксель
spatial region local location area patch crop tile coordinate area localized пространственный локальный область участок фрагмент координата
segmentation foreground background mask pixelwise shape contour target область маска контур форма сегментация фон силуэт
brightness contrast illumination lighting dark shadow яркость освещение свет контраст тень
geometry rotation rotate reflection flip mirror dihedral orientation symmetry invariant symmetric поворот вращение симметрия инвариантный отражение ориентация
augmentation transform views perturbation encoding representation преобразование аугментация представление ракурс кодировка
convolution convolutional cnn network conv свертка сверточный сеть
pretrained frozen backbone encoder representation checkpoint probe encoder готовый предобученный замороженный энкодер
audio speech transcript transcription sound voice recognition utterance asr аудио речь распознавание расшифровка голос звук
trace waveform signal digitization curve crossing path line кривая сигнал пересечение линия траектория оцифровка
timestamp onset event tolerance detection location boundary событие допуск обнаружение начало момент граница
market trade execution price return exchange trading cost fee quote spread рынок цена торги сделка котировка комиссия доходность
orderbook book bid ask order depth queue imbalance volume depth заявка стакан очередь дисбаланс объем
material crystal atom lattice atomic bond chemistry molecule structure кристалл атом решетка связь молекула материал
game action agent imitation policy player simulator reward moves игра действие имитация игрок стратегия награда
"""
_FACETS = {}
for group in _GROUPS.strip().splitlines():
    name, *aliases = group.split()
    for alias in (name, *aliases):
        _FACETS.setdefault(_stem(alias), set()).add("@" + name)


def concepts(tokens):
    """Emit stem features and shared language-independent facets."""
    for token in tokens:
        stem = _stem(token)
        yield stem
        yield from sorted(_FACETS.get(stem, ()))
