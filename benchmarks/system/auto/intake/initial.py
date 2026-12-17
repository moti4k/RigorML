"""Local, inspectable routing suggestions. Explicit settings always win. No authorization."""

import re
import unicodedata


DOMAINS = {
    "market": r"\b(hft|pnl|crypto\w*|bitcoin|btc|trading|stocks?|equities|bid.ask|tickers?|forex|futures?|ohlcv|polymarket|kalshi|order.?book\w*|liquidity|market making|fills?|slippage|return[s]? on|price impact|asset prices?|трейд\w*|бирж\w*|акци[яиюйех]\w*|стакан\w*|котиров\w*|облигаци\w*|спред\w*|крипт\w*|маркетмейк\w*|фьючерс\w*|торгов\w*|ликвидност\w*|проскальзыван\w*|доходност\w*|биткоин\w*)\b",
    "retrieval": r"\b(retriev\w*|recommen\w*|re.?rank\w*|ranking|rank|search|ndcg|mrr|matching|nearest neighbou?r|top.?k|similar (items|products|documents)|repeat purchase\w*|поиск\w*|ищ[еи]\w*|выдач\w*|рекоменд\w*|рекомендац\w*|ранж\w*|похож\w*|релевант\w*|повторн\w* покуп\w*)\b",
    "series": r"\b(forecast\w*|timeseries|time.series|next (day|week|month|hour|year|quarter)|daily|hourly|monthly|demand|lagged|seasonal\w*|seasonality|sensor\w*|through time|multistep|prediction horizon|временн\w* ряд\w*|сезонн\w*|динамик\w*|спрос\w*|ряд[аы]?|датчик\w*|завтра|продаж\w*|почасов\w*|ежеднев\w*|на (недел\w*|месяц\w*|год\w*|сутки)|следующ\w* (недел\w*|месяц\w*|день|час\w*|год\w*))\b",
    "vision": r"\b(image\w*|pictures?|photos?|videos?|camera\w*|pixels?|scans?|ct|mri|x.?rays?|ocr|bounding box\w*|visual|object detection|computer vision|radiograph\w*|satellite|masks?|фото\w*|видео\w*|изображ\w*|сним\w*|кадр\w*|картин\w*|пиксел\w*|мрт|кт|рентген\w*|камер\w*|маск[аиу]|спутников\w*)\b",
    "text": r"\b(text\w*|documents?|summari\w*|sentiment\w*|spam|language\w*|translations?|tokens?|nlp|llms?|chat\w*|email\w*|messages?|reviews?|comments?|tweets?|articles?|tickets?|qa|corpus|текст\w*|письм\w*|спам\w*|тональност\w*|отзыв\w*|перевод\w*|жалоб\w*|документ\w*|сообщени\w*|обращени\w*|коммент\w*|новост\w*|чат\w*|языков\w*|суммаризаци\w*|токен\w*|корпус\w*)\b",
}
PURPOSES = {
    "competition": r"\b(kaggl\w*|competit\w*|submission\w*|contest\w*|leaderboard\w*|hackathon\w*|drivendata|сорев\w*|конкурс\w*|хакатон\w*|к[аеэ]г[г]?л\w*|сабмит\w*|контест\w*|лидерборд\w*)\b",
    "production": r"\b(prod|production|deploy\w*|rollout|serve|serving|p9[59]|sla|real.time|api|latency|inference|mobile app|live system|внедр\w*|прод[аеу]?|продакш\w*|проде|промышлен\w*|боев\w*|приложени\w*|сервис\w*|онлайн|задержк\w*|реальном времени)\b",
    "research": r"\b(research\w*|stud[yies]+|paper\w*|hypothes\w*|scientific|ablat\w*|replicat\w*|experiment\w*|reproduce|investigat\w*|thesis|исслед\w*|стать\w*|научн\w*|гипотез\w*|воспроиз\w*|абляци\w*|эксперимент\w*|диплом\w*|диссертаци\w*)\b",
}
DATA = {
    "missing": r"\b(нет (?:пока |еще |никаких |размеченных |своих )?(?:данных|датасета|выборки|разметки|истории|логов|доступа|файлов|примеров)|(?:данных|датасета|выборки|разметки|истории|логов|доступа|файлов|примеров) (?:пока |еще |у меня )?(?:нет|не[тд]\w*|не собран\w*)|собрать с нуля|без данных|где (?:взять|найти|достать)|no (?:training |labeled |labelled |usable |historical |available )?(?:data\w*|labels?|files?|records?|examples?|access|samples?|logs?|history|images?)|without (?:any )?(?:data\w*|labels?)|(?:don't|do not|doesn't|don't yet) have (?:any |a )?(?:data\w*|labels?|access)|data\w* (?:is |are )?(?:unavailable|missing|not (?:yet )?collected)|need (?:a |to collect )?dataset)\b",
    "thin": r"\b(only|just|very few|few|handful|small (sample|data\w*|set)|scarce|tiny|limited (?:data\w*|labels?)|not enough|too little|мало|мал[ао]я|небольш\w*|скудн\w*|всего|маленьк\w*|горст\w*|не хватает|пара десятков|только \d+)\b",
    "ready": r"\b(csv|parquet|xlsx|attached|provided|ready|collected|in (?:the |my )?(?:repo\w*|folder|directory)|we have|i have|available|uploaded|downloaded|готов\w*|собра[нл]\w*|прилож\w*|доступн\w*|загруз\w*|при[кк]реп\w*|леж[аи]т|папке|есть|выгруз\w*|скача\w*)\b",
}


def hints(goal, *, domain=None, purpose=None, data=None):
    text = unicodedata.normalize("NFKC", goal).casefold().replace("ё", "е").replace("’", "'")
    text = " ".join(text.split())
    result = {}
    for key, patterns, default, explicit in [
        ("domain", DOMAINS, "general", domain), ("purpose", PURPOSES, "general", purpose),
        ("data", DATA, "unknown", data),
    ]:
        signals = [k for k, pattern in patterns.items() if re.search(pattern, text)]
        chosen = signals[0] if signals else default
        if key == "data" and chosen == "thin" and not re.search(
            r"\d|examples?|data|labels?|samples?|rows?|few|scarce|handful|данн|пример|размет|наблюд|выборк|мало", text
        ):
            chosen = "unknown"
        result[key] = dict(value=explicit or chosen, origin="explicit" if explicit else
                           "suggested" if chosen != default else "unknown", signals=signals)
    return result
