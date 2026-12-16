"""Standalone Story Prompt Movie Recommender.

A five-layer, non-LLM retrieval pipeline built on top of the existing
``RecommenderEngine`` vector store plus a lazy, local CPU-only
Qwen3-Embedding-0.6B encoder stored in ``qwen 0.6``.

Layers
------
1. Bilingual (Persian + English) rule-based prompt parser / entity extractor.
2. Dual semantic retrieval (overview + plot vectors with adaptive blending).
3. Lexical boost from SQLite FTS5 plus a compact Persian motif map.
4. Anchor movie/director fusion and pseudo-relevance feedback (PRF).
5. Hard constraints, soft genre boost, dynamic quality multiplier and hydration.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import threading
import time
from typing import Any, Callable

import numpy as np

from recommender import DEFAULT_ALPHA, RecommenderEngine

LOG = logging.getLogger("cinevault.story")

QWEN_DIR_NAME = "qwen 0.6"
DEFAULT_QUERY_TEMPLATE = (
    "Instruct: Given a movie plot or description query, retrieve relevant movies\nQuery:"
)


class StoryModelError(RuntimeError):
    """Raised when the local Qwen3 embedding model cannot be loaded or run."""


# --------------------------------------------------------------------------- #
# Text normalization & helpers
# --------------------------------------------------------------------------- #

_ARABIC_DIGITS = str.maketrans(
    "۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩",
    "01234567890123456789",
)

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


def normalize_text(text: Any) -> str:
    """Normalize Persian/Arabic digits, Arabic ی/ک and ZWNJ/whitespace."""
    value = str(text or "")
    value = value.translate(_ARABIC_DIGITS)
    value = (
        value.replace("ي", "ی")
        .replace("ك", "ک")
        .replace("ۀ", "ه")
        .replace("ة", "ه")
        .replace("\u200c", " ")
        .replace("\u200f", " ")
        .replace("\u200e", " ")
    )
    return re.sub(r"\s+", " ", value).strip()


def normalize_key(text: Any) -> str:
    """Lowercase, punctuation-free key used for dictionaries and titles."""
    value = normalize_text(text).lower()
    value = re.sub(r"[^\w\s]", " ", value, flags=re.UNICODE)
    return re.sub(r"\s+", " ", value).strip()


def _overlaps(span: tuple[int, int], spans: list[tuple[int, int]]) -> bool:
    start, end = span
    return any(start < other_end and end > other_start for other_start, other_end in spans)


def _blank_spans(text: str, spans: list[tuple[int, int]]) -> str:
    if not spans:
        return text
    chars = list(text)
    for start, end in spans:
        a = max(0, int(start))
        b = min(len(chars), int(end))
        for i in range(a, b):
            chars[i] = " "
    return "".join(chars)


EN_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "with", "without",
    "of", "to", "in", "on", "at", "for", "from", "by", "about", "as", "is",
    "are", "was", "were", "be", "been", "being", "that", "this", "these",
    "those", "it", "its", "he", "she", "they", "them", "his", "her", "hers",
    "him", "we", "you", "i", "me", "my", "your", "our", "their", "not", "no",
    "yes", "very", "too", "so", "just", "like", "into", "over", "after",
    "before", "during", "while", "where", "when", "who", "whom", "which",
    "what", "why", "how", "there", "here", "have", "has", "had", "do", "does",
    "did", "will", "would", "can", "could", "should", "may", "might", "must",
    "more", "most", "some", "any", "all", "both", "each", "few", "many",
    "much", "other", "another", "one", "two", "new", "old", "movie", "film",
    "films", "movies", "story", "stories", "cinema", "watch", "watching",
    "looking", "find", "recommend", "suggest", "please", "really", "kind",
    "sort", "vibe", "mood", "feel", "feeling", "set", "around", "something",
    "anything", "them", "it's", "that's",
}

PERSIAN_STOPWORDS = {
    "و", "یا", "که", "از", "به", "در", "با", "برای", "را", "این", "آن", "یه",
    "یک", "فیلم", "فیلمی", "سینمایی", "درباره", "مثل", "شبیه", "مانند",
    "بعد", "قبل", "تا", "هم", "همه", "هر", "چه", "چی", "کدام", "ولی", "اما",
    "اگر", "وقتی", "چون", "زیرا", "بر", "روی", "توی", "داخل", "بیرون", "بود",
    "باشد", "هست", "نیست", "داره", "دارد", "شده", "شد", "کنه", "کن", "بده",
    "بگو", "پیدا", "کردن", "کنم", "کنی", "ما", "من", "تو", "او", "اون",
    "اینها", "آنها", "خیلی", "بسیار", "یکم", "کمی", "حال", "هوای", "داستان",
    "قصه", "روایت", "سریال",
}

STOPWORDS = EN_STOPWORDS | PERSIAN_STOPWORDS

COMMON_TITLE_WORDS = {
    "the", "a", "an", "her", "his", "him", "she", "he", "you", "me", "us",
    "we", "it", "its", "up", "run", "man", "men", "woman", "women", "girl",
    "boy", "life", "love", "home", "time", "war", "room", "house", "city",
    "world", "night", "day", "dark", "dead", "death", "story", "film",
    "movie", "part", "last", "first", "new", "old", "little", "big", "good",
    "bad", "journey", "space", "way", "one", "two", "three", "best", "lost",
    "secret", "secrets", "dream", "dreams", "heart", "road", "place", "places",
}

AMBIGUOUS_TITLE_KEYS = {
    "her", "up", "it", "us", "run", "man", "the", "life", "love", "home",
    "time", "war", "room", "the room", "the man", "the girl", "the boy",
    "the house", "the city", "the world", "the dark", "the dead", "the end",
    "the way", "the story", "the film", "the movie", "the night", "the day",
    "the war", "the life", "the love", "the time", "the home", "the road",
    "her journey", "through space", "journey through", "in space",
}

# --------------------------------------------------------------------------- #
# Bilingual constraint dictionaries (normalized keys)
# --------------------------------------------------------------------------- #

CANONICAL_GENRES = [
    "Action", "Adventure", "Animation", "Biography", "Comedy", "Crime",
    "Documentary", "Drama", "Family", "Fantasy", "Film Noir", "History",
    "Horror", "Music", "Musical", "Mystery", "Romance", "Science Fiction",
    "Sport", "Thriller", "TV Movie", "War", "Western",
]
GENRE_BIT_LOOKUP: dict[str, int] = {g.lower(): i for i, g in enumerate(CANONICAL_GENRES)}
GENRE_BIT_LOOKUP.update({
    "sci-fi": GENRE_BIT_LOOKUP["science fiction"],
    "scifi": GENRE_BIT_LOOKUP["science fiction"],
    "sci fi": GENRE_BIT_LOOKUP["science fiction"],
    "film-noir": GENRE_BIT_LOOKUP["film noir"],
})

GENRE_TERMS_RAW: list[tuple[str, str, tuple[str, ...]]] = [
    ("علمی تخیلی", "Science Fiction", ()),
    ("علمی-تخیلی", "Science Fiction", ()),
    ("سای فای", "Science Fiction", ()),
    ("سایفای", "Science Fiction", ()),
    ("science fiction", "Science Fiction", ()),
    ("sci-fi", "Science Fiction", ()),
    ("sci fi", "Science Fiction", ()),
    ("scifi", "Science Fiction", ()),
    ("ترسناک", "Horror", ()),
    ("وحشت", "Horror", ()),
    ("horror", "Horror", ()),
    ("scary", "Horror", ()),
    ("کمدی", "Comedy", ()),
    ("طنز", "Comedy", ()),
    ("comedy", "Comedy", ()),
    ("funny", "Comedy", ()),
    ("جنایی", "Crime", ()),
    ("crime", "Crime", ()),
    ("معمایی", "Mystery", ()),
    ("مرموز", "Mystery", ()),
    ("mystery", "Mystery", ()),
    ("هیجان انگیز", "Thriller", ()),
    ("تریلر", "Thriller", ()),
    ("دلهره آور", "Thriller", ()),
    ("thriller", "Thriller", ()),
    ("suspense", "Thriller", ()),
    ("عاشقانه", "Romance", ()),
    ("رمانتیک", "Romance", ()),
    ("romance", "Romance", ()),
    ("romantic", "Romance", ()),
    ("درام", "Drama", ()),
    ("drama", "Drama", ()),
    ("اکشن", "Action", ()),
    ("action", "Action", ()),
    ("انیمیشن", "Animation", ()),
    ("انیمه", "Animation", ("ja",)),
    ("animation", "Animation", ()),
    ("anime", "Animation", ("ja",)),
    ("فانتزی", "Fantasy", ()),
    ("fantasy", "Fantasy", ()),
    ("جنگی", "War", ()),
    ("war", "War", ()),
    ("مستند", "Documentary", ()),
    ("documentary", "Documentary", ()),
    ("خانوادگی", "Family", ()),
    ("family", "Family", ()),
    ("تاریخی", "History", ()),
    ("historical", "History", ()),
    ("history", "History", ()),
    ("وسترن", "Western", ()),
    ("western", "Western", ()),
    ("موزیکال", "Musical", ()),
    ("musical", "Musical", ()),
    ("بیوگرافی", "Biography", ()),
    ("زندگینامه", "Biography", ()),
    ("biography", "Biography", ()),
    ("biopic", "Biography", ()),
    ("ورزشی", "Sport", ()),
    ("sport", "Sport", ()),
    ("sports", "Sport", ()),
    ("ماجراجویی", "Adventure", ()),
    ("adventure", "Adventure", ()),
]

LANG_LABELS = {
    "fa": "Persian", "ko": "Korean", "ja": "Japanese", "fr": "French",
    "es": "Spanish", "hi": "Hindi", "tr": "Turkish", "de": "German",
    "it": "Italian", "en": "English", "ru": "Russian", "zh": "Chinese",
    "ar": "Arabic", "sv": "Swedish", "pl": "Polish", "pt": "Portuguese",
    "ml": "Malayalam", "ta": "Tamil", "te": "Telugu", "bn": "Bengali",
    "nl": "Dutch", "da": "Danish", "no": "Norwegian", "fi": "Finnish",
    "cs": "Czech", "el": "Greek", "he": "Hebrew", "hu": "Hungarian",
    "id": "Indonesian", "th": "Thai", "uk": "Ukrainian", "vi": "Vietnamese",
    "ro": "Romanian",
}

COUNTRY_MATCH_VARIANTS: dict[str, tuple[str, ...]] = {
    "United States": ("United States of America", "United States", "USA", "US"),
    "United Kingdom": ("United Kingdom", "UK", "Great Britain"),
    "South Korea": ("South Korea", "Korea", "Republic of Korea"),
    "Iran": ("Iran", "Islamic Republic of Iran"),
    "Japan": ("Japan",),
    "France": ("France",),
    "Spain": ("Spain",),
    "India": ("India",),
    "Turkey": ("Turkey",),
    "Germany": ("Germany", "West Germany", "East Germany"),
    "Italy": ("Italy",),
    "Russia": ("Russia", "Soviet Union"),
    "China": ("China", "Hong Kong"),
    "Sweden": ("Sweden",),
    "Poland": ("Poland",),
    "Mexico": ("Mexico",),
}

# (phrase, language code, country label or None, extra languages)
LANG_TERMS_RAW: list[tuple[str, str, str | None, tuple[str, ...]]] = [
    ("ایرانی", "fa", "Iran", ()),
    ("فارسی", "fa", None, ()),
    ("persian", "fa", None, ()),
    ("iranian", "fa", "Iran", ()),
    ("farsi", "fa", None, ()),
    ("کره ای", "ko", "South Korea", ()),
    ("کره", "ko", "South Korea", ()),
    ("korean", "ko", "South Korea", ()),
    ("korea", "ko", "South Korea", ()),
    ("ژاپنی", "ja", "Japan", ()),
    ("japanese", "ja", "Japan", ()),
    ("فرانسوی", "fr", "France", ()),
    ("french", "fr", "France", ()),
    ("اسپانیایی", "es", "Spain", ()),
    ("spanish", "es", "Spain", ()),
    ("هندی", "hi", "India", ()),
    ("بالیوود", "hi", "India", ()),
    ("hindi", "hi", "India", ()),
    ("bollywood", "hi", "India", ()),
    ("indian", "hi", "India", ()),
    ("ترکی", "tr", "Turkey", ()),
    ("turkish", "tr", "Turkey", ()),
    ("آلمانی", "de", "Germany", ()),
    ("german", "de", "Germany", ()),
    ("ایتالیایی", "it", "Italy", ()),
    ("italian", "it", "Italy", ()),
    ("انگلیسی", "en", None, ()),
    ("آمریکایی", "en", "United States", ()),
    ("american", "en", "United States", ()),
    ("english", "en", None, ()),
    ("hollywood", "en", "United States", ()),
    ("روسی", "ru", "Russia", ()),
    ("russian", "ru", "Russia", ()),
    ("چینی", "zh", "China", ()),
    ("chinese", "zh", "China", ()),
    ("عربی", "ar", None, ()),
    ("arabic", "ar", None, ()),
    ("سوئدی", "sv", "Sweden", ()),
    ("swedish", "sv", "Sweden", ()),
    ("لهستانی", "pl", "Poland", ()),
    ("polish", "pl", "Poland", ()),
    ("مکزیکی", "es", "Mexico", ()),
    ("mexican", "es", "Mexico", ()),
]

COUNTRY_TERMS_RAW: list[tuple[str, str]] = [
    ("ایران", "Iran"),
    ("آمریکا", "United States"),
    ("امریکا", "United States"),
    ("انگلیس", "United Kingdom"),
    ("بریتانیا", "United Kingdom"),
    ("کره جنوبی", "South Korea"),
    ("ژاپن", "Japan"),
    ("فرانسه", "France"),
    ("اسپانیا", "Spain"),
    ("هند", "India"),
    ("ترکیه", "Turkey"),
    ("آلمان", "Germany"),
    ("ایتالیا", "Italy"),
    ("روسیه", "Russia"),
    ("چین", "China"),
    ("مکزیک", "Mexico"),
    ("سوئد", "Sweden"),
    ("لهستان", "Poland"),
    ("usa", "United States"),
    ("united states", "United States"),
    ("america", "United States"),
    ("uk", "United Kingdom"),
    ("britain", "United Kingdom"),
    ("south korea", "South Korea"),
    ("japan", "Japan"),
    ("france", "France"),
    ("spain", "Spain"),
    ("india", "India"),
    ("turkey", "Turkey"),
    ("germany", "Germany"),
    ("italy", "Italy"),
    ("russia", "Russia"),
    ("china", "China"),
    ("mexico", "Mexico"),
    ("sweden", "Sweden"),
    ("poland", "Poland"),
]

# Motif map: Persian cinematic concepts -> English FTS expansion terms.
MOTIF_MAP: dict[str, str] = {
    "سرقت": "heist robbery steal",
    "زندان": "prison escape",
    "حافظه": "memory amnesia",
    "سفر در زمان": "time travel",
    "هوش مصنوعی": "artificial intelligence",
    "قاتل زنجیره ای": "serial killer",
    "قاتل": "killer murder",
    "انتقام": "revenge",
    "زیردریایی": "submarine",
    "شطرنج": "chess",
    "فضا": "space astronaut",
    "فضانورد": "astronaut space",
    "ویروس": "virus pandemic",
    "همه گیری": "pandemic virus",
    "دادگاه": "courtroom trial",
    "جاسوس": "spy espionage",
    "آلزایمر": "alzheimer dementia",
    "تایم لوپ": "time loop",
    "حلقه زمانی": "time loop",
    "زامبی": "zombie",
    "رستوران": "chef restaurant",
    "موسیقی": "musician music",
    "بقا": "survival",
    "خیانت": "betrayal",
    "آدم ربایی": "kidnapping",
    "گروگان": "hostage",
    "پلیس": "detective police",
    "کارآگاه": "detective",
    "همسر": "wife husband",
    "یادداشت": "notes memory",
    "تنهایی": "lonely isolation",
    "کشتی": "ship ocean",
    "جزیره": "island",
    "دوستی": "friendship",
    "خانواده": "family",
    "عشق": "love romance",
    "مدرسه": "school teacher",
    "دانشجو": "student college",
    "دانشمند": "scientist",
    "ربات": "robot",
    "هیولا": "monster",
    "روح": "ghost supernatural",
    "جادو": "magic wizard",
    "دزد": "thief heist",
    "پول": "money",
    "قتل": "murder",
    "مرگ": "death",
    "بیمارستان": "hospital doctor",
    "روانپزشک": "psychiatrist therapy",
    "کابوس": "dream nightmare",
    "خواب": "dream sleep",
    "آینده": "future dystopia",
    "سیاره": "planet",
    "مریخ": "mars",
    "دایناسور": "dinosaur",
    "فرار": "escape",
    "مسابقه": "race competition",
    "بوکس": "boxing",
    "فوتبال": "football soccer",
    "فیلم برداری": "film making",
    "هتل": "hotel",
    "قطار": "train",
    "هواپیما": "airplane",
    "دریا": "sea ocean",
    "کوه": "mountain",
    "روستا": "village",
    "شهر": "city",
    "عروسی": "wedding",
    "سالگرد": "anniversary",
    "هدیه": "gift",
    "نامه": "letter",
    "کتاب": "book writer",
    "نقاش": "painter artist",
    "عکاس": "photographer",
    "خبرنگار": "journalist reporter",
    "وکیل": "lawyer",
    "دکتر": "doctor",
    "معلم": "teacher",
    "سرباز": "soldier",
    "ملکه": "queen",
    "شاه": "king",
    "شاهزاده": "prince princess",
}

# Curated Persian -> English aliases for iconic films and directors.
ICONIC_ALIASES_RAW: dict[str, tuple[str, str]] = {
    "اینسپشن": ("movie", "Inception"),
    "تلقین": ("movie", "Inception"),
    "inception": ("movie", "Inception"),
    "پدرخوانده": ("movie", "The Godfather"),
    "the godfather": ("movie", "The Godfather"),
    "میان ستاره ای": ("movie", "Interstellar"),
    "اینترستلار": ("movie", "Interstellar"),
    "اینتراستلار": ("movie", "Interstellar"),
    "interstellar": ("movie", "Interstellar"),
    "جدایی نادر از سیمین": ("movie", "A Separation"),
    "a separation": ("movie", "A Separation"),
    "شهر اشباح": ("movie", "Spirited Away"),
    "spirited away": ("movie", "Spirited Away"),
    "هری پاتر": ("movie", "Harry Potter"),
    "harry potter": ("movie", "Harry Potter"),
    "ماتریکس": ("movie", "The Matrix"),
    "the matrix": ("movie", "The Matrix"),
    "باشگاه مشت زنی": ("movie", "Fight Club"),
    "fight club": ("movie", "Fight Club"),
    "شوالیه تاریکی": ("movie", "The Dark Knight"),
    "the dark knight": ("movie", "The Dark Knight"),
    "پالپ فیکشن": ("movie", "Pulp Fiction"),
    "pulp fiction": ("movie", "Pulp Fiction"),
    "انگل": ("movie", "Parasite"),
    "parasite": ("movie", "Parasite"),
    "نولان": ("director", "Christopher Nolan"),
    "کریستوفر نولان": ("director", "Christopher Nolan"),
    "christopher nolan": ("director", "Christopher Nolan"),
    "فینچر": ("director", "David Fincher"),
    "دیوید فینچر": ("director", "David Fincher"),
    "david fincher": ("director", "David Fincher"),
    "تارانتینو": ("director", "Quentin Tarantino"),
    "کوئنتین تارانتینو": ("director", "Quentin Tarantino"),
    "quentin tarantino": ("director", "Quentin Tarantino"),
    "فرهادی": ("director", "Asghar Farhadi"),
    "اصغر فرهادی": ("director", "Asghar Farhadi"),
    "asghar farhadi": ("director", "Asghar Farhadi"),
    "میازاکی": ("director", "Hayao Miyazaki"),
    "هایائو میازاکی": ("director", "Hayao Miyazaki"),
    "hayao miyazaki": ("director", "Hayao Miyazaki"),
    "اسکورسیزی": ("director", "Martin Scorsese"),
    "مارتین اسکورسیزی": ("director", "Martin Scorsese"),
    "martin scorsese": ("director", "Martin Scorsese"),
    "استنلی کوبریک": ("director", "Stanley Kubrick"),
    "کوبریک": ("director", "Stanley Kubrick"),
    "stanley kubrick": ("director", "Stanley Kubrick"),
    "ویلنوو": ("director", "Denis Villeneuve"),
    "دنی ویلنوو": ("director", "Denis Villeneuve"),
    "denis villeneuve": ("director", "Denis Villeneuve"),
    "اسپیلبرگ": ("director", "Steven Spielberg"),
    "استیون اسپیلبرگ": ("director", "Steven Spielberg"),
    "steven spielberg": ("director", "Steven Spielberg"),
    "هیچکاک": ("director", "Alfred Hitchcock"),
    "آلفرد هیچکاک": ("director", "Alfred Hitchcock"),
    "alfred hitchcock": ("director", "Alfred Hitchcock"),
}

# Build normalized term specs & combined regexes.
_TERM_SPECS: dict[str, dict[str, Any]] = {}


def _add_term(phrase: str, kind: str, value: str, extra_langs: tuple[str, ...] = (), countries: tuple[str, ...] = ()) -> None:
    key = normalize_key(phrase)
    if not key or key in _TERM_SPECS:
        return
    _TERM_SPECS[key] = {
        "phrase": key,
        "kind": kind,
        "value": value,
        "extra_langs": extra_langs,
        "countries": countries,
    }


for _phrase, _genre, _extra in GENRE_TERMS_RAW:
    _add_term(_phrase, "genre", _genre, extra_langs=_extra)
for _phrase, _code, _country, _extra in LANG_TERMS_RAW:
    _add_term(
        _phrase,
        "lang",
        _code,
        extra_langs=_extra,
        countries=(_country,) if _country else (),
    )
for _phrase, _country in COUNTRY_TERMS_RAW:
    _add_term(_phrase, "country", _country, countries=(_country,))


def _phrase_pattern(keys: list[str]) -> re.Pattern[str]:
    ordered = sorted(set(keys), key=len, reverse=True)
    body = "|".join(re.escape(k) for k in ordered)
    return re.compile(rf"(?<![\w])(?:{body})(?![\w])", re.IGNORECASE | re.UNICODE)


_TERM_REGEX = _phrase_pattern(list(_TERM_SPECS.keys()))
_ALIAS_MAP: dict[str, tuple[str, str]] = {
    normalize_key(k): v for k, v in ICONIC_ALIASES_RAW.items()
}
_ALIAS_REGEX = _phrase_pattern(list(_ALIAS_MAP.keys()))

_NEG_PREFIX_FA = re.compile(
    r"(?<![\w])(?:بدون|غیر\s*از|به\s*جز|بجز)(?![\w])", re.IGNORECASE | re.UNICODE
)
_NEG_PREFIX_EN = re.compile(
    r"(?<![\w])(?:not|no|without|except|avoid)(?![\w])", re.IGNORECASE | re.UNICODE
)
_NEG_SUFFIX = re.compile(
    r"^\s*(?:نباشه|نباشد|نباشند|نمی\s*خوام|نمیخوام|نمی\s*خواهم|نه)(?![\w])",
    re.IGNORECASE | re.UNICODE,
)
_CLAUSE_BREAK_RE = re.compile(
    r"[.!?،؛;]|(?<![\w])(?:ولی|اما|however|but)(?![\w])",
    re.IGNORECASE | re.UNICODE,
)

_CUE_KEYS = [
    "similar to", "movies like", "films like", "in the vein of", "vibe of",
    "reminds me of", "directed by", "such as", "like", "by",
    "شبیه", "مثل", "مانند", "در سبک", "به سبک", "در حال و هوای",
    "حال و هوای", "یادآور", "کارهای", "کار های", "فیلم های", "فیلمهای", "آثار",
]
_CUE_REGEX = _phrase_pattern(_CUE_KEYS)
_CUE_FILLERS = {"the", "a", "an", "movie", "film", "films", "movies", "cinema", "فیلم", "سریال", "یه", "یک"}

_DATE_AFTER_FA = re.compile(
    r"(?<![\w])(?:بعد\s+از|پس\s+از|از)\s*(\d{4})(?:\s*به\s+بعد)?(?![\w])",
    re.IGNORECASE | re.UNICODE,
)
_DATE_AFTER_EN = re.compile(
    r"(?<![\w])(?:after|since|from)\s+(\d{4})(?![\w])", re.IGNORECASE | re.UNICODE
)
_DATE_BEFORE_FA = re.compile(
    r"(?<![\w])(?:قبل\s+از|پیش\s+از)\s*(\d{4})(?![\w])", re.IGNORECASE | re.UNICODE
)
_DATE_BEFORE_EN = re.compile(
    r"(?<![\w])(?:before|prior\s+to|until)\s+(\d{4})(?![\w])",
    re.IGNORECASE | re.UNICODE,
)
_DATE_DECADE_FA = re.compile(r"(?<![\w])دهه\s*(\d{2,4})(?![\w])", re.IGNORECASE | re.UNICODE)
_DATE_DECADE_EN = re.compile(r"(?<![\w])(\d{2,4})s(?![\w])", re.IGNORECASE | re.UNICODE)
_DATE_CLASSIC = re.compile(
    r"(?<![\w])(?:قدیمی|کلاسیک|classic)(?![\w])", re.IGNORECASE | re.UNICODE
)
_DATE_RECENT = re.compile(
    r"(?<![\w])(?:جدید|تازه|recent|new)(?![\w])", re.IGNORECASE | re.UNICODE
)
_DUR_SHORT_FILM = re.compile(
    r"(?<![\w])(?:فیلم\s+کوتاه|short\s+film)(?![\w])", re.IGNORECASE | re.UNICODE
)
_DUR_UNDER_FA = re.compile(
    r"(?<![\w])(?:زیر|کمتر\s+از)\s*(\d+)\s*دقیقه(?![\w])", re.IGNORECASE | re.UNICODE
)
_DUR_UNDER_EN = re.compile(
    r"(?<![\w])(?:under|less\s+than)\s*(\d+)\s*(?:min|mins|minutes)(?![\w])",
    re.IGNORECASE | re.UNICODE,
)
_DUR_SHORT_GENERIC = re.compile(
    r"(?<![\w])(?:کوتاه|short\s+movie)(?![\w])", re.IGNORECASE | re.UNICODE
)
_INTENT_HIDDEN = re.compile(
    r"(?<![\w])(?:ناشناخته|کمتر\s+دیده\s+شده|کمتر\s+دیده|hidden\s+gem|underrated|obscure)(?![\w])",
    re.IGNORECASE | re.UNICODE,
)
_INTENT_ACCLAIMED = re.compile(
    r"(?<![\w])(?:شاهکار|بهترین|امتیاز\s+بالا|acclaimed|masterpiece)(?![\w])",
    re.IGNORECASE | re.UNICODE,
)

def _meaningful_tokens(text: str) -> list[str]:
    tokens = _WORD_RE.findall(normalize_text(text).lower())
    return [t for t in tokens if len(t) >= 2 and t not in STOPWORDS and not t.isdigit()]


def _row_normalize(row: np.ndarray) -> np.ndarray:
    """Normalize a score row by its 5th-highest value, clipped to [0, 1]."""
    arr = np.asarray(row, dtype=np.float32)
    arr = np.maximum(arr, 0.0)
    n = arr.size
    if n == 0:
        return arr
    k = min(5, n)
    pivot = float(np.partition(arr, n - k)[n - k])
    if pivot <= 1e-6:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip(arr / pivot, 0.0, 1.0).astype(np.float32, copy=False)


def _genre_mask_for(raw: Any) -> int:
    if not raw:
        return 0
    mask = 0
    for part in str(raw).split(","):
        bit = GENRE_BIT_LOOKUP.get(part.strip().lower())
        if bit is not None:
            mask |= 1 << bit
    return mask


def _short_genre(name: str) -> str:
    return "Sci-Fi" if name == "Science Fiction" else name


_PERSIAN_RE = re.compile(r"[\u0600-\u06FF]")


def _is_persian(text: str) -> bool:
    return bool(_PERSIAN_RE.search(text or ""))


class StorySearchEngine:
    """Five-layer story prompt retrieval engine wired to a RecommenderEngine."""

    def __init__(
        self,
        engine: RecommenderEngine,
        base_dir: str | None = None,
        encode_fn: Callable[[str], Any] | None = None,
    ) -> None:
        self.engine = engine
        self.base_dir = base_dir or getattr(engine, "base_dir", os.path.dirname(os.path.abspath(__file__)))
        self.db_path = getattr(engine, "db_path", os.path.join(self.base_dir, "movies.db"))
        self.model_dir = self._resolve_model_dir(os.path.join(self.base_dir, QWEN_DIR_NAME))
        self.model_found = bool(self.model_dir)
        self.encode_fn = encode_fn

        self._fallback_dim = int(getattr(engine, "dim", 0) or 0) or 512
        self._model_lock = threading.Lock()
        self._st_model = None
        self._model = None
        self._tokenizer = None
        self._backend: str | None = None
        self._query_prompt: str | None = None
        self._error: str | None = None

        self._meta_lock = threading.Lock()
        self._years: np.ndarray | None = None
        self._languages: np.ndarray | None = None
        self._genre_mask: np.ndarray | None = None
        self._votes: np.ndarray | None = None
        self._ratings: np.ndarray | None = None
        self._directors: list[str] | None = None
        self._countries: list[str] | None = None

        self._lookup_lock = threading.Lock()
        self._title_lookup: dict[str, dict[str, Any]] | None = None
        self._director_lookup: dict[str, str] | None = None
        self._alias_movie_cache: dict[str, dict[str, Any] | None] = {}
        self._director_mask_cache: dict[str, np.ndarray] = {}

    # ------------------------------------------------------------ model status

    @staticmethod
    def _resolve_model_dir(raw: str) -> str | None:
        if not os.path.isdir(raw):
            return None
        direct = os.path.join(raw, "config.json")
        if os.path.isfile(direct):
            return raw
        try:
            for root, dirs, files in os.walk(raw):
                depth = root[len(raw):].count(os.sep)
                if depth > 2:
                    dirs[:] = []
                    continue
                if "config.json" in files:
                    return root
        except OSError:
            return None
        return None

    @property
    def dim(self) -> int:
        return int(getattr(self.engine, "dim", 0) or 0) or self._fallback_dim

    def status(self) -> dict[str, Any]:
        with self._model_lock:
            loaded = self._st_model is not None or self._model is not None
            backend = self._backend
            error = self._error
        return {
            "model_name": "Qwen3-Embedding-0.6B",
            "model_found": bool(self.model_found),
            "story_model_found": bool(self.model_found),
            "model_loaded": bool(loaded),
            "story_model_loaded": bool(loaded),
            "model_dir": self.model_dir,
            "dim": self.dim,
            "backend": backend,
            "error": error,
        }

    def _read_query_prompt(self) -> str | None:
        if not self.model_dir:
            return None
        path = os.path.join(self.model_dir, "config_sentence_transformers.json")
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            prompts = data.get("prompts") if isinstance(data, dict) else None
            if isinstance(prompts, dict):
                prompt = prompts.get("query")
                if isinstance(prompt, str) and prompt.strip():
                    return prompt.strip()
        except (OSError, ValueError):
            pass
        return None

    def _load_transformers_locked(self, prior_errors: list[str]) -> None:
        errors = list(prior_errors)
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(self.model_dir, local_files_only=True)
            try:
                model = AutoModel.from_pretrained(
                    self.model_dir, local_files_only=True, dtype=torch.float32
                )
            except TypeError:
                model = AutoModel.from_pretrained(
                    self.model_dir, local_files_only=True, torch_dtype=torch.float32
                )
            model.to("cpu")
            model.float()
            model.eval()
            self._tokenizer = tokenizer
            self._model = model
            self._backend = "transformers"
            self._error = None
            return
        except Exception as exc:  # pragma: no cover - depends on local weights
            errors.append(f"transformers: {exc}")
        self._error = " | ".join(errors)
        raise StoryModelError(
            "Local Qwen3-Embedding-0.6B model could not be loaded. " + self._error
        )

    def _ensure_model_locked(self) -> None:
        if self._st_model is not None or self._model is not None:
            return
        if not self.model_found or not self.model_dir:
            self._error = "model folder 'qwen 0.6' was not found"
            raise StoryModelError(
                "Local Qwen3-Embedding-0.6B model folder ('qwen 0.6') was not found."
            )
        if self._query_prompt is None:
            self._query_prompt = self._read_query_prompt() or DEFAULT_QUERY_TEMPLATE
        errors: list[str] = []
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(
                self.model_dir, device="cpu", local_files_only=True
            )
            self._st_model = model
            self._backend = "sentence_transformers"
            self._error = None
            return
        except Exception as exc:  # pragma: no cover - depends on local weights
            errors.append(f"sentence_transformers: {exc}")
        self._load_transformers_locked(errors)

    def _prefixed(self, text: str) -> str:
        prompt = self._query_prompt or DEFAULT_QUERY_TEMPLATE
        if not prompt.endswith(" "):
            prompt = prompt + " "
        return f"{prompt}{text}"

    def _finalize_vector(self, raw: Any) -> np.ndarray:
        vec = np.asarray(raw, dtype=np.float32).ravel()
        target = self.dim
        if target > 0:
            if vec.shape[0] > target:
                vec = vec[:target].copy()
            elif vec.shape[0] < target:
                vec = np.pad(vec, (0, target - vec.shape[0]))
        norm = float(np.linalg.norm(vec))
        if norm > 1e-9:
            vec = vec / norm
        return vec.astype(np.float32, copy=False)

    def _encode_transformers_locked(self, prefixed: str) -> np.ndarray:
        import torch

        tokens = self._tokenizer(
            [prefixed],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        )
        with torch.no_grad():
            output = self._model(**tokens)
        hidden = output.last_hidden_state if hasattr(output, "last_hidden_state") else output[0]
        mask = tokens["attention_mask"]
        seq_len = mask.shape[1]
        last_from_end = mask.flip(1).float().argmax(dim=1)
        last_idx = (seq_len - 1) - last_from_end
        batch_idx = torch.arange(hidden.shape[0], device=hidden.device)
        pooled = hidden[batch_idx, last_idx]
        return pooled.to("cpu", dtype=torch.float32).detach().numpy()[0]

    def encode_query(self, text: str) -> np.ndarray:
        """Encode a clean story query to a normalized engine.dim vector."""
        if self.encode_fn is not None:
            return self._finalize_vector(self.encode_fn(text))
        with self._model_lock:
            self._ensure_model_locked()
            prefixed = self._prefixed(text)
            if self._st_model is not None:
                try:
                    encoded = self._st_model.encode(
                        [prefixed],
                        device="cpu",
                        convert_to_numpy=True,
                        normalize_embeddings=False,
                        show_progress_bar=False,
                    )
                    raw = np.asarray(encoded)[0]
                    return self._finalize_vector(raw)
                except Exception as exc:  # pragma: no cover - depends on local weights
                    LOG.warning("sentence_transformers encode failed, falling back: %s", exc)
                    self._st_model = None
                    self._load_transformers_locked([f"sentence_transformers encode: {exc}"])
            raw = self._encode_transformers_locked(prefixed)
            return self._finalize_vector(raw)

    # ------------------------------------------------------------- metadata

    def _ensure_metadata(self) -> None:
        with self._meta_lock:
            if self._years is not None:
                return
            if not self.engine.ready:
                raise StoryModelError("The recommender engine is not ready yet.")
            n = int(self.engine.v2m.shape[0])
            years = np.zeros(n, dtype=np.int32)
            lang_list = [""] * n
            genre_mask = np.zeros(n, dtype=np.uint32)
            votes = np.zeros(n, dtype=np.int32)
            ratings = np.zeros(n, dtype=np.float32)
            directors = [""] * n
            countries = [""] * n
            conn = sqlite3.connect(self.db_path, timeout=15.0)
            try:
                cur = conn.execute(
                    "SELECT vector_idx, year, language, genre, imdb_voting, "
                    "imdb_rating, director, country FROM movies"
                )
                for row in cur:
                    vi = row[0]
                    if vi is None:
                        continue
                    vi = int(vi)
                    if vi < 0 or vi >= n:
                        continue
                    years[vi] = int(row[1] or 0)
                    lang_list[vi] = str(row[2] or "").strip().lower()
                    genre_mask[vi] = np.uint32(_genre_mask_for(row[3]))
                    votes[vi] = int(row[4] or 0)
                    try:
                        ratings[vi] = float(row[5] or 0.0)
                    except (TypeError, ValueError):
                        ratings[vi] = 0.0
                    directors[vi] = str(row[6] or "").lower()
                    countries[vi] = str(row[7] or "").lower()
            finally:
                conn.close()
            self._years = years
            self._languages = np.asarray(lang_list, dtype="<U16")
            self._genre_mask = genre_mask
            self._votes = votes
            self._ratings = ratings
            self._directors = directors
            self._countries = countries

    def _ensure_lookup(self) -> None:
        with self._lookup_lock:
            if self._title_lookup is not None:
                return
            conn = sqlite3.connect(self.db_path, timeout=15.0)
            try:
                rows = conn.execute(
                    "SELECT id, title, year, imdb_voting, director FROM movies "
                    "WHERE imdb_voting >= 2000 ORDER BY imdb_voting DESC LIMIT 30000"
                ).fetchall()
            finally:
                conn.close()
            title_lookup: dict[str, dict[str, Any]] = {}
            director_lookup: dict[str, str] = {}
            for mid, title, year, votes, director in rows:
                if title:
                    key = normalize_key(title)
                    if key and key not in title_lookup:
                        title_lookup[key] = {
                            "id": int(mid),
                            "title": str(title),
                            "year": year,
                            "votes": int(votes or 0),
                        }
                if director:
                    for part in str(director).split(","):
                        name = part.strip()
                        key = normalize_key(name)
                        if key and len(key) >= 3 and key not in director_lookup:
                            director_lookup[key] = name
            self._title_lookup = title_lookup
            self._director_lookup = director_lookup

    def _resolve_movie_target(self, target: str) -> dict[str, Any] | None:
        key = normalize_key(target)
        if not key:
            return None
        if self._title_lookup and key in self._title_lookup:
            return self._title_lookup[key]
        if key in self._alias_movie_cache:
            return self._alias_movie_cache[key]
        entry: dict[str, Any] | None = None
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        try:
            row = conn.execute(
                "SELECT id, title, year, imdb_voting FROM movies "
                "WHERE lower(title) = ? ORDER BY imdb_voting DESC LIMIT 1",
                (key,),
            ).fetchone()
            if row is None:
                prefix = target.strip().replace("%", "").replace("_", "") + "%"
                row = conn.execute(
                    "SELECT id, title, year, imdb_voting FROM movies "
                    "WHERE lower(title) LIKE ? ORDER BY imdb_voting DESC LIMIT 1",
                    (prefix.lower(),),
                ).fetchone()
            if row is not None:
                entry = {
                    "id": int(row[0]),
                    "title": str(row[1]),
                    "year": row[2],
                    "votes": int(row[3] or 0),
                }
        finally:
            conn.close()
        self._alias_movie_cache[key] = entry
        return entry

    def _hydrate(self, ids: list[int]) -> dict[int, sqlite3.Row]:
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                "SELECT id, title, year, poster_path, imdb_rating, imdb_voting, "
                "popularity, duration, language, genre, director, [cast], "
                "overview, country FROM movies WHERE id IN (" + placeholders + ")",
                ids,
            ).fetchall()
        finally:
            conn.close()
        return {int(row["id"]): row for row in rows}

    def _lexical_scores(self, text: str) -> np.ndarray:
        assert self._years is not None and self.engine.v2m is not None
        n = self.engine.v2m.shape[0]
        scores = np.zeros(n, dtype=np.float32)
        norm = normalize_text(text).lower()
        if not norm or not self.engine.ready:
            return scores
        tokens: list[str] = []
        for word in _WORD_RE.findall(norm):
            if len(word) >= 2 and not word.isdigit() and word not in STOPWORDS:
                tokens.append(word)
        for phrase, expansion in MOTIF_MAP.items():
            if phrase in norm:
                tokens.extend(expansion.split())
        unique: list[str] = []
        seen: set[str] = set()
        for token in tokens:
            if token not in seen and token:
                seen.add(token)
                unique.append(token)
            if len(unique) >= 20:
                break
        if not unique:
            return scores
        fts_query = " OR ".join(f'"{t}"' for t in unique)
        conn = None
        try:
            conn = sqlite3.connect(self.db_path, timeout=15.0)
            rows = conn.execute(
                "SELECT m.vector_idx FROM movies_fts f JOIN movies m ON m.id = f.rowid "
                "WHERE movies_fts MATCH ? ORDER BY bm25(movies_fts) LIMIT 150",
                (fts_query,),
            ).fetchall()
        except Exception as exc:
            LOG.debug("FTS query skipped: %s", exc)
            rows = []
        finally:
            if conn is not None:
                conn.close()
        total = len(rows)
        if not total:
            return scores
        for rank, (vi,) in enumerate(rows):
            if vi is None:
                continue
            idx = int(vi)
            if idx < 0 or idx >= n:
                continue
            val = max(0.2, 1.0 - (rank / max(total, 1)) * 0.8)
            if val > scores[idx]:
                scores[idx] = np.float32(val)
        return scores

    # ------------------------------------------------------- Layer 1: parser

    def parse_prompt(
        self, prompt: str, disabled_constraints: list[str] | set[str] | None = None
    ) -> dict[str, Any]:
        original = str(prompt or "")
        norm = normalize_text(original)
        disabled = {str(x) for x in (disabled_constraints or [])}
        self._ensure_lookup()

        def add_unique(items: list[str], seen: set[str], value: str) -> None:
            if value and value not in seen:
                seen.add(value)
                items.append(value)

        exclude_genres: list[str] = []
        exclude_languages: list[str] = []
        exclude_countries: list[str] = []
        seen_xg: set[str] = set()
        seen_xl: set[str] = set()
        seen_xc: set[str] = set()

        def add_exclusion_from_spec(spec: dict[str, Any]) -> None:
            kind = spec.get("kind")
            if kind == "genre":
                add_unique(exclude_genres, seen_xg, spec["value"])
                for code in spec.get("extra_langs", ()):
                    add_unique(exclude_languages, seen_xl, code)
            elif kind == "lang":
                add_unique(exclude_languages, seen_xl, spec["value"])
                for code in spec.get("extra_langs", ()):
                    add_unique(exclude_languages, seen_xl, code)
                for country in spec.get("countries", ()):
                    add_unique(exclude_countries, seen_xc, country)
            elif kind == "country":
                add_unique(exclude_countries, seen_xc, spec["value"])

        # 1. Negation detection & stripping -----------------------------------
        neg_spans: list[tuple[int, int]] = []

        def window_end(start: int) -> int:
            limit = min(len(norm), start + 64)
            found = _CLAUSE_BREAK_RE.search(norm, start, limit)
            return found.start() if found else limit

        def scan_prefix_cues(cue_re: re.Pattern[str]) -> None:
            for cue in cue_re.finditer(norm):
                if _overlaps(cue.span(), neg_spans):
                    continue
                end = window_end(cue.end())
                term_m = _TERM_REGEX.search(norm, cue.end(), end)
                if term_m is None:
                    continue
                span = (cue.start(), term_m.end())
                if _overlaps(span, neg_spans):
                    continue
                spec = _TERM_SPECS.get(normalize_key(term_m.group(0)))
                if spec is None:
                    continue
                add_exclusion_from_spec(spec)
                neg_spans.append(span)

        scan_prefix_cues(_NEG_PREFIX_FA)
        scan_prefix_cues(_NEG_PREFIX_EN)

        for term_m in _TERM_REGEX.finditer(norm):
            if _overlaps(term_m.span(), neg_spans):
                continue
            tail_end = min(len(norm), term_m.end() + 18)
            tail = norm[term_m.end():tail_end]
            suffix = _NEG_SUFFIX.match(tail)
            if suffix is None:
                continue
            span = (term_m.start(), term_m.end() + suffix.end())
            if _overlaps(span, neg_spans):
                continue
            spec = _TERM_SPECS.get(normalize_key(term_m.group(0)))
            if spec is None:
                continue
            add_exclusion_from_spec(spec)
            neg_spans.append(span)

        masked_neg = _blank_spans(norm, neg_spans)
        lower_masked = masked_neg.lower()

        # 2. Anchor movie & director detection --------------------------------
        anchor_spans: list[tuple[int, int]] = []
        director_spans: list[tuple[int, int]] = []
        anchors: list[dict[str, Any]] = []
        directors: list[dict[str, Any]] = []
        anchor_ids: set[int] = set()
        director_keys: set[str] = set()

        def add_anchor(entry: dict[str, Any] | None, span: tuple[int, int]) -> None:
            if not entry:
                return
            anchor_spans.append(span)
            mid = int(entry["id"])
            if mid in anchor_ids:
                return
            anchor_ids.add(mid)
            anchors.append(
                {
                    "id": mid,
                    "title": str(entry.get("title") or f"Film #{mid}"),
                    "year": entry.get("year"),
                    "key": f"anchor:{mid}",
                }
            )

        def add_director(name: str, span: tuple[int, int]) -> None:
            director_spans.append(span)
            canon = str(name or "").strip()
            if not canon:
                return
            key = f"director:{canon.lower()}"
            if key in director_keys:
                return
            director_keys.add(key)
            directors.append({"name": canon, "key": key})

        for alias_m in _ALIAS_REGEX.finditer(lower_masked):
            spec = _ALIAS_MAP.get(normalize_key(alias_m.group(0)))
            if spec is None:
                continue
            span = alias_m.span()
            if _overlaps(span, neg_spans):
                continue
            kind, target = spec
            if kind == "movie":
                entry = self._resolve_movie_target(target)
                if entry:
                    add_anchor(entry, span)
            elif kind == "director":
                add_director(target, span)

        def tokens_with_spans(text: str, offset: int = 0) -> list[tuple[str, int, int]]:
            return [
                (m.group(0).lower(), offset + m.start(), offset + m.end())
                for m in _WORD_RE.finditer(text)
            ]

        def best_movie_match(
            tokens: list[tuple[str, int, int]],
        ) -> tuple[dict[str, Any], tuple[int, int]] | None:
            lookup = self._title_lookup or {}
            best: tuple[int, int, dict[str, Any], tuple[int, int]] | None = None
            for start in range(0, min(3, len(tokens))):
                if any(t[0] not in _CUE_FILLERS for t in tokens[:start]):
                    break
                max_n = min(6, len(tokens) - start)
                for n in range(max_n, 0, -1):
                    key = " ".join(t[0] for t in tokens[start:start + n])
                    entry = lookup.get(key)
                    if not entry:
                        continue
                    span = (tokens[start][1], tokens[start + n - 1][2])
                    cand = (span[1] - span[0], -start, entry, span)
                    if best is None or cand[:2] > best[:2]:
                        best = cand
                    break
            return (best[2], best[3]) if best else None

        def best_director_match(
            tokens: list[tuple[str, int, int]],
        ) -> tuple[str, tuple[int, int]] | None:
            lookup = self._director_lookup or {}
            best: tuple[int, int, str, tuple[int, int]] | None = None
            for start in range(0, min(2, len(tokens))):
                if any(t[0] not in _CUE_FILLERS for t in tokens[:start]):
                    break
                max_n = min(5, len(tokens) - start)
                for n in range(max_n, 1, -1):
                    key = " ".join(t[0] for t in tokens[start:start + n])
                    name = lookup.get(key)
                    if not name:
                        continue
                    span = (tokens[start][1], tokens[start + n - 1][2])
                    cand = (span[1] - span[0], -start, name, span)
                    if best is None or cand[:2] > best[:2]:
                        best = cand
                    break
            return (best[2], best[3]) if best else None

        for cue_m in _CUE_REGEX.finditer(lower_masked):
            cue_key = normalize_key(cue_m.group(0))
            start = cue_m.end()
            while start < len(lower_masked) and lower_masked[start] in " \t,،:;-\"'":
                start += 1
            if start >= len(lower_masked):
                continue
            tail = lower_masked[start:start + 90]
            tokens = tokens_with_spans(tail, start)
            if not tokens:
                continue
            dir_match = best_director_match(tokens)
            movie_match = None if cue_key == "by" else best_movie_match(tokens)
            chosen_movie = movie_match
            chosen_dir = dir_match
            if cue_key == "by":
                chosen_movie = None
            elif movie_match and dir_match:
                mlen = movie_match[1][1] - movie_match[1][0]
                dlen = dir_match[1][1] - dir_match[1][0]
                if dlen > mlen or (dlen == mlen and "directed" in cue_key):
                    chosen_movie = None
                else:
                    chosen_dir = None
            if chosen_movie:
                entry, span = chosen_movie
                if not _overlaps(span, neg_spans + anchor_spans + director_spans):
                    add_anchor(entry, span)
            if chosen_dir:
                name, span = chosen_dir
                if not _overlaps(span, neg_spans + anchor_spans + director_spans):
                    add_director(name, span)

        # Multi-word exact titles without a cue word (guarded against ambiguity).
        all_tokens = tokens_with_spans(lower_masked)
        title_lookup = self._title_lookup or {}
        i = 0
        while i < len(all_tokens):
            matched = False
            max_n = min(6, len(all_tokens) - i)
            for n in range(max_n, 1, -1):
                span = (all_tokens[i][1], all_tokens[i + n - 1][2])
                if _overlaps(span, neg_spans + anchor_spans + director_spans):
                    continue
                key = " ".join(t[0] for t in all_tokens[i:i + n])
                if len(key) < 6 or key in AMBIGUOUS_TITLE_KEYS:
                    continue
                entry = title_lookup.get(key)
                if not entry:
                    continue
                toks = key.split()
                if all(
                    len(t) < 4 or t in COMMON_TITLE_WORDS or t in STOPWORDS
                    for t in toks
                ):
                    continue
                add_anchor(entry, span)
                matched = True
                i += n
                break
            if not matched:
                i += 1

        # 3. Positive structured constraints ----------------------------------
        occupied: list[tuple[int, int]] = list(neg_spans) + anchor_spans + director_spans
        genres: list[str] = []
        languages: list[str] = []
        countries: list[str] = []
        seen_g: set[str] = set()
        seen_l: set[str] = set()
        seen_c: set[str] = set()

        for term_m in _TERM_REGEX.finditer(masked_neg):
            span = term_m.span()
            if _overlaps(span, occupied):
                continue
            spec = _TERM_SPECS.get(normalize_key(term_m.group(0)))
            if spec is None:
                continue
            kind = spec["kind"]
            if kind == "genre":
                add_unique(genres, seen_g, spec["value"])
                for code in spec.get("extra_langs", ()):
                    add_unique(languages, seen_l, code)
            elif kind == "lang":
                add_unique(languages, seen_l, spec["value"])
                for code in spec.get("extra_langs", ()):
                    add_unique(languages, seen_l, code)
            elif kind == "country":
                add_unique(countries, seen_c, spec["value"])
            occupied.append(span)

        year_min: int | None = None
        year_max: int | None = None
        year_min_label: str | None = None
        year_max_label: str | None = None
        max_duration: int | None = None
        allow_shorts = False
        intent: str | None = None

        def claim(pattern: re.Pattern[str], handler: Callable[[re.Match[str]], None]) -> None:
            for match in pattern.finditer(masked_neg):
                span = match.span()
                if _overlaps(span, occupied):
                    continue
                handler(match)
                occupied.append(span)

        def set_year_min(value: int, label: str) -> None:
            nonlocal year_min, year_min_label
            if year_min is None or value > year_min:
                year_min = value
                year_min_label = label

        def set_year_max(value: int, label: str) -> None:
            nonlocal year_max, year_max_label
            if year_max is None or value < year_max:
                year_max = value
                year_max_label = label

        def h_after(match: re.Match[str]) -> None:
            value = int(match.group(1))
            set_year_min(max(1870, min(value, 2035)), f"After {value}")

        def h_before(match: re.Match[str]) -> None:
            value = int(match.group(1))
            set_year_max(max(1870, min(value, 2035)), f"Before {value}")

        def h_decade(match: re.Match[str]) -> None:
            raw = int(match.group(1))
            if raw >= 1000:
                start = raw
            else:
                start = 1900 + raw if raw >= 30 else 2000 + raw
            start = max(1870, min(start, 2030))
            end = start + 9
            set_year_min(start, f"From {start}")
            set_year_max(end, f"Through {end}")

        def h_classic(_match: re.Match[str]) -> None:
            set_year_max(1990, "Before 1990")

        def h_recent(_match: re.Match[str]) -> None:
            set_year_min(2022, "After 2022")

        def h_short_film(_match: re.Match[str]) -> None:
            nonlocal allow_shorts, max_duration
            allow_shorts = True
            max_duration = 45 if max_duration is None else min(max_duration, 45)

        def h_under(match: re.Match[str]) -> None:
            nonlocal max_duration
            value = int(match.group(1))
            if value <= 0:
                return
            cap = 95 if value == 90 else value
            max_duration = cap if max_duration is None else min(max_duration, cap)

        def h_short_generic(_match: re.Match[str]) -> None:
            nonlocal max_duration
            max_duration = 95 if max_duration is None else min(max_duration, 95)

        def h_hidden(_match: re.Match[str]) -> None:
            nonlocal intent
            if intent is None:
                intent = "hidden_gem"

        def h_acclaimed(_match: re.Match[str]) -> None:
            nonlocal intent
            intent = "acclaimed"

        claim(_DATE_AFTER_FA, h_after)
        claim(_DATE_AFTER_EN, h_after)
        claim(_DATE_BEFORE_FA, h_before)
        claim(_DATE_BEFORE_EN, h_before)
        claim(_DATE_DECADE_FA, h_decade)
        claim(_DATE_DECADE_EN, h_decade)
        claim(_DATE_CLASSIC, h_classic)
        claim(_DATE_RECENT, h_recent)
        claim(_DUR_SHORT_FILM, h_short_film)
        claim(_DUR_UNDER_FA, h_under)
        claim(_DUR_UNDER_EN, h_under)
        claim(_DUR_SHORT_GENERIC, h_short_generic)
        claim(_INTENT_HIDDEN, h_hidden)
        claim(_INTENT_ACCLAIMED, h_acclaimed)

        # 4. Clean story query & chips ----------------------------------------
        chars = list(norm)
        for start, end in occupied:
            a = max(0, int(start))
            b = min(len(chars), int(end))
            for pos in range(a, b):
                chars[pos] = " "
        clean = re.sub(r"\s+", " ", "".join(chars)).strip()
        clean = re.sub(r"^[,،;:\-–—\s]+|[,،;:\-–—\s]+$", "", clean)
        clean = re.sub(r"\s+([,،;:.!?])", r"\1", clean)

        raw_word_count = len(clean.split())

        # Cue words left behind after anchors/directors were stripped.
        cue_strip_re = re.compile(
            r"^(?:(?:شبیه|مثل|مانند|در\s+سبک|به\s+سبک|در\s+حال\s+و\s+هوای|"
            r"حال\s+و\s+هوای|کارهای|کار\s+های|فیلم\s+های|فیلمهای|آثار|یادآور|"
            r"فیلم|فیلمی|سینمایی|که|و|با|در|از|به|را|برای|"
            r"similar\s+to|movies\s+like|films\s+like|in\s+the\s+vein\s+of|"
            r"vibe\s+of|reminds\s+me\s+of|directed\s+by|such\s+as|like|by|"
            r"the|a|an|movie|film|films|movies|cinema|یه|یک)\b[\s,،:;\-–—]*)+",
            re.IGNORECASE | re.UNICODE,
        )
        for _ in range(4):
            stripped = cue_strip_re.sub("", clean).strip()
            if stripped == clean:
                break
            clean = stripped
        clean = re.sub(r"\s+", " ", clean).strip()
        clean = re.sub(r"^[,،;:\-–—\s]+|[,،;:\-–—\s]+$", "", clean)

        story_tokens = _meaningful_tokens(clean)
        has_story_text = len(story_tokens) > 0

        # 5. Constraint chips (deterministic editable keys) --------------------
        chips: list[dict[str, Any]] = []

        def add_chip(key: str, kind: str, label: str) -> None:
            if any(c["key"] == key for c in chips):
                return
            chips.append(
                {
                    "key": key,
                    "type": kind,
                    "label": label,
                    "disabled": key in disabled,
                }
            )

        for anchor in anchors:
            add_chip(anchor["key"], "anchor", f"Near {anchor['title']}")
        for director in directors:
            add_chip(director["key"], "director", f"Director: {director['name']}")
        for genre in genres:
            add_chip(f"genre:{genre}", "genre", _short_genre(genre))
        for code in languages:
            add_chip(f"lang:{code}", "lang", LANG_LABELS.get(code, code.upper()))
        for country in countries:
            add_chip(f"country:{country}", "country", country)
        for genre in exclude_genres:
            add_chip(f"exclude_genre:{genre}", "exclude", f"Not {_short_genre(genre)}")
        for code in exclude_languages:
            add_chip(
                f"exclude_lang:{code}",
                "exclude",
                f"Not {LANG_LABELS.get(code, code.upper())}",
            )
        for country in exclude_countries:
            add_chip(f"exclude_country:{country}", "exclude", f"Not {country}")
        if year_min is not None:
            add_chip(
                f"year_min:{year_min}",
                "year",
                year_min_label or f"After {year_min}",
            )
        if year_max is not None:
            add_chip(
                f"year_max:{year_max}",
                "year",
                year_max_label or f"Before {year_max}",
            )
        if max_duration is not None:
            add_chip(
                f"max_duration:{max_duration}",
                "duration",
                f"Under {max_duration} min",
            )
        if intent is not None:
            add_chip(
                f"intent:{intent}",
                "intent",
                "Hidden gem" if intent == "hidden_gem" else "Acclaimed",
            )
        if clean and has_story_text:
            short_clean = clean if len(clean) <= 72 else clean[:71].rstrip() + "…"
            add_chip("story", "story", short_clean)

        return {
            "raw": original,
            "normalized": norm,
            "clean_story_query": clean,
            "style": "rtl" if _is_persian(norm) else "ltr",
            "anchors": anchors,
            "directors": directors,
            "genres": genres,
            "languages": languages,
            "countries": countries,
            "exclude_genres": exclude_genres,
            "exclude_languages": exclude_languages,
            "exclude_countries": exclude_countries,
            "year_min": year_min,
            "year_max": year_max,
            "max_duration": max_duration,
            "allow_shorts": allow_shorts,
            "intent": intent,
            "disabled": disabled,
            "story_tokens": story_tokens,
            "word_count": len(story_tokens),
            "has_story_text": has_story_text,
            "chips": chips,
        }

    def _country_mask_for(self, country: str) -> np.ndarray:
        assert self._countries is not None
        cache_key = "__country__" + country.lower()
        cached = self._director_mask_cache.get(cache_key)
        if cached is not None:
            return cached
        variants = COUNTRY_MATCH_VARIANTS.get(country, (country,))
        variant_set = {v.lower() for v in variants}
        mask = np.fromiter(
            (
                any(part.strip() in variant_set for part in c.split(","))
                for c in self._countries
            ),
            dtype=bool,
            count=len(self._countries),
        )
        self._director_mask_cache[cache_key] = mask
        return mask

    def _director_mask_for(self, name: str) -> np.ndarray:
        assert self._directors is not None
        key = name.lower().strip()
        cached = self._director_mask_cache.get(key)
        if cached is not None:
            return cached
        mask = np.fromiter(
            (key in d for d in self._directors),
            dtype=bool,
            count=len(self._directors),
        )
        self._director_mask_cache[key] = mask
        return mask

    # --------------------------------------------------------------- Layer 2-5

    def search(
        self,
        prompt: str,
        limit: int = 16,
        disabled_constraints: list[str] | None = None,
    ) -> dict[str, Any]:
        t_total = time.perf_counter()
        prompt_text = str(prompt or "").strip()
        try:
            limit_n = int(limit)
        except (TypeError, ValueError):
            limit_n = 16
        limit_n = max(1, min(limit_n, 30))
        disabled_list = [str(x) for x in (disabled_constraints or [])]

        t_parse = time.perf_counter()
        parsed = self.parse_prompt(prompt_text, disabled_list)
        parse_ms = (time.perf_counter() - t_parse) * 1000.0

        if not self.engine.ready:
            raise StoryModelError("The recommender engine is not ready yet.")
        self._ensure_metadata()
        eng = self.engine
        disabled: set[str] = parsed["disabled"]

        # Resolve active (non-disabled) constraints.
        active_anchors = [
            a for a in parsed["anchors"] if a["key"] not in disabled
        ]
        active_directors = [
            d for d in parsed["directors"] if d["key"] not in disabled
        ]
        active_genres = [
            g for g in parsed["genres"] if f"genre:{g}" not in disabled
        ]
        active_langs = [
            c for c in parsed["languages"] if f"lang:{c}" not in disabled
        ]
        active_countries = [
            c for c in parsed["countries"] if f"country:{c}" not in disabled
        ]
        exclude_genres = [
            g
            for g in parsed["exclude_genres"]
            if f"exclude_genre:{g}" not in disabled
        ]
        exclude_langs = [
            c
            for c in parsed["exclude_languages"]
            if f"exclude_lang:{c}" not in disabled
        ]
        exclude_countries = [
            c
            for c in parsed["exclude_countries"]
            if f"exclude_country:{c}" not in disabled
        ]
        year_min = parsed["year_min"]
        if year_min is not None and f"year_min:{year_min}" in disabled:
            year_min = None
        year_max = parsed["year_max"]
        if year_max is not None and f"year_max:{year_max}" in disabled:
            year_max = None
        max_duration = parsed["max_duration"]
        allow_shorts = bool(parsed["allow_shorts"])
        if max_duration is not None and f"max_duration:{max_duration}" in disabled:
            max_duration = None
            allow_shorts = False
        intent = parsed["intent"]
        if intent is not None and f"intent:{intent}" in disabled:
            intent = None

        story_disabled = "story" in disabled
        story_text = "" if story_disabled else parsed["clean_story_query"]
        story_tokens = _meaningful_tokens(story_text) if story_text else []
        story_has_text = bool(story_tokens)
        word_count = len(story_tokens)
        if story_text and word_count == 0:
            word_count = len(_WORD_RE.findall(story_text))

        norm_prompt = parsed["normalized"]
        if story_disabled:
            encode_text = ""
        elif story_has_text:
            encode_text = story_text
        elif not active_anchors:
            encode_text = norm_prompt
        else:
            encode_text = ""

        t_encode = time.perf_counter()
        q_vec: np.ndarray | None = None
        if encode_text:
            try:
                q_vec = self.encode_query(encode_text)
            except StoryModelError:
                raise
            except Exception as exc:
                raise StoryModelError(f"Could not encode story prompt: {exc}") from exc
        encode_ms = (time.perf_counter() - t_encode) * 1000.0

        t_ret = time.perf_counter()
        n = int(eng.v2m.shape[0])
        has_overview = eng.has_overview
        pv = eng.plot_vector_idx
        v2p = eng.v2p
        assert has_overview is not None and pv is not None and v2p is not None

        # Layer 3 lexical boost input.
        if story_has_text:
            lex_text = story_text
        elif not story_disabled and not active_anchors:
            lex_text = norm_prompt
        else:
            lex_text = ""
        s_lex = self._lexical_scores(lex_text) if lex_text else np.zeros(n, dtype=np.float32)

        # Layer 2: dual semantic retrieval.
        s_sem_raw = np.zeros(n, dtype=np.float32)
        if q_vec is not None:
            s_ov = eng.overview @ q_vec
            np.maximum(s_ov, 0.0, out=s_ov)
            s_ov[~has_overview] = 0.0
            s_sem_raw = np.asarray(s_ov, dtype=np.float32)
            del s_ov

            s_pl_compact = eng.plot @ q_vec
            np.maximum(s_pl_compact, 0.0, out=s_pl_compact)

            blend_wc = word_count
            if blend_wc == 0:
                blend_wc = max(1, len(_meaningful_tokens(norm_prompt)))
            if blend_wc <= 12:
                w_plot, w_ov = 0.35, 0.65
            elif blend_wc <= 25:
                w_plot, w_ov = 0.50, 0.50
            else:
                w_plot, w_ov = 0.65, 0.35

            if pv.size:
                s_ov_at_plot = s_sem_raw[pv]
                blended_plot = w_plot * s_pl_compact + w_ov * s_ov_at_plot
                combined_plot = np.maximum(s_ov_at_plot, blended_plot)
                combined_plot = np.maximum(combined_plot, 0.0).astype(np.float32, copy=False)
                s_sem_raw = s_sem_raw.copy()
                s_sem_raw[pv] = combined_plot
            del s_pl_compact

        s_text_raw = s_sem_raw + 0.06 * s_lex
        s_text_norm = _row_normalize(s_text_raw)

        # Layer 4: anchor fusion & PRF.
        anchor_indices: list[int] = []
        anchor_titles: list[str] = []
        for anchor in active_anchors:
            idx = eng.index_for_movie_id(int(anchor["id"]))
            if idx is None:
                continue
            if idx not in anchor_indices:
                anchor_indices.append(int(idx))
                anchor_titles.append(str(anchor["title"]))

        s_anchor_norm: np.ndarray | None = None
        anchor_norm_rows: list[np.ndarray] = []
        if anchor_indices:
            idx_arr = np.asarray(anchor_indices, dtype=np.int64)
            anchor_scores, _, _, _ = eng.score_batch(
                idx_arr, alpha=0.60, apply_quality=False
            )
            anchor_rows = np.maximum(np.asarray(anchor_scores, dtype=np.float32), 0.0)
            if anchor_rows.shape[0] == 1:
                anchor_raw = anchor_rows[0]
            else:
                anchor_raw = (
                    np.exp(np.mean(np.log(anchor_rows + 0.03), axis=0)) - 0.03
                ).astype(np.float32)
                np.maximum(anchor_raw, 0.0, out=anchor_raw)
            s_anchor_norm = _row_normalize(anchor_raw)
            anchor_norm_rows = [
                _row_normalize(anchor_rows[b]) for b in range(anchor_rows.shape[0])
            ]
            del anchor_scores, anchor_rows

            if story_has_text:
                blend_vec = (
                    np.exp(
                        0.5 * np.log(s_anchor_norm + 0.03)
                        + 0.5 * np.log(s_text_norm + 0.03)
                    )
                    - 0.03
                ).astype(np.float32)
                s_base = np.maximum(blend_vec, 0.0)
            else:
                s_base = s_anchor_norm.copy()
        else:
            s_base = s_text_norm.copy()
            if q_vec is not None and float(s_sem_raw.max()) > 0.30:
                top_candidates = eng._top_k(s_text_raw, min(n, 512))
                votes_arr = self._votes
                assert votes_arr is not None
                eligible = top_candidates[
                    (votes_arr[top_candidates] >= 500) & (s_text_raw[top_candidates] > 0)
                ]
                top5 = eligible[:5]
                if top5.size > 0:
                    weights = s_text_raw[top5].astype(np.float32)
                    wsum = float(weights.sum())
                    if wsum > 1e-9:
                        weights = weights / wsum
                        centroid = np.asarray(
                            eng.meta[top5].T.dot(weights), dtype=np.float32
                        ).ravel()
                        c_norm = float(np.linalg.norm(centroid))
                        if c_norm > 1e-9:
                            centroid = centroid / c_norm
                            s_prf = np.asarray(eng.meta @ centroid, dtype=np.float32).ravel()
                            np.clip(s_prf, 0.0, 1.0, out=s_prf)
                            s_base = 0.85 * s_text_norm + 0.15 * s_prf
                            del s_prf

        # Layer 5: constraints, boosts and dynamic quality.
        assert (
            self._years is not None
            and self._languages is not None
            and self._genre_mask is not None
            and self._votes is not None
            and self._ratings is not None
        )
        hard_mask = np.zeros(n, dtype=bool)
        mult = np.ones(n, dtype=np.float32)

        # Invalid rows and anchors.
        hard_mask |= eng.v2m == -1
        if eng._invalid_mask is not None:
            hard_mask |= eng._invalid_mask
        for idx in anchor_indices:
            hard_mask[idx] = True

        # Director: hard filter without story text, otherwise soft boost.
        director_match: np.ndarray | None = None
        active_director_names: list[str] = []
        for director in active_directors:
            mask = self._director_mask_for(director["name"])
            director_match = mask if director_match is None else (director_match | mask)
            active_director_names.append(director["name"])
        if director_match is not None:
            if not story_has_text and bool(director_match.any()):
                hard_mask |= ~director_match
            else:
                mult[director_match] *= 1.22

        # Years.
        years = self._years
        if year_min is not None:
            hard_mask |= years < int(year_min)
        if year_max is not None:
            hard_mask |= years > int(year_max)

        # Duration guard.
        durations = eng.durations
        if not allow_shorts:
            hard_mask |= (durations > 0) & (durations < 45)
        if max_duration is not None:
            hard_mask |= durations > int(max_duration)

        # Excluded genres / languages / countries.
        excl_bits = 0
        for genre in exclude_genres:
            bit = GENRE_BIT_LOOKUP.get(genre.lower())
            if bit is not None:
                excl_bits |= 1 << bit
        if excl_bits:
            hard_mask |= (self._genre_mask & np.uint32(excl_bits)) != 0
        if exclude_langs:
            hard_mask |= np.isin(self._languages, np.asarray(exclude_langs))
        for country in exclude_countries:
            hard_mask |= self._country_mask_for(country)

        # Positive languages: hard filter if >=5 remain, else soft boost.
        if active_langs:
            lang_mask = np.isin(self._languages, np.asarray(active_langs))
            remaining_lang = int(np.count_nonzero(lang_mask & ~hard_mask))
            if remaining_lang >= 5:
                hard_mask |= ~lang_mask
            else:
                mult[lang_mask] *= 1.35

        # Positive countries: same fallback semantics.
        if active_countries:
            country_mask = np.zeros(n, dtype=bool)
            for country in active_countries:
                country_mask |= self._country_mask_for(country)
            remaining_country = int(np.count_nonzero(country_mask & ~hard_mask))
            if remaining_country >= 5:
                hard_mask |= ~country_mask
            else:
                mult[country_mask] *= 1.35

        # Positive genres: hard filter for short stories, otherwise soft boost.
        req_bits: list[int] = []
        for genre in active_genres:
            bit = GENRE_BIT_LOOKUP.get(genre.lower())
            if bit is not None and bit not in req_bits:
                req_bits.append(bit)
        genre_matches: np.ndarray | None = None
        if req_bits:
            genre_matches = np.zeros(n, dtype=np.int16)
            for bit in req_bits:
                genre_matches += (
                    (self._genre_mask & np.uint32(1 << bit)) != 0
                ).astype(np.int16)
            genre_mult = np.minimum(
                1.40, np.power(1.25, genre_matches.astype(np.float32))
            ).astype(np.float32)
            story_word_count = len(_WORD_RE.findall(parsed["clean_story_query"]))
            if story_word_count <= 4:
                if len(req_bits) > 1:
                    all_match = genre_matches == len(req_bits)
                    all_valid = int(
                        np.count_nonzero(all_match & ~hard_mask & (s_base >= 0))
                    )
                    if all_valid >= 5:
                        hard_mask |= ~all_match
                    else:
                        any_match = genre_matches > 0
                        any_valid = int(
                            np.count_nonzero(any_match & ~hard_mask & (s_base >= 0))
                        )
                        if any_valid >= 5:
                            hard_mask |= ~any_match
                        else:
                            mult *= genre_mult
                else:
                    any_match = genre_matches > 0
                    any_valid = int(
                        np.count_nonzero(any_match & ~hard_mask & (s_base >= 0))
                    )
                    if any_valid >= 5:
                        hard_mask |= ~any_match
                    else:
                        mult *= genre_mult
            elif not story_has_text:
                would_remain = int(
                    np.count_nonzero((genre_matches > 0) & ~hard_mask & (s_base >= 0))
                )
                if would_remain > 0:
                    hard_mask |= genre_matches == 0
                else:
                    mult *= genre_mult
            else:
                mult *= genre_mult

        # Dynamic quality multiplier.
        quality = np.asarray(eng.qm, dtype=np.float32).copy()
        votes = self._votes
        ratings = self._ratings
        if intent == "hidden_gem":
            gem = (votes >= 500) & (votes <= 45000) & (ratings >= 7.0)
            quality[gem] *= 1.20
            quality[votes > 250000] *= 0.65
            gem_floor = ~((votes >= 500) & (ratings >= 6.5))
            floor_valid = int(
                np.count_nonzero((s_base >= 0) & ~hard_mask & ~gem_floor)
            )
            if floor_valid < 5:
                gem_floor = ~((votes >= 100) & (ratings >= 6.0))
                floor_valid = int(
                    np.count_nonzero((s_base >= 0) & ~hard_mask & ~gem_floor)
                )
            if floor_valid >= 5:
                hard_mask |= gem_floor
        elif intent == "acclaimed":
            acclaimed = (ratings >= 7.8) & (votes >= 25000)
            quality[acclaimed] *= 1.18

        final_scores = np.asarray(s_base, dtype=np.float32) * mult * quality
        final_scores = np.asarray(final_scores, dtype=np.float32)
        final_scores[hard_mask] = -1.0

        # Select top candidates.
        valid_count = int(np.count_nonzero(~hard_mask))
        chosen: list[int] = []
        if valid_count > 0:
            top_arr = eng._top_k(final_scores, min(n, max(limit_n, min(n, limit_n * 2))))
            chosen = [
                int(i)
                for i in top_arr
                if final_scores[int(i)] > -0.5
            ][:limit_n]

        # Hydrate results.
        v2m = eng.v2m
        id_by_idx: dict[int, int] = {}
        for idx in chosen:
            mid = int(v2m[idx])
            if mid > 0:
                id_by_idx[idx] = mid
        rows = self._hydrate(list(id_by_idx.values()))

        items: list[dict[str, Any]] = []
        semantic_used = bool(encode_text)
        for idx in chosen:
            mid = id_by_idx.get(idx)
            if mid is None:
                continue
            row = rows.get(mid)
            if row is None:
                continue
            score_val = float(final_scores[idx])
            story_sim = float(s_text_norm[idx])
            lexical_hit = bool(s_lex[idx] > 0.0)
            anchor_sim_val = (
                float(s_anchor_norm[idx]) if s_anchor_norm is not None else None
            )

            reasons: list[str] = []
            if anchor_norm_rows:
                best_b = max(
                    range(len(anchor_norm_rows)),
                    key=lambda b: float(anchor_norm_rows[b][idx]),
                )
                if float(anchor_norm_rows[best_b][idx]) >= 0.20:
                    reasons.append(f"Near {anchor_titles[best_b]}")
            if semantic_used and story_sim >= 0.10:
                reasons.append("Story match")
            if lexical_hit:
                reasons.append("Keyword hit")
            if genre_matches is not None:
                row_mask = int(self._genre_mask[idx])
                for genre in active_genres:
                    bit = GENRE_BIT_LOOKUP.get(genre.lower())
                    if bit is not None and (row_mask & (1 << bit)):
                        tag = _short_genre(genre)
                        if tag not in reasons:
                            reasons.append(tag)
                        if len(reasons) >= 4:
                            break
            if director_match is not None and bool(director_match[idx]):
                if active_director_names:
                    reasons.append(f"By {active_director_names[0]}")
            if intent == "hidden_gem":
                reasons.append("Hidden gem")
            elif intent == "acclaimed":
                reasons.append("Acclaimed")
            if not reasons:
                reasons.append("Story match")

            item: dict[str, Any] = {
                "id": mid,
                "title": row["title"],
                "year": row["year"],
                "poster_path": row["poster_path"],
                "imdb_rating": (
                    round(float(row["imdb_rating"]), 1)
                    if row["imdb_rating"] is not None
                    else None
                ),
                "imdb_voting": row["imdb_voting"],
                "popularity": row["popularity"],
                "duration": row["duration"],
                "language": row["language"],
                "genre": row["genre"],
                "director": row["director"],
                "cast": row["cast"],
                "overview": row["overview"],
                "country": row["country"],
                "score": round(score_val, 4),
                "story_sim": round(story_sim, 4),
                "lexical_hit": lexical_hit,
                "match_reasons": reasons[:5],
            }
            if anchor_sim_val is not None:
                item["anchor_sim"] = round(anchor_sim_val, 4)
            items.append(item)

        retrieve_ms = (time.perf_counter() - t_ret) * 1000.0
        total_ms = (time.perf_counter() - t_total) * 1000.0
        return {
            "prompt": prompt_text,
            "parsed": {
                "clean_story_query": parsed["clean_story_query"],
                "chips": parsed["chips"],
            },
            "timing_ms": {
                "parse": round(parse_ms, 1),
                "encode": round(encode_ms, 1),
                "retrieve": round(retrieve_ms, 1),
                "total": round(total_ms, 1),
            },
            "items": items,
        }

    # === SEARCH ===


