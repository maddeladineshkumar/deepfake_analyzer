"""Shared Unicode-safe keyword normalization and matching utilities.

Used by both Tier 4 (`cross_modal.py`) and the Decision Engine
(`explainability.py`) so panic, CTA, and urgency detection enforce identical
NFKC normalization, invisible zero-width stripping, and Unicode word boundaries
(treating combining marks Mn/Mc/Me as word characters for Indic scripts).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from typing import Final

# Zero-width obfuscators stripped prior to matching.
# Intentionally excludes ZWNJ (\u200c) and ZWJ (\u200d) globally because they are
# legitimate orthographic joiners/non-joiners in Indic scripts; those are
# stripped only when wedged between ASCII letters/digits below.
_ZERO_WIDTH_OBFUSCATORS: Final[dict[int, int | None]] = str.maketrans(
    "", "", "\u200b\u200e\u200f\u00ad\ufeff"
)
_ASCII_ZWJ_OBFUSCATOR_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<=[A-Za-z0-9])[\u200c\u200d]+(?=[A-Za-z0-9])"
)
# Fold Indic decimal digits (Devanagari, Tamil, Telugu) to ASCII 0-9 so numeric
# panic codes such as Section "१४४" match identically to "144" under Unicode
# word boundaries (e.g., "१४४०p" -> "1440p" still stays suppressed).
_INDIC_DIGIT_TRANS: Final[dict[int, int]] = str.maketrans(
    "०१२३४५६७८९௦௧௨௩௪௫௬௭௮௯౦౧౨౩౪౫౬౭౮౯",
    "012345678901234567890123456789",
)

# Canonical 16 Latin/Hinglish panic terms (kept separate from Indic terms so
# existing PANIC_KEYWORDS callers remain backwards-compatible).
LATIN_PANIC_KEYWORDS: Final[tuple[str, ...]] = (
    "curfew",
    "bomb",
    "kidnapping",
    "riot",
    "danga",
    "bacha chor",
    "blast",
    "emergency",
    "attack",
    "khatra",
    "police",
    "warning",
    "144",
    "jaldi share karo",
    "dhyan se suno",
    "schools band",
)

# Native Devanagari (Hindi), Tamil, and Telugu panic/threat terms.
INDIC_PANIC_KEYWORDS: Final[tuple[str, ...]] = (
    # Hindi (Devanagari)
    "कर्फ्यू",
    "बम",
    "धमाका",
    "विस्फोट",
    "अपहरण",
    "बच्चा चोर",
    "दंगा",
    "आपातकाल",
    "हमला",
    "खतरा",
    "पुलिस",
    "चेतावनी",
    "अफवाह",
    "स्कूल बंद",
    "जल्दी शेयर",
    # Tamil
    "ஊரடங்கு",
    "குண்டு",
    "வெடிப்பு",
    "கடத்தல்",
    "கலவரம்",
    "அவசர",
    "தாக்குதல்",
    "அபாயம்",
    "காவல்துறை",
    "போலீஸ்",
    "எச்சரிக்கை",
    "பள்ளி மூடல்",
    "உடனே பகிரவும்",
    # Telugu
    "కర్ఫ్యూ",
    "బాంబు",
    "పేలుడు",
    "కిడ్నాప్",
    "అపహరణ",
    "అల్లర్లు",
    "అత్యవసర",
    "దాడి",
    "ప్రమాదం",
    "పోలీసులు",
    "హెచ్చరిక",
    "స్కూల్స్ బంద్",
    "వెంటనే షేర్ చేయండి",
)

PANIC_KEYWORDS_ALL: Final[tuple[str, ...]] = (
    *LATIN_PANIC_KEYWORDS,
    *INDIC_PANIC_KEYWORDS,
)

# Call-to-action forwarding/virality phrases (Latin/Hinglish + HI/TA/TE).
CTA_KEYWORDS: Final[tuple[str, ...]] = (
    # Latin / Hinglish
    "share before delete",
    "forward to all",
    "sabko bhejo",
    "viral karo",
    "jaldi share",
    "forwarded as received",
    # Hindi (Devanagari)
    "जल्दी शेयर",
    "तुरंत शेयर",
    "सबको भेजो",
    "सबको भेजें",
    "सभी को भेजें",
    "आगे भेजें",
    "आगे भेजो",
    "फॉरवर्ड करें",
    "फॉरवर्ड करो",
    "वायरल करें",
    "वायरल करो",
    "डिलीट होने से पहले",
    # Tamil
    "உடனே பகிரவும்",
    "உடனடியாக பகிரவும்",
    "அனைவருக்கும் பகிரவும்",
    "எல்லோருக்கும் பகிரவும்",
    "முன்னனுப்பவும்",
    "வைரல் ஆக்கவும்",
    "நீக்குவதற்கு முன்",
    # Telugu
    "వెంటనే షేర్ చేయండి",
    "తక్షణమే షేర్ చేయండి",
    "అందరికీ షేర్ చేయండి",
    "అందరికీ పంపండి",
    "ఫార్వర్డ్ చేయండి",
    "వైరల్ చేయండి",
    "డిలీట్ కాకముందే",
)

# Urgency terms (Latin + HI/TA/TE) used in PVI urgency component.
URGENCY_KEYWORDS: Final[tuple[str, ...]] = (
    "urgent",
    "emergency",
    "तुरंत",
    "अत्यावश्यक",
    "आपातकाल",
    "आपातकालीन",
    "அவசர",
    "அவசரம்",
    "உடனடி",
    "உடனடியாக",
    "உடனே",
    "అత్యవసర",
    "అత్యవసరం",
    "తక్షణమే",
    "వెంటనే",
)

_PANIC_KEYWORD_PATTERNS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    # Latin / Hinglish
    ("curfew", re.compile(r"curfew(?:s)?")),
    ("bomb", re.compile(r"bomb(?:ings|ing|ers|er|ed|s)?")),
    ("kidnapping", re.compile(r"kidnapping(?:s)?")),
    ("riot", re.compile(r"riot(?:ing|ers|er|ed|s)?")),
    ("danga", re.compile(r"danga")),
    ("bacha chor", re.compile(r"bach{1,2}a[\s-]+chor(?:s)?")),
    ("blast", re.compile(r"blast(?:s|ed|ing)?")),
    ("emergency", re.compile(r"emergenc(?:y|ies)")),
    ("attack", re.compile(r"attack(?:ing|ers|er|ed|s)?")),
    ("khatra", re.compile(r"khatra")),
    ("police", re.compile(r"police")),
    ("warning", re.compile(r"warning(?:s)?")),
    ("144", re.compile(r"144")),
    ("jaldi share karo", re.compile(r"jaldi\s+share\s+karo")),
    ("dhyan se suno", re.compile(r"dhyan\s+se\s+suno")),
    ("schools band", re.compile(r"schools\s+band")),
    # Hindi (Devanagari) — allow optional nukta (\u093c) where common
    ("कर्फ्यू", re.compile(r"कर्फ\u093c?्यू")),
    ("बम", re.compile(r"बम")),
    ("धमाका", re.compile(r"धमाक[ाे]")),
    ("विस्फोट", re.compile(r"विस्फोट(?:ों)?")),
    ("अपहरण", re.compile(r"अपहरण")),
    ("बच्चा चोर", re.compile(r"बच्चा[\s-]+चोर(?:ों)?")),
    ("दंगा", re.compile(r"दंग(?:ा|े|ों)")),
    ("आपातकाल", re.compile(r"आपातकाल(?:ीन)?")),
    ("हमला", re.compile(r"हमल(?:ा|े|ों)")),
    ("खतरा", re.compile(r"ख\u093c?तर(?:ा|े)")),
    ("पुलिस", re.compile(r"पुलिस")),
    ("चेतावनी", re.compile(r"चेतावन(?:ियाँ|ियां|ी)")),
    ("अफवाह", re.compile(r"अफ\u093c?वाह(?:ें|ों)?")),
    ("स्कूल बंद", re.compile(r"स्कूल\s+बंद")),
    ("जल्दी शेयर", re.compile(r"(?:जल्दी|तुरंत)\s+शेयर")),
    # Tamil — accept common compound/plural forms
    ("ஊரடங்கு", re.compile(r"ஊரடங்க(?:ில்|ை|ு(?:க்கு|கள்|ம்)?)")),
    ("குண்டு", re.compile(r"(?:வெடி)?குண்டு(?:வெடிப்பு|கள்)?")),
    ("வெடிப்பு", re.compile(r"வெடிப்பு(?:கள்)?")),
    ("கடத்தல்", re.compile(r"கடத்தல்(?:கள்)?")),
    ("கலவரம்", re.compile(r"கலவர(?:த்தில்|ங்கள்|ம்)")),
    ("அவசர", re.compile(r"அவசர(?:நிலை|கால|ம்)?")),
    ("தாக்குதல்", re.compile(r"தாக்குதல்(?:கள்)?")),
    ("அபாயம்", re.compile(r"அபாய(?:ங்கள்|ம்)?")),
    ("காவல்துறை", re.compile(r"காவல்துறை(?:யினர்|யின்)?")),
    ("போலீஸ்", re.compile(r"போலீசார்|போலீஸ்")),
    ("எச்சரிக்கை", re.compile(r"எச்சரிக்கை(?:கள்)?")),
    ("பள்ளி மூடல்", re.compile(r"பள்ளி(?:கள்)?\s+மூடல்")),
    ("உடனே பகிரவும்", re.compile(r"(?:உடனே|உடனடியாக|அனைவருக்கும்|எல்லோருக்கும்)\s+பகிரவும்")),
    # Telugu — accept standard plural/stem forms; exclude playful "అల్లరి"
    ("కర్ఫ్యూ", re.compile(r"కర్ఫ్యూ(?:ను|లో)?")),
    ("బాంబు", re.compile(r"బాంబు(?:లు|ల)?")),
    ("పేలుడు", re.compile(r"పేలు(?:ళ్లు|ళ్ళు|డు)")),
    ("కిడ్నాప్", re.compile(r"కిడ్నాప్(?:లు)?")),
    ("అపహరణ", re.compile(r"అపహరణ(?:లు)?")),
    ("అల్లర్లు", re.compile(r"అల్లర్(?:లు|ల)")),
    ("అత్యవసర", re.compile(r"అత్యవసర(?:మైన|ం)?")),
    ("దాడి", re.compile(r"దా(?:డులు|డి)")),
    ("ప్రమాదం", re.compile(r"ప్రమాద(?:ాలు|ం)?")),
    ("పోలీసులు", re.compile(r"పోలీసులు|పోలీసు|పోలీస్")),
    ("హెచ్చరిక", re.compile(r"హెచ్చరిక(?:లు)?")),
    ("స్కూల్స్ బంద్", re.compile(r"(?:స్కూల్స్\s+బంద్|పాఠశాలలు\s+మూసివేత)")),
    ("వెంటనే షేర్ చేయండి", re.compile(r"(?:వెంటనే|తక్షణమే|అందరికీ)\s+షేర్\s+చేయండి")),
)

_CTA_KEYWORD_PATTERNS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    # Latin / Hinglish
    ("share before delete", re.compile(r"share\s+before\s+delete")),
    ("forward to all", re.compile(r"forward\s+to\s+all")),
    ("sabko bhejo", re.compile(r"sabko\s+bhejo")),
    ("viral karo", re.compile(r"viral\s+karo")),
    ("jaldi share", re.compile(r"jaldi\s+share")),
    ("forwarded as received", re.compile(r"forwarded\s+as\s+received")),
    # Hindi (Devanagari)
    ("जल्दी शेयर", re.compile(r"जल्दी\s+शेयर")),
    ("तुरंत शेयर", re.compile(r"तुरंत\s+शेयर")),
    ("सबको भेजो", re.compile(r"सबको\s+भेजो")),
    ("सबको भेजें", re.compile(r"सबको\s+भेजें")),
    ("सभी को भेजें", re.compile(r"सभी\s+को\s+भेजें")),
    ("आगे भेजें", re.compile(r"आगे\s+भेजें")),
    ("आगे भेजो", re.compile(r"आगे\s+भेजो")),
    ("फॉरवर्ड करें", re.compile(r"फॉरवर्ड\s+करें")),
    ("फॉरवर्ड करो", re.compile(r"फॉरवर्ड\s+करो")),
    ("वायरल करें", re.compile(r"वायरल\s+करें")),
    ("वायरल करो", re.compile(r"वायरल\s+करो")),
    ("डिलीट होने से पहले", re.compile(r"डिलीट\s+होने\s+से\s+पहले")),
    # Tamil
    ("உடனே பகிரவும்", re.compile(r"உடனே\s+பகிரவும்")),
    ("உடனடியாக பகிரவும்", re.compile(r"உடனடியாக\s+பகிரவும்")),
    ("அனைவருக்கும் பகிரவும்", re.compile(r"அனைவருக்கும்\s+பகிரவும்")),
    ("எல்லோருக்கும் பகிரவும்", re.compile(r"எல்லோருக்கும்\s+பகிரவும்")),
    ("முன்னனுப்பவும்", re.compile(r"முன்னனுப்பவும்")),
    ("வைரல் ஆக்கவும்", re.compile(r"வைரல்\s+ஆக்கவும்")),
    ("நீக்குவதற்கு முன்", re.compile(r"நீக்குவதற்கு\s+முன்")),
    # Telugu
    ("వెంటనే షేర్ చేయండి", re.compile(r"వెంటనే\s+షేర్\s+చేయండి")),
    ("తక్షణమే షేర్ చేయండి", re.compile(r"తక్షణమే\s+షేర్\s+చేయండి")),
    ("అందరికీ షేర్ చేయండి", re.compile(r"అందరికీ\s+షేర్\s+చేయండి")),
    ("అందరికీ పంపండి", re.compile(r"అందరికీ\s+పంపండి")),
    ("ఫార్వర్డ్ చేయండి", re.compile(r"ఫార్వర్డ్\s+చేయండి")),
    ("వైరల్ చేయండి", re.compile(r"వైరల్\s+చేయండి")),
    ("డిలీట్ కాకముందే", re.compile(r"డిలీట్\s+కాకముందే")),
)

_URGENCY_KEYWORD_PATTERNS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    ("urgent", re.compile(r"urgent(?:ly)?")),
    ("emergency", re.compile(r"emergenc(?:y|ies)")),
    ("तुरंत", re.compile(r"तुरंत")),
    ("अत्यावश्यक", re.compile(r"अत्यावश्यक")),
    ("आपातकाल", re.compile(r"आपातकाल(?:ीन)?")),
    ("அவசர", re.compile(r"அவசர(?:ம்|நிலை|கால)?")),
    ("உடனடி", re.compile(r"உடனடி(?:யாக)?")),
    ("உடனே", re.compile(r"உடனே")),
    ("అత్యవసర", re.compile(r"అత్యవసర(?:ం|మైన)?")),
    ("తక్షణమే", re.compile(r"తక్షణమే")),
    ("వెంటనే", re.compile(r"వెంటనే")),
)


def is_unicode_word_char(ch: str) -> bool:
    """Return True for Unicode letters (L), numbers (N), and combining marks (M)."""
    return bool(ch) and unicodedata.category(ch)[0] in ("L", "N", "M")


def normalize_search_text(text: str) -> str:
    """Normalize stylized Unicode (NFKC), strip invisible obfuscators, and fold Indic digits."""
    cleaned = unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH_OBFUSCATORS)
    cleaned = _ASCII_ZWJ_OBFUSCATOR_RE.sub("", cleaned)
    return cleaned.translate(_INDIC_DIGIT_TRANS)


def match_keyword_patterns(
    text: str,
    patterns: Sequence[tuple[str, re.Pattern[str]]],
) -> list[str]:
    """Match regex keyword patterns using NFKC normalization, ZW-stripping, and Unicode L/N/M word boundaries."""
    if not text:
        return []
    normalized = " ".join(normalize_search_text(text).lower().split())
    if not normalized:
        return []
    text_len = len(normalized)
    matched: list[str] = []
    for keyword, pattern in patterns:
        for hit in pattern.finditer(normalized):
            start, end = hit.span()
            left_ok = start == 0 or not is_unicode_word_char(normalized[start - 1])
            right_ok = end == text_len or not is_unicode_word_char(normalized[end])
            if left_ok and right_ok:
                matched.append(keyword)
                break
    return matched


def find_panic_keywords(text: str) -> list[str]:
    """Find all Latin/Hinglish and native Indic panic keywords present in text."""
    return match_keyword_patterns(text, _PANIC_KEYWORD_PATTERNS)


def find_cta_keywords(text: str) -> list[str]:
    """Find all Latin/Hinglish and native Indic forwarding/virality CTA phrases present in text."""
    return match_keyword_patterns(text, _CTA_KEYWORD_PATTERNS)


def has_urgency_keyword(text: str) -> bool:
    """Return True if any Latin or native Indic urgency cue matches with Unicode word boundaries."""
    return bool(match_keyword_patterns(text, _URGENCY_KEYWORD_PATTERNS))
