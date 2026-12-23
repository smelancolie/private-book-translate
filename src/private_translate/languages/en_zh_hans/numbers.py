"""Compare dated references without treating the Chinese month as an extra number."""
from collections import Counter
import re


_MONTHS = {}
_NAMES = "January February March April May June July August September October November December"
for index, name in enumerate(_NAMES.split(), 1):
    _MONTHS[name.lower()] = _MONTHS[name[:3].lower()] = index
_MONTHS["sept"] = 9
_ZH_MONTHS = "一 二 三 四 五 六 七 八 九 十 十一 十二".split()
_DAY = r"(?:0?[1-9]|[12][0-9]|3[01])"
_EN = re.compile(
    rf"(?<![a-z0-9])(?:(?P<before>{_DAY})(?:st|nd|rd|th)?\s+)?"
    rf"(?P<month>{'|'.join(_MONTHS)})\.?"
    rf"(?:\s+(?P<after>{_DAY})(?:st|nd|rd|th)?)?,?\s+(?P<year>[0-9]{{4}})(?![0-9])",
    re.IGNORECASE | re.ASCII,
)
_ZH = re.compile(
    r"(?<!\d)(?P<year>[0-9]{4})\s*年\s*(?P<month>0?[1-9]|1[012]|十[一二]?|[一二三四五六七八九])\s*月"
    rf"(?:\s*(?P<day>{_DAY})\s*[日号])?"
)
_EN_SECTION = re.compile(r"\b(lecture|chapter)\s+([1-9][0-9]?)(?![0-9])", re.I | re.ASCII)
_ZH_SECTION = re.compile(r"第\s*([一二三四五六七八九十]{1,3}|[1-9][0-9]?)\s*([讲章])")
_DIGITS = " 一二三四五六七八九"
_ORDINALS = {_DIGITS[i]: str(i) for i in range(1, 10)}
for tens in range(1, 10):
    for units in range(10):
        prefix = "" if tens == 1 else _DIGITS[tens]
        _ORDINALS[prefix + "十" + _DIGITS[units].strip()] = str(tens * 10 + units)


def reference_numbers_match(source, target, pattern):
    sections = _EN_SECTION.search(source)

    def values(text):
        references = Counter()

        def capture(match):
            month = match["month"]
            if match.re is _EN:
                if match["before"] and match["after"]:
                    return match[0]  # Ambiguous, leave every digit for the ordinary check.
                day = match["before"] or match["after"]
                month = _MONTHS[month.lower()]
            else:
                day = match["day"]
                month = int(month) if month.isdigit() else _ZH_MONTHS.index(month) + 1
            references[match["year"], month, int(day or 0)] += 1
            return " "

        def section(match):
            if match.re is _EN_SECTION:
                kind, number = match[1].lower(), match[2]
            else:
                kind = "lecture" if match[2] == "讲" else "chapter"
                number = _ORDINALS.get(match[1], match[1])
            references[kind, number] += 1
            return " "

        if sections:
            text = _ZH_SECTION.sub(section, _EN_SECTION.sub(section, text))
        text = _ZH.sub(capture, _EN.sub(capture, text))
        return references, Counter(re.findall(pattern, text))

    return values(source) == values(target)
