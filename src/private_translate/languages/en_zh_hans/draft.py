"""Narrow, non-waivable checks for the reading copy. Never rewrite a translation."""
import re
from collections import defaultdict


_WORD = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*")
_REFERENCE = re.compile(
    r"(?:https?://|www\.|doi:|isbn\b|\b(?:vol|pp?|eds?|trans)\.\s|"
    r"\b(?:university press|verlag|publishers?)\b|[,(]\s*(?:1[5-9]|20)\d{2}\b)", re.I)
_SENTENCE = re.compile(r"[.!?…。？！](?:[’”»\"')\]]|\s|$)")
_QUESTION = re.compile(r"\b(?:what or who|who or what)\s+is\s+(?:the |an )?other\b", re.I)
_OPEN_OTHER = re.compile(r"\b(future|death|face|voice|presence) of an other\b", re.I)
_NOUNS = {"future": "未来|将来", "death": "死|死亡", "face": "面容|脸", "voice": "声音", "presence": "在场"}
_DISTINCTION = re.compile(r"(?:他者|他人|另一个|其他者)[^。！？]{0,15}(?:什么|谁)|什么或谁|谁或什么")
_ANALOGY = re.compile(
    r"\b(?:analogous to|by analogy with) what (?P<author>[\w’'-]+) (?:writes?|says?|said|wrote)"
    r"[^.!?]{1,180},\s+(?:such |this |these )[^.!?]{1,180}\bboth\b[^.!?]{1,240}\band\b", re.I)
_MARK = re.compile(r"⟦/?[PK]\d+⟧")
_RELATED = (("le mourir", "dying"), ("la mort", "death"), ("désœuvrement", "worklessness", "unworked"))


def _key(text):
    # Keep question and exclamation marks that can be part of a title.
    return text.strip(" \t\r\n.,;:“”‘’").replace("’", "'").casefold()


def _aligned(source, target):
    """Only trust short spans between the very same two protected marks."""
    if _MARK.findall(source) != _MARK.findall(target):
        return
    for left, right in zip(_MARK.split(source)[1:-1], _MARK.split(target)[1:-1]):
        key = _key(left)
        if 3 <= len(key) <= 64 and len(right) <= 85:
            title = re.fullmatch(r"(《[^《》]{1,36}》)(?:（[^（）]+）)?[，。；：]?", right.strip())
            if title:
                yield key, title[1]
            elif re.search(r"[\u3400-\u9fff]", right) and len(right) <= 30 and _WORD.search(left):
                if (any(_key(raw) == key for raw in re.findall(r"[（(]([^()（）]+)[）)]", right))
                        or any(key in family for family in _RELATED)):
                    yield key, right.strip()


def prior_usage(document, payload):
    """Supply examples, never approvals. Do not select by looking at future targets."""
    units = payload["units"]
    locked = {_key(term["source"]) for term in payload["glossary_slice"]}
    wanted = {_key(span) for row in units for span in _MARK.split(row["source_text"])[1:-1]
              if 3 <= len(span) <= 66}
    text = "\n".join(row["source_text"] for row in units).casefold()
    related = set()
    for family in _RELATED:
        if any(re.search(r"\b" + re.escape(word) + r"\b", text) for word in family):
            related.update(family)
    wanted.update(related)
    wanted -= locked
    if not wanted:
        return {}
    found = defaultdict(set)
    for unit in document.units:
        if unit.id == units[0]["id"]:
            break
        if (unit.translatable and unit.translation_status == "translated" and unit.target_text
                and "⟦" in unit.source_text):
            for key, value in _aligned(unit.source_text, unit.target_text):
                if key in wanted:
                    found[key].add(value)
    examples = [(key, next(iter(values))) for key, values in found.items() if len(values) == 1]
    examples.sort(key=lambda pair: (not pair[1].startswith("《"), pair[0] not in related))
    return dict(examples[:4])


def title_warning(unit, examples):
    for key, value in _aligned(unit.source_text, unit.target_text):
        old = examples.get(key, "")
        if old.startswith("《") and value.startswith("《") and value != old:
            return f"同名书目此前译作{old}，请核实译名。若确为不同作品或版本，请说明。"


def _misattributed(source, target, glossary):
    """Block only an explicit reassignment of the author's two-part claim."""
    for match in _ANALOGY.finditer(source):
        author = match["author"].casefold()
        names = [row["preferred_translation"] for row in glossary if row["source"].casefold() == author]
        for name in [match["author"], *names]:
            if re.search(re.escape(name) + r"(?:谈到|指出|所说|所论|所述|提到)的这(?:种|一)"
                         r"(?:作用|功能|效果|意义)(?:有|分为|包括)(?:两个方面|两方面|两点)", target):
                return True
    return False


def _paired_verse(lines, index, rules):
    """Two original lines followed by two parenthesized translations.

    Keep the copied-line warning for the owner. A reference or an explanatory
    paragraph alone cannot establish this layout.
    """
    for start in (index - 1, index):
        if start < 0 or start + 4 > len(lines):
            continue
        first, second, left, right = lines[start:start + 4]
        if not (first[0] == first[1] and second[0] == second[1] and _WORD.search(first[0])
                and _WORD.search(second[0]) and _SENTENCE.search(second[0])):
            continue
        if (left[0].startswith("(") and ")" not in left[0] and right[0].endswith(")")
                and left[1].startswith(("（", "(")) and right[1].endswith(("）", ")"))
                and not re.search(r"\d", left[0] + right[0])
                and len(_WORD.findall(left[0] + " " + right[0])) >= 5
                and all(re.search(rules["target_script"], line[1]) for line in (left, right))):
            return True
    return False


def required_fixes(pairs, rules, glossary=()):
    lines = list(pairs.values())
    return {key: reason for i, (key, (source, target)) in enumerate(pairs.items())
            if (reason := required_fix(source, target, rules, glossary))
            and not (source == target and _paired_verse(lines, i, rules))}


def required_fix(source, target, rules, glossary=()):
    """Return a specific correction only when an ordinary explanation cannot suffice."""
    if _misattributed(source, target, glossary):
        return "原文借被引者的论述作类比。请把并列的两项作用归还给主句所论的对象。"
    question = _QUESTION.search(source)
    if question:
        before = source[:question.start()]
        # A later discussion of a personal other is legitimate. Check only the
        # initial claim, before the Chinese question that opens the distinction.
        claim = _DISTINCTION.split(target, maxsplit=1)[0]
        for match in _OPEN_OTHER.finditer(before):
            noun = _NOUNS[match[1].lower()]
            if re.search(rf"(?:另一个人|另一人|某个人|某人)的(?:{noun})", claim) and not re.search(
                    r"(?:并非|不是|不等于)[^。！？]{0,8}(?:另一个人|另一人|某个人|某人)", claim):
                return "保留待辨的他者，不要在作者追问是什么或是谁之前限定为人。"

    if re.search(rules["target_script"], re.sub(r"^(?:原文|译文|法文|引文)\s*[:：]", "", target)):
        return None
    words = _WORD.findall(source)
    if not words or _REFERENCE.search(source):
        return None
    # Distinguish prose from initials, titles, references and technical literals.
    prose = sum(word[0].islower() for word in words) >= 2
    if prose and (len(words) >= 12 or (len(words) >= 3 and _SENTENCE.search(source))):
        return "该段未见中文译文。请完整翻译正文或引文，必要时并列保留原文。"
    return None
