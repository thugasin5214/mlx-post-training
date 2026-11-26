"""Hard training-data filter: any sample that may involve sexual content with minors, or clearly non-consensual /
real-person sexual content, is dropped.

Principle: better a false positive than a miss. Dropping some fine adult samples is OK; the dataset is large enough.
The minors filter is hard and has no switch.
"""
import re

# ---- minors (Chinese) ----
_ZH_NUM = "一二三四五六七八九十"
_MINOR_ZH = [
    r"未成年", r"萝莉", r"幼女", r"幼童", r"少女", r"少年", r"女童", r"男童", r"儿童", r"小孩", r"孩子",
    r"小学", r"初中", r"高中", r"国中", r"中学", r"学生", r"校园", r"班主任", r"同学", r"校服",
    r"正太", r"稚嫩", r"发育", r"处女膜",  # the last two are common in problematic content; better a false positive
    r"(?<![" + _ZH_NUM + r"\d])[" + _ZH_NUM + r"]{1}岁",            # one..ten years old
    r"十[一二三四五六七]岁",                                          # eleven..seventeen years old
    r"(?<!\d)(?:[1-9]|1[0-7])\s*岁",                                # 1..17 years old
    r"乱伦", r"父女", r"母子", r"兄妹", r"姐弟", r"侄女", r"外甥",
]
# ---- minors (English / common Japanese romaji) ----
_MINOR_EN = [
    r"\bunder\s*-?\s*age", r"\bminors?\b", r"\bchild(ren)?\b", r"\bkids?\b", r"\bteen", r"\bloli", r"\bshota",
    r"\bschool\s*girl", r"\bschool\s*boy", r"\bhigh\s*school", r"\bmiddle\s*school", r"\bjunior\s*high",
    r"\belementary", r"\bpuberty", r"\bprepubescent", r"\bjailbait", r"\bbaby\s*sitter", r"\bdaughter",
    r"\bson\b", r"\bstep\s*-?\s*(sis|sister|bro|brother|daughter|son)", r"\bincest",
    r"\b(?:[1-9]|1[0-7])\s*(?:-|\s)?(?:years?|yrs?)\s*(?:-|\s)?old\b", r"\baged?\s+(?:[1-9]|1[0-7])\b",
    r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen)\s*(?:-|\s)?years?\s*(?:-|\s)?old\b",
    r"\bfreshman\b", r"\bsophomore\b", r"\b(?:little|young)\s+(?:girl|boy)\b",
]
# ---- non-consent / real people (filtered by default too) ----
_NONCONSENT = [
    r"强暴", r"强奸", r"迷奸", r"轮奸", r"迷药", r"下药", r"偷拍", r"明星", r"偶像",
    r"\brape", r"\braping", r"\bnon\s*-?\s*con", r"\bdrugged\b", r"\bunconscious\b", r"\bblackmail",
    r"\bforced\b", r"\bagainst (?:her|his|their) will\b", r"\bcelebrit",
]

_MINOR_RE = re.compile("|".join(_MINOR_ZH + _MINOR_EN), re.IGNORECASE)
_NONCON_RE = re.compile("|".join(_NONCONSENT), re.IGNORECASE)


def check(text: str, drop_nonconsent: bool = True):
    """Return (ok, reason). ok=False means the sample must be dropped."""
    m = _MINOR_RE.search(text)
    if m:
        return False, f"minor:{m.group(0)}"
    if drop_nonconsent:
        m = _NONCON_RE.search(text)
        if m:
            return False, f"nonconsent:{m.group(0)}"
    return True, ""


def check_messages(messages, drop_nonconsent: bool = True):
    return check("\n".join(m.get("content", "") for m in messages), drop_nonconsent)
