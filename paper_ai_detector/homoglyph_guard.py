"""Report mixed-script lookalikes in otherwise Latin words."""
import re
import unicodedata as ud

CYRILLIC_LOOKALIKES = frozenset("АВЕКМНОРСТХУІЈЅаеорсухіјѕԁԛһӏЬ")
GREEK_LOOKALIKES = frozenset("ΑΒΕΖΗΙΚΜΝΟΡΤΥΧϹανορτυκϲ")
OTHER_LOOKALIKES = frozenset("ıſℓKÅ")
LOOKALIKES = CYRILLIC_LOOKALIKES | GREEK_LOOKALIKES | OTHER_LOOKALIKES
ZERO = frozenset("\u200b\u200c\u200d\u2060\ufeff\u180e\u00ad")
SHORT_ENGLISH_WORDS = frozenset({
    "am", "an", "as", "at", "be", "by", "do", "go", "he", "if", "in", "is",
    "it", "me", "my", "no", "of", "on", "or", "so", "to", "up", "us", "we",
})
GREEK_TO_ASCII = str.maketrans("ανορτυκϲΑΒΕΖΗΙΚΜΝΟΡΤΥΧϹ", "avoptykcABEZHIKMNOPTYXC")


def _is_letter_compat_homoglyph(ch):
    """Flag non-ASCII letterlike NFKC lookalikes (e.g., fullwidth Latin), not superscript digits like km² or Δ¹C."""
    if ch.isascii() or not ud.category(ch).startswith("L"):
        return False
    norm = ud.normalize("NFKC", ch)
    return norm.isascii() and any(c.isalpha() for c in norm)


def _is_greek_math_symbol(token):
    """Exempt short scientific math/unit symbols (e.g., Xτ, μm, αi, ΔC) while catching Greek-spoofed English words."""
    if any(ch in CYRILLIC_LOOKALIKES or ch in OTHER_LOOKALIKES or _is_letter_compat_homoglyph(ch) for ch in token):
        return False
    letters = [ch for ch in token if ch.isalpha()]
    if len(letters) > 3:
        return False
    folded = "".join(letters).translate(GREEK_TO_ASCII)
    if folded.islower() and folded in SHORT_ENGLISH_WORDS:
        return False
    return True


def audit(text):
    zero = sum(ch in ZERO for ch in text)
    count, samples = 0, []
    for token in re.findall(r"[^\W\d_]+", "".join(ch for ch in text if ch not in ZERO)):
        has_ascii_alpha = any(ch.isascii() and ch.isalpha() for ch in token)
        has_compat_letter = any(_is_letter_compat_homoglyph(ch) for ch in token)
        if not (has_ascii_alpha or has_compat_letter):
            continue
        if not has_compat_letter and _is_greek_math_symbol(token):
            continue
        hits = sum(ch in LOOKALIKES or _is_letter_compat_homoglyph(ch) for ch in token)
        count += hits
        if hits and len(samples) < 12 and token not in samples:
            samples.append(token)
    return dict(homoglyph_count=count, zero_width_count=zero, affected_words_sample=samples,
                obfuscation_alert=bool(count or zero),
                interpretation="Structural channels still operate when spelling substitutions defeat literal word matches. Some channels depend on word form and can shift.")

