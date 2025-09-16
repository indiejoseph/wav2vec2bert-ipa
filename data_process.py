import re
from ipa.text_to_ipa import text_to_ipa
from openphonemizer import OpenPhonemizer

en_phonemizer = OpenPhonemizer()
ch = (
    r"[\u4e00-\u9fff\u3400-\u4dbf\U00020000-\U0002a6df"
    r"\U0002a700-\U0002ebef\U00030000-\U000323af"
    r"\ufa0e\ufa0f\ufa11\ufa13\ufa14\ufa1f\ufa21"
    r"\ufa23\ufa24\ufa27\ufa28\ufa29\u3006\u3007]"
    r"[\ufe00-\ufe0f\U000e0100-\U000e01ef]?"
)
RE_WORD_BOUNDARY_PATTERN = re.compile(rf"(?:{ch})+|(?:(?!{ch}).)+", re.S)


def text_processing(text, language="jyutping"):
    out = []
    # split the text by spaces or English words
    parts = [
        m.group(0).strip()
        for m in RE_WORD_BOUNDARY_PATTERN.finditer(text)
        if m.group(0).strip()
    ]
    for i, part in enumerate(parts):
        if re.match(ch, part):
            result, failed_words, success = text_to_ipa(part, language)

            if not success:
                raise ValueError(
                    f"Failed to convert text to IPA: {part}, {failed_words}"
                )

            out.append(result)
        else:
            ipa = en_phonemizer(part)
            ipa = ipa.replace(" ", "|")

            out.append(ipa)

    out = re.sub("[|]{2,}", "", "|".join(out).strip("|"))

    return out
