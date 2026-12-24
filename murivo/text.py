"""Text frontends. Each released checkpoint keeps the exact text processing it was trained with."""


import json
import os
import re
import unicodedata
from typing import Dict, List, Optional


PUNCT = ".,?!;:-'\""


LATIN_BASE = "abcdefghijklmnopqrstuvwxyz"


COMBINING_GRAVE = "\u0300"


COMBINING_ACUTE = "\u0301"


COMBINING_MACRON = "\u0304"


COMBINING_DOT_BELOW = "\u0323"


SPECIAL = ["<pad>", "<unk>", " "]


HAUSA_HOOKED = "ɓɗƙƴ'"


AFRICAN_TONES = "àáèéìíòóùúẹọṣịụḿńǹṅñ"


PAN_AFRICAN_SPECIAL = "ɖƒɣʋĩũɲŋɔɛëãõẽ"


COMBINING_TILDE = "\u0303"


COMBINING_MARKS = COMBINING_GRAVE + COMBINING_ACUTE + COMBINING_MACRON + COMBINING_DOT_BELOW + COMBINING_TILDE


IPA_PHONEMES = "ɑæʌɔɒəɚɛɜɡɪʃʊʒˈˌːθðŋɹ"


PAN_AFRICAN_VOCAB = SPECIAL + sorted(list(set(
    LATIN_BASE + PUNCT + HAUSA_HOOKED + AFRICAN_TONES + PAN_AFRICAN_SPECIAL + COMBINING_MARKS + IPA_PHONEMES
)))


AFRICAN_TO_MMS_ASCII = str.maketrans({
    "ɓ": "b", "ɗ": "d", "ƙ": "k", "ƴ": "y",
    "ẹ": "e", "ọ": "o", "ṣ": "s", "ị": "i", "ụ": "u", "ṅ": "n", "ñ": "n",
    "ɖ": "d", "ƒ": "f", "ɣ": "g", "ʋ": "v", "ĩ": "i", "ũ": "u", "ɲ": "n",
    "ŋ": "n", "ɔ": "o", "ɛ": "e",
    "á": "a", "à": "a", "é": "e", "è": "e", "í": "i", "ì": "i",
    "ó": "o", "ò": "o", "ú": "u", "ù": "u",
    "’": "'", "‘": "'", "“": "", "”": "", "—": " ", "–": " ",
})


HAUSA_NUMS = {
    0: "sifili", 1: "ɗaya", 2: "biyu", 3: "uku", 4: "huɗu", 5: "biyar",
    6: "shida", 7: "bakwai", 8: "takwas", 9: "tara", 10: "goma",
    11: "goma sha ɗaya", 12: "goma sha biyu", 13: "goma sha uku", 14: "goma sha huɗu",
    15: "goma sha biyar", 16: "goma sha shida", 17: "goma sha bakwai", 18: "goma sha takwas",
    19: "goma sha tara", 20: "ashirin", 30: "talatin", 40: "arba'in", 50: "hamsin",
    60: "sittin", 70: "saba'in", 80: "tamanin", 90: "tasa'in", 100: "ɗari"
}


def hausa_int_to_words(n: int) -> str:
    if n in HAUSA_NUMS:
        return HAUSA_NUMS[n]
    if n < 100:
        tens = (n // 10) * 10
        rem = n % 10
        return f"{HAUSA_NUMS.get(tens, '')} da {HAUSA_NUMS.get(rem, '')}".strip()
    return str(n)


class SingleLanguageFrontend:
    """Canonical Orthographic Normalizer & Tokenizer for Nigerian Languages."""
    def __init__(self, vocab: List[str], lang: str = "hausa"):
        self.vocab = list(vocab)
        self.lang = lang.lower()
        self.stoi = {ch: i for i, ch in enumerate(self.vocab)}

    def normalize(self, text: str) -> str:
        if not text:
            return ""

        if self.lang == "hausa":
            t = re.sub(r"\s*=\s*", " ", text)
            t = re.sub(r"(\w+)=(\w+)", r"\1 \2", t)
            t = unicodedata.normalize("NFD", t.strip())
            filtered = [ch for ch in t if unicodedata.category(ch) != "Mn"]
            t = "".join(filtered)
            t = unicodedata.normalize("NFC", t)
            t = re.sub(r"₦\s*(\d+)", lambda m: f"{hausa_int_to_words(int(m.group(1)))} naira", t)
            t = re.sub(r"\b(\d+)\b", lambda m: hausa_int_to_words(int(m.group(1))), t)
            t = t.replace("’y", "ƴ").replace("'y", "ƴ")
        elif self.lang == "yoruba":
            t = unicodedata.normalize("NFC", text.strip())
            t = re.sub(r"₦\s*(\d+)", lambda m: f"náírà {m.group(1)}", t)
        elif self.lang == "igbo":
            t = unicodedata.normalize("NFC", text.strip())
            t = re.sub(r"₦\s*(\d+)", lambda m: f"naira {m.group(1)}", t)
        else:
            t = unicodedata.normalize("NFC", text.strip())

        t = t.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
        t = t.replace("–", "-").replace("—", "-").replace("…", "...")
        t = re.sub(r"\s+", " ", t)

        cleaned = "".join(ch.lower() if ch.lower() in self.stoi else " " for ch in t)
        return re.sub(r"\s+", " ", cleaned).strip()

    def encode(self, text: str) -> List[int]:
        normalized = self.normalize(text)
        return [self.stoi.get(ch, self.stoi["<unk>"]) for ch in normalized]


class OctaFrontend:
    """Canonical Orthographic Normalizer & Tokenizer for Nigerian Languages."""
    def __init__(self, vocab: List[str], lang: str = "hausa"):
        self.vocab = list(vocab)
        self.lang = lang.lower()
        self.stoi = {ch: i for i, ch in enumerate(self.vocab)}

    def normalize(self, text: str) -> str:
        if not text:
            return ""

        if self.lang == "hausa":
            t = re.sub(r"\s*=\s*", " ", text)
            t = re.sub(r"(\w+)=(\w+)", r"\1 \2", t)
            t = unicodedata.normalize("NFD", t.strip())
            filtered = [ch for ch in t if unicodedata.category(ch) != "Mn"]
            t = "".join(filtered)
            t = unicodedata.normalize("NFC", t)
            t = re.sub(r"₦\s*(\d+)", lambda m: f"{hausa_int_to_words(int(m.group(1)))} naira", t)
            t = re.sub(r"\b(\d+)\b", lambda m: hausa_int_to_words(int(m.group(1))), t)
            t = t.replace("’y", "ƴ").replace("'y", "ƴ")
        elif self.lang == "yoruba":
            t = unicodedata.normalize("NFC", text.strip())
            yoruba_tone_map = str.maketrans({
                "á": "a", "à": "a", "é": "e", "è": "e", "í": "i", "ì": "i",
                "ó": "o", "ò": "o", "ú": "u", "ù": "u",
                "\u0300": "", "\u0301": "", "\u0304": "", "\u0302": "", "\u030c": ""
            })
            t = t.translate(yoruba_tone_map)
            t = re.sub(r"₦\s*(\d+)", lambda m: f"naira {m.group(1)}", t)
        elif self.lang == "igbo":
            t = unicodedata.normalize("NFC", text.strip())
            t = re.sub(r"₦\s*(\d+)", lambda m: f"naira {m.group(1)}", t)
        else:
            t = unicodedata.normalize("NFC", text.strip())

        t = t.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
        t = t.replace("–", "-").replace("—", "-").replace("…", "...")
        t = re.sub(r"\s+", " ", t)

        cleaned = "".join(ch.lower() if ch.lower() in self.stoi else " " for ch in t)
        return re.sub(r"\s+", " ", cleaned).strip()

    def encode(self, text: str) -> List[int]:
        normalized = self.normalize(text)
        return [self.stoi.get(ch, self.stoi["<unk>"]) for ch in normalized]


class EnglishFrontend:
    """Deterministic English IPA Phonetic Frontend with Acronym & Vowel Normalization."""
    def __init__(self, vocab: List[str], dict_path: str = "cmu_ipa_dict.json"):
        self.vocab = list(vocab)
        self.stoi = {ch: i for i, ch in enumerate(self.vocab)}

        # Load 125,770-word offline dictionary if available
        self.cmu_dict: Dict[str, str] = {}
        search_paths = [
            dict_path,
            os.path.join(os.path.dirname(os.path.abspath(__file__)), dict_path),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "cmu_ipa_dict.json"),
            os.path.join(os.getcwd(), "cmu_ipa_dict.json"),
            os.path.join(os.getcwd(), "murivo_wazobia_showcase_audio", "cmu_ipa_dict.json"),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "murivo_wazobia_showcase_audio", "cmu_ipa_dict.json"),
            os.path.join(os.getcwd(), "rapido_wazobia_showcase_audio", "cmu_ipa_dict.json"),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "rapido_wazobia_showcase_audio", "cmu_ipa_dict.json"),
        ]
        resolved_dict = None
        for sp in search_paths:
            if sp and os.path.exists(sp):
                resolved_dict = sp
                break

        if resolved_dict:
            try:
                with open(resolved_dict, "r", encoding="utf-8") as f:
                    self.cmu_dict = json.load(f)
                print(f"📖 Loaded Offline English CMUDict: {len(self.cmu_dict)} words from {os.path.basename(resolved_dict)}")
            except Exception as e:
                print(f"⚠️ Could not load {resolved_dict}: {e}")
        else:
            print("⚠️ CMU IPA dictionary not found in search paths. Using fallback normalization.")

    def normalize(self, text: str) -> str:
        if not text:
            return ""
        t = unicodedata.normalize("NFC", text.strip())
        t = re.sub(r'http\S+|www\.\S+', '', t)
        t = re.sub(r'<[^>]+>', '', t)
        t = re.sub(r'[\[\]{}()<>\*#_~`^|\\]', ' ', t)
        t = t.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
        t = t.replace("–", "-").replace("—", "-").replace("…", "...")
        acronyms = {
            r"\bAI\b": "A. I.",
            r"\bGPU\b": "G. P. U.",
            r"\bGPUs\b": "G. P. Us",
            r"\bCPU\b": "C. P. U.",
            r"\bCPUs\b": "C. P. Us",
            r"\bAPI\b": "A. P. I.",
            r"\bAPIs\b": "A. P. Is",
            r"\bCEO\b": "C. E. O.",
            r"\bCTO\b": "C. T. O.",
            r"\bCFO\b": "C. F. O.",
            r"\bUSA\b": "U. S. A.",
            r"\bUK\b": "U. K.",
            r"\bTTS\b": "T. T. S.",
            r"\bLLM\b": "L. L. M.",
            r"\bLLMs\b": "L. L. Ms",
            r"\bTV\b": "T. V.",
        }
        for pat, rep in acronyms.items():
            t = re.sub(pat, rep, t)
        t = re.sub(r"\s+", " ", t).strip()
        if t and t[-1] not in ".?!":
            t += "."
        return t

    def word_to_ipa(self, word: str) -> str:
        clean = re.sub(r"[^a-zA-Z']", "", word).lower()
        if not clean:
            return word
        if clean in self.cmu_dict:
            return self.cmu_dict[clean]
        if clean.endswith("'s") and clean[:-2] in self.cmu_dict:
            return self.cmu_dict[clean[:-2]] + "z"
        if clean.endswith("s") and clean[:-1] in self.cmu_dict:
            return self.cmu_dict[clean[:-1]] + "s"
        return clean

    def phonemize(self, text: str) -> str:
        norm = self.normalize(text)
        if not norm:
            return ""

        # Use offline 125,770-word CMUDict
        if self.cmu_dict:
            tokens = re.findall(r"\w+|[^\w\s]", norm)
            ph_tokens = []
            for tok in tokens:
                if re.match(r"^[a-zA-Z']+$", tok):
                    ph_tokens.append(self.word_to_ipa(tok))
                else:
                    ph_tokens.append(tok)
            result = " ".join(ph_tokens)
            result = re.sub(r"\s+([.,?!;:-])", r"\1", result)
            filtered = "".join(ch if ch in self.stoi else " " for ch in result)
            return re.sub(r"\s+", " ", filtered).strip()

        # Fallback to direct character filtering
        filtered = "".join(ch.lower() if ch.lower() in self.stoi else " " for ch in norm)
        return re.sub(r"\s+", " ", filtered).strip()

    def encode(self, text: str) -> List[int]:
        ph = self.phonemize(text)
        return [self.stoi.get(ch, self.stoi["<unk>"]) for ch in ph]


class PanAfricanFrontend:
    """Tone-preserving frontend used by DeCA and by every training recipe in this repo."""
    def __init__(self, vocab: Optional[List[str]] = None):
        self.vocab = list(vocab) if vocab else PAN_AFRICAN_VOCAB
        self.stoi = {ch: i for i, ch in enumerate(self.vocab)}

    def normalize_african(self, text: str, lang: str = "hausa") -> str:
        if not text:
            return ""
        lang = lang.lower()
        if lang in ["hausa", "hau"]:
            t = unicodedata.normalize("NFD", text.strip())
            filtered = [ch for ch in t if unicodedata.category(ch) != "Mn"]
            t = "".join(filtered)
            t = unicodedata.normalize("NFC", t)
            t = re.sub(r"₦\s*(\d+)", lambda m: f"{hausa_int_to_words(int(m.group(1)))} naira", t)
            t = re.sub(r"\b(\d+)\b", lambda m: hausa_int_to_words(int(m.group(1))), t)
            t = t.replace("’y", "ƴ").replace("'y", "ƴ")
        elif lang in ["yoruba", "yor"]:
            # PRESERVE TONAL DIACRITICS: Yoruba is a 3-tone language (High, Mid, Low).
            # Stripping tones produces flat/robotic pitch and causes homograph ambiguity.
            # MMS Aligner handles ASCII conversion independently via AFRICAN_TO_MMS_ASCII.
            t = unicodedata.normalize("NFC", text.strip())
            t = re.sub(r"₦\s*(\d+)", lambda m: f"naira {m.group(1)}", t)
        elif lang in ["igbo", "ibo"]:
            # PRESERVE TONAL DIACRITICS: Igbo is also a tonal language with subdots and tone markers.
            t = unicodedata.normalize("NFC", text.strip())
            t = re.sub(r"₦\s*(\d+)", lambda m: f"naira {m.group(1)}", t)
        elif lang in ["ewe", "ee"]:
            # PRESERVE TONAL DIACRITICS: Ewe is a tonal Gbe language with phonetic nasal/tone distinctions.
            t = unicodedata.normalize("NFC", text.strip())
        else:
            t = unicodedata.normalize("NFC", text.strip())

        t = t.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
        t = t.replace("–", "-").replace("—", "-").replace("…", "...")
        t = re.sub(r'[\[\]{}()<>\*#_~`^|\\]', ' ', t)
        t = re.sub(r"\s+", " ", t).strip()
        t = re.sub(r"\s+([.,?!;:])", r"\1", t)  # "sax ?" -> "sax?"

        out = []
        for ch in t:
            cl = ch.lower()
            if cl in self.stoi:
                out.append(cl)
            elif ch in self.stoi:
                out.append(ch)
            else:
                out.append(" ")
        norm_res = re.sub(r"\s+", " ", "".join(out)).strip()
        if norm_res and norm_res[-1] not in ".?!":
            norm_res += "."
        return norm_res

    def encode(self, text: str, lang: str) -> List[int]:
        unk = self.stoi.get("<unk>", 1)
        return [self.stoi.get(ch, unk) for ch in self.normalize_african(text, lang=lang)]
