"""
Preference-Aware Text Normalizer for ASR evaluation.

This normalizer extends the standard EnglishTextNormalizer from the
Open ASR Leaderboard to conditionally skip normalization steps based
on the active preference type. This ensures that WER evaluation tests
whether the model followed the preference instruction, rather than
hiding differences behind blanket normalization.

Skip logic per preference type:

  normalization (TN/ITN):
    - Skip number standardization (spoken->digit conversion)
    - Skip orphan symbol removal (if sub_category includes symbols)
    - Skip period removal (if sub_category includes website_links)
    - Commas are always removed (both digit commas and punctuation commas)

  disfluencies (keep):
    - Skip filler word removal (uh, um, etc.) so they are expected in output

  disfluencies (remove):
    - Apply all steps as normal (fillers stripped from both ref and hyp)

  case (lower_case / upper_case / proper_punctuated_capitalized_format):
    - Skip lowercasing so case differences are evaluated
    - For proper format, also preserve punctuation marks

  entities:
    - Standard normalization (WER directly captures entity correctness)
"""

import re
import sys
import os
import unicodedata
import importlib.util

# Load the open_asr_leaderboard normalizer via importlib to avoid naming
# conflict with this package (both are called "normalizer"). The required
# files (normalizer.py, english_abbreviations.py) are vendored alongside this
# module, so by default we load them from this directory. Set the
# OAL_NORMALIZER_DIR env var to point elsewhere if desired.
_OAL_NORMALIZER_DIR = os.environ.get(
    "OAL_NORMALIZER_DIR", os.path.dirname(os.path.abspath(__file__))
)


def _load_module_from_path(module_name, file_path):
    """Load a Python module from an absolute file path."""
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_abbrev_mod = _load_module_from_path(
    "oal_english_abbreviations",
    os.path.join(_OAL_NORMALIZER_DIR, "english_abbreviations.py"),
)
english_spelling_normalizer = _abbrev_mod.english_spelling_normalizer

# Temporarily inject the abbreviations module so the normalizer module can
# find it via its relative import  ``from .english_abbreviations import ...``
sys.modules["normalizer.english_abbreviations"] = _abbrev_mod
# Also ensure there's a top-level 'normalizer' package entry so the relative
# import resolves. We create a tiny namespace package pointing at the OAL dir.
if "normalizer" not in sys.modules or not hasattr(sys.modules.get("normalizer", None), "__path__"):
    import types
    _pkg = types.ModuleType("normalizer")
    _pkg.__path__ = [_OAL_NORMALIZER_DIR]
    _pkg.__package__ = "normalizer"
    sys.modules.setdefault("normalizer", _pkg)

_norm_mod = _load_module_from_path(
    "normalizer.normalizer",
    os.path.join(_OAL_NORMALIZER_DIR, "normalizer.py"),
)

EnglishNumberNormalizer = _norm_mod.EnglishNumberNormalizer
EnglishSpellingNormalizer = _norm_mod.EnglishSpellingNormalizer
EnglishTextNormalizer = _norm_mod.EnglishTextNormalizer
remove_symbols_and_diacritics = _norm_mod.remove_symbols_and_diacritics


class PreferenceAwareNormalizer:
    """
    A normalizer that selectively skips steps based on the active preference,
    so WER measures whether the model obeyed the preference instruction.

    Parameters
    ----------
    english_spelling_mapping : dict, optional
        British-to-American spelling map.  Defaults to the standard one from
        the Open ASR Leaderboard normalizer.
    """

    def __init__(self, english_spelling_mapping=None):
        if english_spelling_mapping is None:
            english_spelling_mapping = english_spelling_normalizer

        # All filler/hesitation words — used for both removal and merging
        self.ignore_patterns = r"\b(ah|eh|uh|um|umm|uhh|hmm|mm|mhm|mmm)\b"
        self.replacers = {
            # common contractions
            r"\bwon't\b": "will not",
            r"\bcan't\b": "can not",
            r"\blet's\b": "let us",
            r"\bain't\b": "aint",
            r"\by'all\b": "you all",
            r"\bwanna\b": "want to",
            r"\bgotta\b": "got to",
            r"\bgonna\b": "going to",
            r"\bi'ma\b": "i am going to",
            r"\bimma\b": "i am going to",
            r"\bwoulda\b": "would have",
            r"\bcoulda\b": "could have",
            r"\bshoulda\b": "should have",
            r"\bma'am\b": "madam",
            # contractions in titles/prefixes
            r"\bmr\b": "mister ",
            r"\bmrs\b": "missus ",
            r"\bst\b": "saint ",
            r"\bdr\b": "doctor ",
            r"\bprof\b": "professor ",
            r"\bcapt\b": "captain ",
            r"\bgov\b": "governor ",
            r"\bald\b": "alderman ",
            r"\bgen\b": "general ",
            r"\bsen\b": "senator ",
            r"\brep\b": "representative ",
            r"\bpres\b": "president ",
            r"\brev\b": "reverend ",
            r"\bhon\b": "honorable ",
            r"\basst\b": "assistant ",
            r"\bassoc\b": "associate ",
            r"\blt\b": "lieutenant ",
            r"\bcol\b": "colonel ",
            r"\bjr\b": "junior ",
            r"\bsr\b": "senior ",
            r"\besq\b": "esquire ",
            # prefect tenses
            r"'d been\b": " had been",
            r"'s been\b": " has been",
            r"'d gone\b": " had gone",
            r"'s gone\b": " has gone",
            r"'d done\b": " had done",
            r"'s got\b": " has got",
            # general contractions
            r"n't\b": " not",
            r"'re\b": " are",
            r"'s\b": " is",
            r"'d\b": " would",
            r"'ll\b": " will",
            r"'t\b": " not",
            r"'ve\b": " have",
            r"'m\b": " am",
        }
        self.standardize_numbers = EnglishNumberNormalizer()
        self.standardize_spellings = EnglishSpellingNormalizer(english_spelling_mapping)

    # ------------------------------------------------------------------
    # Internal helpers to compute skip flags
    # ------------------------------------------------------------------
    def _compute_skip_flags(self, preference_type, sub_category, direction, target_case):
        """Return a dict of boolean flags indicating which steps to skip."""
        sub_category = set(sub_category or [])

        flags = {
            "skip_lowercase": False,
            "skip_filler_removal": False,
            "skip_period_removal": False,
            "skip_symbol_cleanup": False,  # remove_symbols_and_diacritics
            "skip_number_standardization": False,
            "skip_orphan_symbol_removal": False,
            "preserve_punctuation": False,  # for proper case: keep .,?! etc.
        }

        if preference_type == "normalization":
            # For both TN and ITN: skip number standardization so that
            # spoken-form or written-form numbers are compared as-is.
            flags["skip_number_standardization"] = True

            if "symbols" in sub_category:
                flags["skip_orphan_symbol_removal"] = True

            if "website_links" in sub_category:
                flags["skip_period_removal"] = True
                # Also skip orphan symbol removal — it strips "." before
                # non-digits, which would destroy URLs like www.google.com
                flags["skip_orphan_symbol_removal"] = True

        elif preference_type == "disfluencies":
            if direction == "keep":
                # Keep fillers so they appear in both ref and hyp
                flags["skip_filler_removal"] = True
            # direction == "remove": apply all steps as normal

        elif preference_type == "case":
            # Always skip lowercasing for case preference
            flags["skip_lowercase"] = True

            if target_case == "proper_punctuated_capitalized_format":
                flags["preserve_punctuation"] = True
                flags["skip_period_removal"] = True
                # Orphan-symbol removal strips "." before non-digits,
                # destroying sentence-final periods.
                flags["skip_orphan_symbol_removal"] = True

            if target_case == "upper_case":
                flags["preserve_punctuation"] = True
                flags["skip_period_removal"] = True
                flags["skip_orphan_symbol_removal"] = True

        # entities: standard normalization (no skips)

        return flags

    # ------------------------------------------------------------------
    # Acronym normalisation helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _collapse_dotted_acronyms(s):
        """Collapse dotted acronyms: 'u.s.a.' -> 'usa', 't.v.' -> 'tv'.

        Matches two or more single-letter-dot sequences at a word boundary.
        """
        return re.sub(
            r"(?<!\w)((?:[a-zA-Z]\.){2,})",
            lambda m: m.group().replace(".", ""),
            s,
        )

    @staticmethod
    def _collapse_spaced_acronyms(s):
        """Collapse spaced single-letter sequences: 't v' -> 'tv', 'b b c' -> 'bbc'.

        Skips lowercase 'a' and 'i' as sequence starters since they are
        almost always the article / pronoun rather than part of an acronym
        (e.g. 'a t v' -> 'a tv', 'i i went' stays as 'i i went').
        """
        tokens = s.split()
        result = []
        i = 0
        while i < len(tokens):
            tok = tokens[i]
            # Start a potential acronym run if the token is a single letter
            # (skip lowercase 'a'/'i' as starters)
            if len(tok) == 1 and tok.isalpha() and tok not in ("a", "i"):
                j = i + 1
                while j < len(tokens) and len(tokens[j]) == 1 and tokens[j].isalpha():
                    j += 1
                if j - i >= 2:
                    result.append("".join(tokens[i:j]))
                    i = j
                    continue
            result.append(tok)
            i += 1
        return " ".join(result)

    # ------------------------------------------------------------------
    # Main normalisation pipeline
    # ------------------------------------------------------------------
    def __call__(
        self,
        s,
        preference_type="",
        sub_category=None,
        direction="",
        target_case="",
    ):
        """
        Normalize text ``s``, conditionally skipping steps that correspond
        to the active preference.

        Parameters
        ----------
        s : str
            Input text to normalize.
        preference_type : str
            One of "normalization", "disfluencies", "case", "entities", or "".
        sub_category : list[str] or None
            Sub-categories such as ["numbers", "symbols", "website_links"],
            ["repetitions", "filler_words"], ["lower_case"], etc.
        direction : str
            "tn" or "itn" for normalization; "keep" or "remove" for disfluencies.
        target_case : str
            "lower_case", "upper_case", or "proper_punctuated_capitalized_format".

        Returns
        -------
        str
            Normalized text.
        """
        flags = self._compute_skip_flags(preference_type, sub_category, direction, target_case)

        # Step 1: Lowercase
        if not flags["skip_lowercase"]:
            s = s.lower()

        # Step 2: Remove words between brackets  <...> or [...]
        s = re.sub(r"[<\[][^>\]]*[>\]]", "", s)

        # Step 3: Remove words between parentheses (...)
        s = re.sub(r"\(([^)]+?)\)", "", s)

        # Step 4: Remove or merge filler words
        if not flags["skip_filler_removal"]:
            s = re.sub(self.ignore_patterns, "", s)
        else:
            # Merge all filler variants to canonical "um" so that
            # 'uh', 'ah', 'umm', etc. in ref and pred compare equally.
            s = re.sub(self.ignore_patterns, "um", s)

        # Step 5: Standardize apostrophes (space before ')
        s = re.sub(r"\s+'", "'", s)

        # Step 6: Expand contractions
        for pattern, replacement in self.replacers.items():
            s = re.sub(pattern, replacement, s)

        # Step 7: Remove commas between digits  (1,000 -> 1000)
        s = re.sub(r"(\d),(\d)", r"\1\2", s)

        # Step 7.5: Collapse dotted acronyms before period removal
        # (e.g. 'u.s.a.' -> 'usa', 't.v.' -> 'tv')
        s = self._collapse_dotted_acronyms(s)

        # Step 8: Remove periods not followed by numbers
        if not flags["skip_period_removal"]:
            s = re.sub(r"\.([^0-9]|$)", r" \1", s)

        # Step 9: Remove symbols and diacritics
        # Build the keep set dynamically based on which steps are skipped.
        keep_chars = ".%$¢€£"
        if flags["preserve_punctuation"]:
            # Keep common punctuation for proper-case evaluation
            keep_chars += "?!',\":;-"
        s = remove_symbols_and_diacritics(s, keep=keep_chars)

        # Step 10: Standardize numbers (spoken form -> digits)
        if not flags["skip_number_standardization"]:
            s = self.standardize_numbers(s)

        # Step 11: Standardize spellings (British -> American)
        s = self.standardize_spellings(s)

        # Step 12: Remove orphan prefix/suffix symbols not adjacent to numbers
        if not flags["skip_orphan_symbol_removal"]:
            s = re.sub(r"[.$¢€£]([^0-9])", r" \1", s)
            s = re.sub(r"([^0-9])%", r"\1 ", s)

        # Step 13: Collapse whitespace
        s = re.sub(r"\s+", " ", s)

        # Step 14: Collapse spaced single-letter acronyms
        # (e.g. 't v' -> 'tv', 'e u' -> 'eu', 'b b c' -> 'bbc')
        s = self._collapse_spaced_acronyms(s)

        return s.strip()

    # ------------------------------------------------------------------
    # Convenience: normalize using fields from a manifest entry dict
    # ------------------------------------------------------------------
    def normalize_entry(self, text, entry):
        """
        Normalize ``text`` using preference metadata from a manifest ``entry``.

        The entry dict is expected to have keys: preference_type, sub_category,
        and optionally direction (for normalization/disfluencies) and
        target_case (for case).
        """
        preference_type = entry.get("preference_type", "")
        sub_category = entry.get("sub_category", None)
        direction = entry.get("direction", "")
        target_case = entry.get("target_case", "")

        return self(
            text,
            preference_type=preference_type,
            sub_category=sub_category,
            direction=direction,
            target_case=target_case,
        )
