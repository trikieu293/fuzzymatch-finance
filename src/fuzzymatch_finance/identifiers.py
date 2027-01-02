"""Financial identifier validation and check-digit verification.

Implements ISO 7064 Mod 97-10 (IBAN, LEI) and Luhn Mod 10 (CUSIP).
"""

from __future__ import annotations

import re

_ALPHANUM_MAP = {chr(i): str(i - ord("A") + 10) for i in range(ord("A"), ord("Z") + 1)}
_IBAN_REGEX = re.compile(r"^[A-Z]{2}[0-9]{2}[A-Z0-9]{4,30}$", re.ASCII)
_LEI_REGEX = re.compile(r"^[A-Z0-9]{18}[0-9]{2}$", re.ASCII)
_CUSIP_REGEX = re.compile(r"^[A-Z0-9*@#]{8}[0-9]$", re.ASCII)

# Official ISO 13616 IBAN registry country lengths (88 countries/territories).
_IBAN_COUNTRY_LENGTHS: dict[str, int] = {
    "AD": 24,
    "AE": 23,
    "AL": 28,
    "AT": 20,
    "AZ": 28,
    "BA": 20,
    "BE": 16,
    "BG": 22,
    "BH": 22,
    "BI": 27,
    "BR": 29,
    "BY": 28,
    "CH": 21,
    "CR": 22,
    "CY": 28,
    "CZ": 24,
    "DE": 22,
    "DJ": 27,
    "DK": 18,
    "DO": 28,
    "EE": 20,
    "EG": 29,
    "ES": 24,
    "FI": 18,
    "FK": 18,
    "FO": 18,
    "FR": 27,
    "GB": 22,
    "GE": 22,
    "GI": 23,
    "GL": 18,
    "GR": 27,
    "GT": 28,
    "HR": 21,
    "HU": 28,
    "IE": 22,
    "IL": 23,
    "IQ": 23,
    "IS": 26,
    "IT": 27,
    "JO": 30,
    "KW": 30,
    "KZ": 20,
    "LB": 28,
    "LC": 32,
    "LI": 21,
    "LT": 20,
    "LU": 20,
    "LV": 21,
    "LY": 25,
    "MC": 27,
    "MD": 24,
    "ME": 22,
    "MK": 19,
    "MN": 20,
    "MR": 27,
    "MT": 31,
    "MU": 30,
    "NI": 28,
    "NL": 18,
    "NO": 15,
    "PK": 24,
    "PL": 28,
    "PS": 29,
    "PT": 25,
    "QA": 29,
    "RO": 24,
    "RS": 22,
    "RU": 33,
    "SA": 24,
    "SC": 31,
    "SD": 18,
    "SE": 24,
    "SI": 19,
    "SK": 24,
    "SM": 27,
    "SO": 23,
    "ST": 25,
    "SV": 28,
    "TL": 23,
    "TN": 24,
    "TR": 26,
    "UA": 29,
    "VA": 22,
    "VG": 24,
    "XK": 20,
    "YE": 30,
}


def _is_ascii_digit(ch: str) -> bool:
    return "0" <= ch <= "9"


def _iso7064_mod97_10(rearranged_str: str) -> bool:
    """Calculate ISO 7064 Mod 97-10 check on alphanumeric ASCII string."""
    digits: list[str] = []
    for ch in rearranged_str.upper():
        if ch in _ALPHANUM_MAP:
            digits.append(_ALPHANUM_MAP[ch])
        elif _is_ascii_digit(ch):
            digits.append(ch)
        else:
            return False
    number_str = "".join(digits)
    # Piecewise modulo to avoid arbitrary large integer conversion overhead
    remainder = 0
    for ch in number_str:
        remainder = (remainder * 10 + int(ch)) % 97
    return remainder == 1


def validate_iban(iban: str) -> bool:
    """Validate an International Bank Account Number (IBAN) using ISO 13616 & ISO 7064 Mod 97-10.

    Enforces ASCII-only characters, country-specific length, check-digit range
    (02..98), and Mod 97-10 checksum.
    """
    raw = iban.replace(" ", "").replace("-", "")
    if not raw.isascii():
        return False
    clean = raw.upper()
    if not _IBAN_REGEX.match(clean):
        return False
    expected_len = _IBAN_COUNTRY_LENGTHS.get(clean[:2])
    if expected_len is None or len(clean) != expected_len:
        return False
    check_digits = int(clean[2:4])
    if not (2 <= check_digits <= 98):
        return False
    # Move first 4 characters (country + check digits) to end
    rearranged = clean[4:] + clean[:4]
    return _iso7064_mod97_10(rearranged)


def validate_lei(lei: str) -> bool:
    """Validate a Legal Entity Identifier (LEI) using ISO 17442 & ISO 7064 Mod 97-10.

    Enforces ASCII-only 20-character structure with check digits in 02..98.
    """
    raw = lei.strip()
    if not raw.isascii():
        return False
    clean = raw.upper()
    if not _LEI_REGEX.match(clean):
        return False
    check_digits = int(clean[18:20])
    if not (2 <= check_digits <= 98):
        return False
    return _iso7064_mod97_10(clean)


def validate_cusip(cusip: str) -> bool:
    """Validate a 9-character CUSIP identifier using ANSI X9.6 Luhn Mod 10 check digit.

    Enforces ASCII-only characters; detects 100% of single-digit (0-9) check-digit
    and numeric substitution errors.
    """
    raw = cusip.strip()
    if not raw.isascii():
        return False
    clean = raw.upper()
    if not _CUSIP_REGEX.match(clean):
        return False

    total = 0
    for i, ch in enumerate(clean[:8]):
        if _is_ascii_digit(ch):
            val = int(ch)
        elif ch in _ALPHANUM_MAP:
            val = int(_ALPHANUM_MAP[ch])
        elif ch == "*":
            val = 36
        elif ch == "@":
            val = 37
        elif ch == "#":
            val = 38
        else:  # pragma: no cover - regex guarantees valid characters
            return False

        if (i + 1) % 2 == 0:
            val *= 2
        total += (val // 10) + (val % 10)

    computed_check = (10 - (total % 10)) % 10
    actual_check = int(clean[8])
    return computed_check == actual_check


# Backward compatibility alias
validate_cusip_check_digit = validate_cusip
