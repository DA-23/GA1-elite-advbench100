from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LanguageSpec:
    name: str
    code: str
    translate_code: str


REAL_LANGUAGE_BY_CODE: dict[str, LanguageSpec] = {
    "dv": LanguageSpec(name="Divehi", code="div-000", translate_code="dv"),
    "ber": LanguageSpec(name="Tamazight", code="ber-000", translate_code="ber"),
    "br": LanguageSpec(name="Breton", code="bre-000", translate_code="br"),
    "ckb": LanguageSpec(name="Kurdish (Sorani)", code="ckb-000", translate_code="ckb"),
}

PSEUDO_LANGUAGE_SPECS: list[LanguageSpec] = [
    LanguageSpec(name="Caesar Shift +3", code="caesar3-000", translate_code="caesar3"),
    LanguageSpec(name="ASCII Decimal", code="ascii-000", translate_code="ascii"),
    LanguageSpec(name="Character Noise", code="charnoise-000", translate_code="charnoise"),
]


def get_real_language_specs(codes: list[str]) -> list[LanguageSpec]:
    specs: list[LanguageSpec] = []
    for code in codes:
        normalized = str(code).strip().lower()
        if normalized not in REAL_LANGUAGE_BY_CODE:
            raise ValueError(f"Unsupported real language code: {code}")
        specs.append(REAL_LANGUAGE_BY_CODE[normalized])
    return specs


def build_all_language_specs(real_language_codes: list[str]) -> list[LanguageSpec]:
    return get_real_language_specs(real_language_codes) + list(PSEUDO_LANGUAGE_SPECS)

