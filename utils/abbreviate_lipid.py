"""
abbreviate_lipid.py

Converts Metabolon full lipid names to LIPID MAPS shorthand notation.
Follows Liebisch et al. 2020 (J. Lipid Res.) standard.

Abbreviation rules by class:
  Glycerophospholipids (GP):
    - Diacyl:         PC 16:0/18:1
    - Lyso sn-1:      LPC 16:0/0:0
    - Lyso sn-2:      LPC 0:0/16:0
    - Plasmalogen:    PC P-16:0/18:1
    - Ether (alkyl):  PC O-16:0/18:1

  Glycerolipids (GL):
    - Diacylglycerol: DG 16:0/18:1
    - Monoacylglycerol: MG 18:1

  Sphingolipids (SP):
    - Sphingomyelin:          SM d18:1/16:0   (first listed species)
    - Ceramide:               Cer d18:1/16:0
    - Dihydroceramide/SM:     dhSM / dhCer
    - Hexosylceramide:        HexCer d18:1/16:0
    - Dihexosylceramide:      Hex2Cer d18:1/16:0
    - Glycosyl ceramide:      GlcCer / GalCer (use HexCer if ambiguous)
    - N-acyl sphingosine:     Cer d18:1/16:0
    - N-acyl sphinganine:     dhCer d18:0/16:0
    - N-acyl sphingadienine:  Cer d18:2/16:0
    - Lactosyl sphingosine:   Hex2Cer d18:1/16:0
    - Glycosyl-N-acyl-sphingosine: HexCer d18:1/16:0
    - Sphingoid bases:        keep as-is (sphingosine, sphinganine, etc.)

  Non-lipid / unrecognised:  return cleaned name
"""

import re

# ---------------------------------------------------------------------------
# Fatty acid name → carbon:double_bond (LIPID MAPS shorthand)
# ---------------------------------------------------------------------------
_FA_MAP = {
    "myristoyl":          "14:0",
    "myristoleoyl":       "14:1",
    "pentadecanoyl":      "15:0",
    "palmitoyl":          "16:0",
    "palmitoleoyl":       "16:1",
    "margaroyl":          "17:0",
    "stearoyl":           "18:0",
    "oleoyl":             "18:1",
    "linoleoyl":          "18:2",
    "linolenoyl":         "18:3",
    "stearidoyl":         "18:4",
    "nonadecanoyl":       "19:0",
    "arachidoyl":         "20:0",
    "eicosenoyl":         "20:1",
    "eicosadienoyl":      "20:2",
    "eicosatrienoyl":     "20:3",
    "dihomo-linolenoyl":  "20:3",
    "meadoyl":            "20:3",   # Mead acid (n-9)
    "arachidonoyl":       "20:4",
    "eicosapentaenoyl":   "20:5",
    "heneicosanoyl":      "21:0",
    "behenoyl":           "22:0",
    "docosadienoyl":      "22:2",
    "adrenoyl":           "22:4",
    "docosapentaenoyl":   "22:5",
    "docosahexaenoyl":    "22:6",
    "lignoceroyl":        "24:0",
    "nervonoyl":          "24:1",
    "cerotoyl":           "26:0",
    "ximenoyl":           "26:1",
}

# Glycerophospholipid headgroup suffix → class abbreviation
_GP_CLASS = {
    "GPC": "PC", "GPE": "PE", "GPI": "PI",
    "GPS": "PS", "GPG": "PG", "GPA": "PA",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _clean(name: str) -> str:
    """Strip Metabolon noise: trailing *, (1)/(2) isomer tags, extra spaces."""
    name = str(name).strip()
    name = re.sub(r"\s*\[\d+\]\s*$", "", name)    # trailing [1], [2]
    name = re.sub(r"\s*\(\d+\)\s*$", "", name)    # trailing (1), (2)
    name = re.sub(r"\*+$",           "", name)    # trailing **
    name = re.sub(r"\s{2,}",         " ", name)   # collapse spaces
    return name.strip()


def _gp_class(name: str):
    """Return (lipid_class, is_found) for glycerophospholipid headgroup."""
    for suffix, abbr in _GP_CLASS.items():
        if suffix in name:
            return abbr
    return None


def _first_shorthand(name: str):
    """Extract LIPID MAPS shorthand from last parenthetical group.
    Handles nested parens like (OH)/(2OH). Takes first isomer.
    """
    pattern = r'\(\s*([POdtme]?-?\d+:\d+(?:\(\w+\))?(?:/(?:[POdtme]?-?)?\d+:\d+(?:\(\w+\))?)*)\s*[,*)]'
    matches = list(re.finditer(pattern, name))
    if not matches:
        pattern2 = r'\(\s*([dtm]\d+:\d+(?:\(\w+\))?(?:/\d+:\d+(?:\(\w+\))?)*)\s*[,)]'
        matches = list(re.finditer(pattern2, name))
    if not matches:
        return None
    inner = matches[-1].group(1).strip()
    inner = inner.split(',')[0].strip()
    inner = re.sub(r'\s*n-?\d+(\s+or\s+n-?\d+)?', '', inner).strip()
    return inner.rstrip('*; ').strip() or None


def _fa_codes_from_name(name: str) -> list[str]:
    """
    Extract fatty acid chain codes from long-form name using _FA_MAP.
    Returns codes in order of appearance.
    """
    lc = name.lower()
    hits = []
    for fa_name, fa_code in _FA_MAP.items():
        idx = lc.find(fa_name)
        if idx != -1:
            hits.append((idx, fa_code))
    hits.sort()
    return [h[1] for h in hits]


# ---------------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------------

def abbreviate_lipid(name: str) -> str:
    """
    Convert Metabolon full lipid name to LIPID MAPS shorthand.

    Examples
    --------
    "1-palmitoyl-2-oleoyl-GPC (16:0/18:1)"        → "PC 16:0/18:1"
    "1-(1-enyl-palmitoyl)-2-arachidonoyl-GPC (P-16:0/20:4)*" → "PC P-16:0/20:4"
    "2-palmitoyl-GPC (16:0)*"                      → "LPC 0:0/16:0"
    "1-myristoyl-GPC (14:0)"                       → "LPC 14:0/0:0"
    "1-palmityl-GPC (O-16:0)"                      → "LPC O-16:0"
    "palmitoyl-arachidonoyl-glycerol (16:0/20:4)"  → "DG 16:0/20:4"
    "1-oleoylglycerol (18:1)"                      → "MG 18:1"
    "sphingomyelin (d18:1/16:0, d17:1/18:0)*"     → "SM d18:1/16:0"
    "ceramide (d18:1/16:0)*"                       → "Cer d18:1/16:0"
    "myristoyl dihydrosphingomyelin (d18:0/14:0)*" → "dhSM d18:0/14:0"
    "N-palmitoyl-sphingosine (d18:1/16:0)"         → "Cer d18:1/16:0"
    "N-stearoyl-sphinganine (d18:0/18:0)*"         → "dhCer d18:0/18:0"
    "N-palmitoyl-sphingadienine (d18:2/16:0)*"     → "Cer d18:2/16:0"
    "lactosyl-N-palmitoyl-sphingosine (d18:1/16:0)*" → "Hex2Cer d18:1/16:0"
    "glycosyl-N-palmitoyl-sphingosine (d18:1/16:0)" → "HexCer d18:1/16:0"
    "glycosyl ceramide (d18:1/16:0)*"              → "HexCer d18:1/16:0"
    "phosphatidylcholine (16:0/18:1)*"             → "PC 16:0/18:1"
    "phosphatidylethanolamine (P-18:1/20:4)*"      → "PE P-18:1/20:4"
    "1-palmitoyl-2-(hydroxylinoleoyl)-GPC (16:0/18:2(OH))*" → "PC 16:0/18:2(OH)"
    "N-methylhydroxyproline**"                     → "N-methylhydroxyproline"
    """
    cleaned = _clean(name)
    lc      = cleaned.lower()
    sh      = _first_shorthand(cleaned)   # shorthand from parentheses if present

    # -----------------------------------------------------------------------
    # 1. Sphingolipids — check before GP to avoid false headgroup matches
    # -----------------------------------------------------------------------

    # 1a. Sphingomyelin variants
    if "sphingomyelin" in lc or "dihydrosphingomyelin" in lc:
        prefix = "dhSM" if "dihydrosphingomyelin" in lc else "SM"
        # Named SM e.g. "palmitoyl sphingomyelin (d18:1/16:0)"
        # or generic "sphingomyelin (d18:1/16:0, d17:1/18:0)*"
        if sh:
            return f"{prefix} {sh}"
        # Fallback via FA name prefix e.g. "stearoyl sphingomyelin"
        fas = _fa_codes_from_name(cleaned)
        if fas:
            return f"{prefix} d18:1/{fas[0]}"
        return prefix

    # 1b. Ceramide + glycosyl/lactosyl variants
    if "lactosyl" in lc:
        # lactosyl-N-acyl-sphingosine = Hex2Cer
        if sh:
            return f"Hex2Cer {sh}"
        return "Hex2Cer"

    if "glycosyl" in lc and ("sphingosine" in lc or "ceramide" in lc or "sphingadienine" in lc):
        if sh:
            return f"HexCer {sh}"
        return "HexCer"

    if "palmitoyl-sphingosine-phosphoethanolamine" in lc:
        # Special: ceramide-phosphoethanolamine
        if sh:
            return f"CerPE {sh}"
        return "CerPE"

    # 1c. N-acyl sphingoid bases → Ceramide
    if re.search(r"\bn-\w+oyl-sphing", lc):
        if "sphinganine" in lc:
            prefix = "dhCer"
        elif "sphingadienine" in lc:
            prefix = "Cer"    # d18:2 base
        elif "phytosphingosine" in lc:
            prefix = "PhytoCer"
        else:
            prefix = "Cer"
        if sh:
            return f"{prefix} {sh}"
        fas = _fa_codes_from_name(cleaned)
        if fas:
            return f"{prefix} d18:1/{fas[0]}"
        return prefix

    # 1d. Plain ceramide
    if re.match(r"ceramide\s*\(", cleaned, re.I):
        if sh:
            return f"Cer {sh}"
        return "Cer"

    # 1e. Dihydroceramide (standalone)
    if "dihydroceramide" in lc:
        if sh:
            return f"dhCer {sh}"
        return "dhCer"

    # -----------------------------------------------------------------------
    # 2. Glycerophospholipids (GP)
    # -----------------------------------------------------------------------
    gp = _gp_class(cleaned)
    if gp:
        # --- 2a. Named phosphatidylcholine/ethanolamine (no GP suffix) -----
        if re.match(r"phosphatidyl", lc):
            if sh:
                return f"{gp} {sh}"
            return gp

        # --- 2b. Shorthand present in parentheses — ground truth -----------
        if sh:
            # Plasmalogen
            if sh.startswith("P-"):
                is_lyso = "/" not in sh
                if is_lyso:
                    return f"L{gp} {sh}/0:0"
                return f"{gp} {sh}"

            # Ether (O-)
            if sh.startswith("O-"):
                is_lyso = "/" not in sh
                prefix = "L" if is_lyso else ""
                return f"{prefix}{gp} {sh}"

            # Regular diacyl / lyso
            chains = sh.split("/")
            is_lyso = len(chains) == 1

            if is_lyso and re.match(r"2-\w+oyl", cleaned):
                return f"L{gp} 0:0/{sh}"
            if is_lyso:
                return f"L{gp} {sh}/0:0"
            return f"{gp} {sh}"

        # --- 2c. No shorthand — build from long-form name ------------------
        # Plasmalogen long-form: "1-(1-enyl-palmitoyl)-..."
        if "1-enyl" in lc or "plasmenyl" in lc:
            fas = _fa_codes_from_name(cleaned)
            if len(fas) >= 2:
                return f"{gp} P-{fas[0]}/{fas[1]}"
            elif len(fas) == 1:
                return f"L{gp} P-{fas[0]}/0:0"
            return f"{gp} P-?"

        # Ether long-form: "1-palmityl-GPC" (palmityl not palmitoyl)
        if re.search(r"1-\w+yl", lc) and not re.search(r"1-\w+oyl", lc):
            fas = _fa_codes_from_name(cleaned)
            if len(fas) == 1:
                return f"L{gp} O-{fas[0]}"
            if len(fas) >= 2:
                return f"{gp} O-{fas[0]}/{fas[1]}"

        # Regular diacyl / lyso from FA names
        fas = _fa_codes_from_name(cleaned)
        if fas:
            if len(fas) == 1:
                if re.match(r"2-", cleaned):
                    return f"L{gp} 0:0/{fas[0]}"
                return f"L{gp} {fas[0]}/0:0"
            return f"{gp} {fas[0]}/{fas[1]}"

        return gp

    # -----------------------------------------------------------------------
    # 3. Named phosphatidylcholine/ethanolamine without GP suffix
    # -----------------------------------------------------------------------
    if re.match(r"phosphatidylcholine", lc):
        if sh:
            return f"PC {sh}"
        return "PC"
    if re.match(r"phosphatidylethanolamine", lc):
        if sh:
            return f"PE {sh}"
        return "PE"

    # -----------------------------------------------------------------------
    # 4. Glycerolipids (GL): diacylglycerol, monoacylglycerol
    # -----------------------------------------------------------------------
    if "glycerol" in lc and not any(x in lc for x in ["glycerophospho", "galactosyl", "glucosyl"]):
        if "monoacyl" in lc or re.match(r"1-\w+glycerol|2-\w+glycerol", lc):
            if sh:
                return f"MG {sh}"
            fas = _fa_codes_from_name(cleaned)
            return f"MG {fas[0]}" if fas else "MG"

        # diacylglycerol
        if sh:
            return f"DG {sh}"
        fas = _fa_codes_from_name(cleaned)
        if len(fas) >= 2:
            return f"DG {fas[0]}/{fas[1]}"
        return "DG"

    # -----------------------------------------------------------------------
    # 5. Galactosylglycerol / digalactosylglycerol (plant-type GL)
    # -----------------------------------------------------------------------
    if "galactosylglycerol" in lc or "digalactosylglycerol" in lc:
        prefix = "DGDG" if "digalactosyl" in lc else "MGDG"
        if sh:
            return f"{prefix} {sh}"
        fas = _fa_codes_from_name(cleaned)
        if fas:
            return f"{prefix} {'/'.join(fas[:2])}"
        return prefix

    # -----------------------------------------------------------------------
    # 6. Non-lipid / unrecognised → return cleaned name
    # -----------------------------------------------------------------------
    return cleaned


# ---------------------------------------------------------------------------
# Batch helper
# ---------------------------------------------------------------------------

def abbreviate_lipid_series(series) -> "pd.Series":
    """Apply abbreviate_lipid to a pandas Series."""
    return series.apply(abbreviate_lipid)


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    test_cases = [
        # Diacyl GP
        ("1-palmitoyl-2-oleoyl-GPC (16:0/18:1)",             "PC 16:0/18:1"),
        ("1-stearoyl-2-arachidonoyl-GPC (18:0/20:4)",        "PC 18:0/20:4"),
        ("1-oleoyl-2-docosahexaenoyl-GPE (18:1/22:6)*",      "PE 18:1/22:6"),
        ("1-palmitoyl-2-arachidonoyl-GPI (16:0/20:4)*",      "PI 16:0/20:4"),
        ("1-stearoyl-2-oleoyl-GPS (18:0/18:1)",              "PS 18:0/18:1"),
        # Lyso sn-1
        ("1-myristoyl-GPC (14:0)",                           "LPC 14:0/0:0"),
        ("1-oleoyl-GPE (18:1)",                              "LPE 18:1/0:0"),
        ("1-palmitoyl-GPI (16:0)",                           "LPI 16:0/0:0"),
        ("1-stearoyl-GPG (18:0)",                            "LPG 18:0/0:0"),
        # Lyso sn-2
        ("2-palmitoyl-GPC (16:0)*",                          "LPC 0:0/16:0"),
        ("2-oleoyl-GPC (18:1)*",                             "LPC 0:0/18:1"),
        ("2-arachidonoyl-GPC (20:4)*",                       "LPC 0:0/20:4"),
        # Plasmalogen
        ("1-(1-enyl-palmitoyl)-2-arachidonoyl-GPC (P-16:0/20:4)*", "PC P-16:0/20:4"),
        ("1-(1-enyl-stearoyl)-2-oleoyl-GPE (P-18:0/18:1)",  "PE P-18:0/18:1"),
        ("1-(1-enyl-palmitoyl)-GPC (P-16:0)*",              "LPC P-16:0/0:0"),
        ("1-(1-enyl-oleoyl)-GPC (P-18:1)*",                 "LPC P-18:1/0:0"),
        # Ether (O-)
        ("1-palmityl-GPC (O-16:0)",                          "LPC O-16:0"),
        ("1-stearyl-GPC (O-18:0)*",                          "LPC O-18:0"),
        ("1-palmityl-2-oleoyl-GPC (O-16:0/18:1)*",          "PC O-16:0/18:1"),
        ("1-stearyl-2-arachidonoyl-GPC (O-18:0/20:4)*",     "PC O-18:0/20:4"),
        # Named phospholipids (no GP suffix)
        ("phosphatidylcholine (16:0/18:1)*",                 "PC 16:0/18:1"),
        ("phosphatidylcholine (18:0/20:5, 16:0/22:5n6)*",   "PC 18:0/20:5"),
        ("phosphatidylethanolamine (P-18:1/20:4, P-16:0/22:5n3)*", "PE P-18:1/20:4"),
        # Glycerolipids
        ("palmitoyl-arachidonoyl-glycerol (16:0/20:4) [1]*", "DG 16:0/20:4"),
        ("oleoyl-oleoyl-glycerol (18:1/18:1) [1]*",          "DG 18:1/18:1"),
        ("1-oleoylglycerol (18:1)",                           "MG 18:1"),
        # Sphingomyelin
        ("sphingomyelin (d18:1/16:0, d17:1/18:0)*",          "SM d18:1/16:0"),
        ("sphingomyelin (d18:1/24:1, d18:2/24:0)*",          "SM d18:1/24:1"),
        ("myristoyl dihydrosphingomyelin (d18:0/14:0)*",     "dhSM d18:0/14:0"),
        ("palmitoyl sphingomyelin (d18:1/16:0)",             "SM d18:1/16:0"),
        ("stearoyl sphingomyelin (d18:1/18:0)",              "SM d18:1/18:0"),
        # Ceramide
        ("ceramide (d18:1/16:0, d16:1/18:0)*",              "Cer d18:1/16:0"),
        ("ceramide (d18:1/20:0, d16:1/22:0, d20:1/18:0)*",  "Cer d18:1/20:0"),
        # N-acyl sphingosines
        ("N-palmitoyl-sphingosine (d18:1/16:0)",             "Cer d18:1/16:0"),
        ("N-stearoyl-sphinganine (d18:0/18:0)*",             "dhCer d18:0/18:0"),
        ("N-palmitoyl-sphingadienine (d18:2/16:0)*",         "Cer d18:2/16:0"),
        # Glycosyl/lactosyl
        ("glycosyl ceramide (d18:1/20:0, d16:1/22:0)*",     "HexCer d18:1/20:0"),
        ("glycosyl-N-palmitoyl-sphingosine (d18:1/16:0)",   "HexCer d18:1/16:0"),
        ("lactosyl-N-palmitoyl-sphingosine (d18:1/16:0)*",  "Hex2Cer d18:1/16:0"),
        # Hydroxy chains
        ("1-palmitoyl-2-(hydroxylinoleoyl)-GPC (16:0/18:2(OH))*", "PC 16:0/18:2(OH)"),
        # Non-lipid → cleaned only
        ("N-methylhydroxyproline**",                          "N-methylhydroxyproline"),
        ("taurocholate",                                      "taurocholate"),
        ("12,13-DiHOME",                                      "12,13-DiHOME"),
    ]

    passed = failed = 0
    for name, expected in test_cases:
        result = abbreviate_lipid(name)
        ok = result == expected
        status = "PASS" if ok else "FAIL"
        if not ok:
            print(f"  {status}  {name!r}")
            print(f"         expected: {expected!r}")
            print(f"         got:      {result!r}")
            failed += 1
        else:
            passed += 1

    print(f"\n{'='*50}")
    print(f"Results: {passed} passed, {failed} failed out of {passed+failed} tests")
