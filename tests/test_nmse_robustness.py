"""Regression tests for experimental-CIF robustness, using NMSE 2D perovskite entries.

Covers: pymatgen fallback loader, per-atom occupancy, opt-in disorder cleaning,
halogen substituents kept in spacers, and the cationic-group DJ/RP rule.

The CIFs are not shipped with the repository. Point ``Q2D_NMSE_CIFS`` at a folder
with the NMSE files named ``<entry>.cif`` (downloaded from http://pdb.nmse-lab.ru);
tests are skipped when a file is missing.
"""

import os
from pathlib import Path

import numpy as np
import pytest

from q2D_Materials.analyzer import q2D_analyzer
from q2D_Materials.utils.molecules.hydrogen_cleanup import select_cif_atoms

NMSE_CIFS = Path(os.environ.get("Q2D_NMSE_CIFS", "/home/dotempo/Documents/q2D-Paper/pdb_nmse/cif"))


def _cif(entry: int) -> str:
    path = NMSE_CIFS / f"{entry}.cif"
    if not path.exists():
        pytest.skip(f"NMSE CIF {path} not available (set Q2D_NMSE_CIFS)")
    return str(path)


def _analyze(entry: int, clean: bool = False) -> q2D_analyzer:
    analyzer = q2D_analyzer(_cif(entry), clean_disorder=clean)
    analyzer.analyze()
    return analyzer


def _spacer_formulas(analyzer: q2D_analyzer) -> set:
    return {s.get_chemical_formula() for s in analyzer._get_spacers_internal()}


# --- loader -----------------------------------------------------------------

@pytest.mark.parametrize("entry", [590, 35])
def test_pymatgen_fallback_reads_nonstandard_spacegroup(entry):
    atoms, meta = select_cif_atoms(_cif(entry))
    assert meta["loader"] == "pymatgen"
    assert len(atoms) > 0
    occ = atoms.arrays["occupancy"]
    assert occ.shape == (len(atoms),)
    assert np.any(occ < 0.99)  # both entries are disordered
    assert "site_label" in atoms.arrays


def test_ase_loader_annotates_occupancy():
    atoms, meta = select_cif_atoms(_cif(695))
    assert meta["loader"] == "ase"
    occ = atoms.arrays["occupancy"]
    assert set(np.round(np.unique(occ), 2)) >= {0.25, 0.5, 1.0}


# --- disorder cleaning (opt-in) ----------------------------------------------

def test_cleaning_is_off_by_default():
    analyzer = _analyze(590, clean=False)
    assert analyzer._structure_cleanup["disorder_cleanup"] is None
    report = analyzer.get_classification_report()
    # Without cleaning, the NH3 disordered over two ring carbons still looks like a
    # diamine to the group rule, but charge balance (+1 per spacer) gets RP.
    assert report["group_verdict"] == "dj"
    assert report["type"] == "rp"
    assert report["rule_conflict"] is True


@pytest.mark.parametrize(
    "entry, expected_type",
    [(590, "rp"), (591, "rp"), (755, "dj"), (756, "dj"), (695, "dj"), (498, "dj"), (35, "rp")],
)
def test_cleaning_recovers_label(entry, expected_type):
    analyzer = _analyze(entry, clean=True)
    report = analyzer._structure_cleanup["disorder_cleanup"]
    assert report["n_partial_sites"] > 0
    assert analyzer.structure_type == expected_type


@pytest.mark.parametrize("entry", [755, 756])
def test_cleaning_recovers_pdma_molecule(entry):
    assert _spacer_formulas(_analyze(entry, clean=True)) == {"C8H14N2"}


# --- halogen substituents ----------------------------------------------------

@pytest.mark.parametrize("entry, formula", [(241, "C7H5F2N2"), (603, "C5H5BrN")])
def test_halogen_substituents_stay_in_spacer(entry, formula):
    assert formula in _spacer_formulas(_analyze(entry))


# --- DJ/RP rule: cationic groups ---------------------------------------------

def test_isothiouronium_dication_counts_two_groups():
    # NH3+–CH2CH2–S–C(NH2)2+ : the N–C–N unit is one group, the ammonium another.
    assert _analyze(69).structure_type == "dj"


@pytest.mark.parametrize("entry", [193, 241])
def test_single_delocalised_cation_is_rp(entry):
    # guanidinium (#193) and benzimidazolium (#241): one cationic N–C–N group.
    assert _analyze(entry).structure_type == "rp"


@pytest.mark.parametrize("entry, expected_type", [(1, "rp"), (40, "dj")])
def test_reference_rp_dj_unchanged(entry, expected_type):
    assert _analyze(entry).structure_type == expected_type


# --- DJ/RP rule: charge balance with the inorganic framework -----------------

@pytest.mark.parametrize(
    "entry, expected_type, q",
    [
        (1, "rp", 1.0),     # butylammonium
        (40, "dj", 2.0),    # 1,12-dodecanediammonium
        (687, "rp", 1.0),   # neutral benzothiadiazole N must not count as a cation
        (602, "rp", 1.0),   # nitrile N is not cationic
        (571, "dj", 2.0),   # biguanidinium dication (one N-C-N-C-N group)
        (157, "rp", 1.0),   # iodide split over two half-occupied sites counts once
        (189, "rp", 1.0),   # isolated 0.5-occupancy sites in a P1 file count as full atoms
    ],
)
def test_charge_balance_decides_rp_dj(entry, expected_type, q):
    report = _analyze(entry).get_classification_report()
    assert report["type"] == expected_type
    assert report["q"] == pytest.approx(q, abs=0.05)
    assert report["charge_inconsistent"] is False


def test_phosphonium_spacer_keeps_phosphorus():
    analyzer = _analyze(110)
    assert "C6H14P" in _spacer_formulas(analyzer)
    assert analyzer.get_classification_report()["q"] == pytest.approx(1.0, abs=0.05)


def test_thiocyanate_is_a_pseudohalide_anion():
    report = _analyze(561).get_classification_report()
    assert report["pseudohalide_charge"] < 0
    assert report["type"] == "rp"


def test_sulfoxide_solvent_is_neutral():
    report = _analyze(227).get_classification_report()
    assert report["n_neutral_molecules"] > 0  # DMSO
    assert report["type"] == "dj"             # 4,4'-bipyridinium dication


def test_non_rp_dj_charge_is_flagged():
    report = _analyze(708).get_classification_report()  # +3 trication
    assert report["q"] == pytest.approx(3.0, abs=0.05)
    assert report["charge_inconsistent"] is True
    assert report["type"] == report["group_verdict"]
