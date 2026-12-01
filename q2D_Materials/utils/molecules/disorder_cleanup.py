"""Resolve crystallographic partial occupancy into a single disorder component.

Experimental CIFs often model a disordered cation as several partially occupied
sites. Read naively, every alternative position is kept at once: atoms overlap,
molecules fuse, and an ammonium group split over two ring carbons looks like a
diamine. :func:`clean_partial_occupancy` keeps one self-consistent component so
the structure can be analysed as a single configuration.

The CIF disorder-group columns are usually empty, so components are inferred from
geometry and occupancy with three rules:

1. **Clash** – keep every fully occupied atom, then add partial sites from the
   highest occupancy down, skipping any site that clashes with an atom already
   kept. Within one occupancy tier, sites bonded to more already-kept atoms go
   first, so the copy that connects to the ordered part of the molecule wins
   (CIF label names do not influence the choice beyond a final tie-break).
2. **Alternatives** – inside one organic molecule, partial copies of the same CIF
   site that are within ``alt_hops`` bonds or ``alt_distance`` Å of each other are
   alternative positions of one atom: keep one, and drop the H atoms bonded to the
   removed copies. Copies farther apart (e.g. the two ends of a centrosymmetric
   diammonium) are kept.
3. **Debris** – drop H atoms with no heavy neighbour, cap C/N at four and O/S at two
   neighbours (removing the lowest-occupancy, then farthest, H first), and drop
   fragments made only of partial atoms with at most two heavy atoms and no N.

The result is a usable approximation for connectivity and classification, not a
refined structure: hydrogen counts can be off by a few atoms.
"""

from __future__ import annotations

import heapq
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
from ase import Atoms
from ase.neighborlist import neighbor_list

from .hydrogen_cleanup import _get_occupancies

FULL_OCCUPANCY = 0.99
ORGANIC = {"C", "N", "O", "S", "P", "B", "H"}
MAX_DEGREE = {"C": 4, "N": 4, "O": 2, "S": 2}


def _clash_cutoff(e1: str, e2: str, heavy: float, hydrogen: float) -> float:
    return hydrogen if "H" in (e1, e2) else heavy


def _bonded(e1: str, e2: str, d: float) -> bool:
    if "H" in (e1, e2):
        return e1 != e2 and d < 1.25
    return d < 1.9


def _organic_graph(
    atoms: Atoms, keep: List[int], search: float = 2.0
) -> Tuple[nx.Graph, Dict[Tuple[int, int], float]]:
    """Bond graph over the kept organic atoms (indices into ``atoms``).

    Distances are recorded for every pair within ``search`` Å; bonds use :func:`_bonded`.
    """
    symbols = atoms.get_chemical_symbols()
    org = [i for i in keep if symbols[i] in ORGANIC]
    graph = nx.Graph()
    graph.add_nodes_from(org)
    dist: Dict[Tuple[int, int], float] = {}
    if len(org) < 2:
        return graph, dist
    sub = atoms[org]
    sub.pbc = True
    ii, jj, dd = neighbor_list("ijd", sub, max(search, 1.9))
    for a, b, d in zip(ii, jj, dd):
        if a >= b:
            continue
        i, j = org[a], org[b]
        key = (i, j)
        if key in dist and dist[key] <= d:
            continue
        dist[key] = dist[(j, i)] = float(d)
        if _bonded(symbols[i], symbols[j], d):
            graph.add_edge(i, j)
    return graph, dist


def clean_partial_occupancy(
    atoms: Atoms,
    heavy_clash: float = 1.0,
    hydrogen_clash: float = 0.70,
    alt_hops: int = 3,
    alt_distance: float = 2.0,
) -> Tuple[Atoms, Dict[str, Any]]:
    """Keep one disorder component of a structure with partial occupancies.

    Parameters
    ----------
    atoms : ase.Atoms
        Structure with ``arrays['occupancy']`` (and ideally ``arrays['site_label']``),
        as produced by the CIF loader in :mod:`hydrogen_cleanup`.
    heavy_clash, hydrogen_clash : float
        Distances (Å) below which two atoms cannot coexist; ``hydrogen_clash``
        applies when either atom is H.
    alt_hops, alt_distance : int, float
        Two partial copies of one CIF site in the same molecule are alternatives
        when at most ``alt_hops`` bonds or ``alt_distance`` Å apart.

    Returns
    -------
    cleaned : ase.Atoms
        Copy of ``atoms`` with the removed sites dropped (arrays preserved).
    report : dict
        ``n_partial_sites`` and the number of atoms removed by each rule
        (``n_removed_clash``, ``n_removed_alternative``, ``n_removed_debris``).
    """
    report: Dict[str, Any] = {
        "n_partial_sites": 0,
        "n_removed_clash": 0,
        "n_removed_alternative": 0,
        "n_removed_debris": 0,
    }
    occ: Optional[np.ndarray] = _get_occupancies(atoms)
    if occ is None or not np.any(occ < FULL_OCCUPANCY):
        return atoms.copy(), report

    atoms = atoms.copy()
    atoms.pbc = True
    n = len(atoms)
    symbols = atoms.get_chemical_symbols()
    labels = atoms.arrays.get("site_label")
    if labels is None or len(labels) != n:
        labels = np.array([f"atom{i}" for i in range(n)])
    labels = [str(x) for x in labels]
    partial = occ < FULL_OCCUPANCY
    report["n_partial_sites"] = int(partial.sum())

    # Rule 1: greedy clash removal. Fully occupied atoms first; then each occupancy
    # tier (highest first) is grown outwards from the atoms already kept, so the
    # disorder copy that bonds to the ordered skeleton wins over its alternatives.
    clash: Dict[int, List[int]] = {i: [] for i in range(n)}
    bonds: Dict[int, List[int]] = {i: [] for i in range(n)}
    ii, jj, dd = neighbor_list("ijd", atoms, 1.9)
    for i, j, d in zip(ii, jj, dd):
        if i == j:
            continue
        if d < _clash_cutoff(symbols[i], symbols[j], heavy_clash, hydrogen_clash):
            clash[i].append(j)
        elif symbols[i] in ORGANIC and symbols[j] in ORGANIC and _bonded(symbols[i], symbols[j], d):
            bonds[i].append(j)

    kept_set: set = set()

    def _try_keep(i: int) -> None:
        if not any(j in kept_set for j in clash[i]):
            kept_set.add(i)

    for i in range(n):
        if not partial[i]:
            _try_keep(i)
    for tier in sorted({round(float(o), 4) for o in occ[partial]}, reverse=True):
        candidates = {i for i in range(n) if partial[i] and round(float(occ[i]), 4) == tier}
        score = {i: sum(1 for j in bonds[i] if j in kept_set) for i in candidates}
        heap = [(-score[i], labels[i], i) for i in candidates]
        heapq.heapify(heap)
        while heap:
            neg, _, i = heapq.heappop(heap)
            if i not in candidates or -neg != score[i]:
                continue  # already handled, or stale score
            candidates.discard(i)
            before = len(kept_set)
            _try_keep(i)
            if len(kept_set) > before:
                for j in bonds[i]:
                    if j in candidates:
                        score[j] += 1
                        heapq.heappush(heap, (-score[j], labels[j], j))
    report["n_removed_clash"] = n - len(kept_set)
    keep = sorted(kept_set)

    # Rule 2: alternative copies of one CIF site inside a molecule.
    graph, dist = _organic_graph(atoms, keep, search=alt_distance)
    drop: set = set()
    for comp in nx.connected_components(graph):
        by_label: Dict[str, List[int]] = {}
        for i in comp:
            if partial[i] and symbols[i] != "H":
                by_label.setdefault(labels[i], []).append(i)
        for members in by_label.values():
            members = sorted(members, key=lambda i: (-occ[i], i))
            for x, a in enumerate(members):
                if a in drop:
                    continue
                for b in members[x + 1:]:
                    if b in drop:
                        continue
                    try:
                        hops = nx.shortest_path_length(graph, a, b)
                    except nx.NetworkXNoPath:
                        hops = 99
                    if hops <= alt_hops or dist.get((a, b), np.inf) < alt_distance:
                        drop.add(b)
    for a in list(drop):
        for b in graph.neighbors(a):
            if symbols[b] == "H":
                drop.add(b)
    report["n_removed_alternative"] = len(drop)
    keep = [i for i in keep if i not in drop]

    # Rule 3: orphan / excess hydrogens and small partial debris.
    graph, dist = _organic_graph(atoms, keep)
    drop = set()
    for i in graph.nodes:
        if symbols[i] == "H" and not any(symbols[j] != "H" for j in graph.neighbors(i)):
            drop.add(i)
    for i in graph.nodes:
        cap = MAX_DEGREE.get(symbols[i])
        if cap is None:
            continue
        neighbours = [j for j in graph.neighbors(i) if j not in drop]
        excess = len(neighbours) - cap
        if excess > 0:
            hydrogens = sorted(
                (j for j in neighbours if symbols[j] == "H"),
                key=lambda j: (occ[j], -dist.get((i, j), 0.0)),
            )
            drop.update(hydrogens[:excess])
    for comp in nx.connected_components(graph):
        heavy = [i for i in comp if symbols[i] != "H"]
        if (heavy and len(heavy) <= 2 and all(partial[i] for i in comp)
                and not any(symbols[i] == "N" for i in heavy)):
            drop.update(comp)
    report["n_removed_debris"] = len(drop)
    keep = [i for i in keep if i not in drop]

    return atoms[keep], report
