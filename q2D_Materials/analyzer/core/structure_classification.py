"""
Structure type classification for perovskites.

This module infers the structure type (bulk, DJ, RP, monolayer) based on
slab analysis, spacer detection, and graph patterns.

Functions
---------
_infer_structure_type_from_graph
    Infer structure type using graph-based slab analysis (primary method)
_infer_structure_type
    Infer structure type using legacy layer-based analysis
"""

import numpy as np
import networkx as nx


def _min_spacer_nn_path_length(graph: nx.Graph, spacer) -> int | None:
    """Shortest bonded_to path length between N atoms in a spacer.

    Used to distinguish true diammonium DJ linkers (N–(C)ₙ–N with n≥2,
    path length ≥ 3) from RP monoammonium pairs that were incorrectly
    merged by loose organic bonding (path length 1–2: N–N or N–C–N).
    """
    if graph is None or not hasattr(spacer, 'info'):
        return None
    indices = spacer.info.get('original_indices') or []
    if len(indices) < 2:
        return None

    atom_nodes = [f'atom_{i}' for i in indices if f'atom_{i}' in graph]
    n_nodes = [n for n in atom_nodes if graph.nodes[n].get('symbol') == 'N']
    if len(n_nodes) < 2:
        return None

    subgraph = nx.Graph()
    subgraph.add_nodes_from(atom_nodes)
    for u in atom_nodes:
        for v in graph.neighbors(u):
            if v not in subgraph:
                continue
            edge = graph.get_edge_data(u, v) or {}
            if edge.get('edge_type') == 'bonded_to':
                subgraph.add_edge(u, v)

    min_len = None
    for i, n1 in enumerate(n_nodes):
        for n2 in n_nodes[i + 1:]:
            if nx.has_path(subgraph, n1, n2):
                length = nx.shortest_path_length(subgraph, n1, n2)
                if min_len is None or length < min_len:
                    min_len = length
    return min_len


def _count_cationic_groups(graph: nx.Graph, spacer) -> tuple:
    """Count cationic N groups in a spacer and detect spurious N–N bonds.

    N atoms joined by a bonded path of at most two bonds belong to one cationic
    group, so an amidinium/guanidinium/isothiouronium N–C–N unit counts once.
    A spacer with two or more groups bridges slabs (DJ); with one it is an RP cation.

    Returns
    -------
    (n_groups, has_nn_bond)
        ``n_groups`` is None when the spacer cannot be mapped onto the graph.
        ``has_nn_bond`` is True when two N atoms are directly bonded, which in
        these structures means two cations fused by a spurious bond.
    """
    if graph is None or not hasattr(spacer, 'info'):
        return None, False
    indices = spacer.info.get('original_indices') or []
    atom_nodes = [f'atom_{i}' for i in indices if f'atom_{i}' in graph]
    if not atom_nodes:
        return None, False
    n_nodes = [n for n in atom_nodes if graph.nodes[n].get('symbol') == 'N']
    if not n_nodes:
        return 0, False

    subgraph = nx.Graph()
    subgraph.add_nodes_from(atom_nodes)
    for u in atom_nodes:
        for v in graph.neighbors(u):
            if v in subgraph and (graph.get_edge_data(u, v) or {}).get('edge_type') == 'bonded_to':
                subgraph.add_edge(u, v)

    has_nn_bond = any(
        subgraph.has_edge(a, b) for i, a in enumerate(n_nodes) for b in n_nodes[i + 1:]
    )
    groups = nx.Graph()
    groups.add_nodes_from(n_nodes)
    for i, a in enumerate(n_nodes):
        lengths = nx.single_source_shortest_path_length(subgraph, a, cutoff=2)
        for b in n_nodes[i + 1:]:
            if b in lengths:
                groups.add_edge(a, b)
    return nx.number_connected_components(groups), has_nn_bond


# Nominal oxidation states of metals in halide perovskites and related salts.
PEROVSKITE_OXIDATION_STATES = {
    **{e: 2 for e in ('Pb', 'Sn', 'Ge', 'Cu', 'Mn', 'Cd', 'Fe', 'Zn', 'Pd', 'Hg', 'Co', 'Ni')},
    **{e: 3 for e in ('Bi', 'Sb', 'In')},
    **{e: 1 for e in ('Cs', 'Rb', 'K', 'Na', 'Ag', 'Tl', 'Li')},
}
_HALOGENS = {'F', 'Cl', 'Br', 'I'}
_NONMETALS = {'H', 'C', 'N', 'O', 'S', 'P', 'B', 'Se', 'Te', 'Si'} | _HALOGENS
CHARGE_TOLERANCE = 0.2


def _split_site_weights(atoms, partner: float = 2.0) -> list:
    """Per-atom weights for ion counting.

    A partially occupied atom counts by its occupancy only when another partial
    atom of the same element lies within ``partner`` Å: the two are alternative
    positions of one disordered ion. Every other atom counts as 1, including
    isolated partial sites, whose occupancy is often a bookkeeping artefact of
    expanded (P1) CIFs.
    """
    n = len(atoms)
    occ = atoms.arrays.get('occupancy') if hasattr(atoms, 'arrays') else None
    if occ is None or len(occ) != n:
        return [1.0] * n
    occ = [float(x) for x in occ]
    weights = [1.0] * n
    if not any(o < 0.99 for o in occ):
        return weights
    from ase.neighborlist import neighbor_list
    probe = atoms.copy()
    probe.pbc = True
    symbols = atoms.get_chemical_symbols()
    ii, jj = neighbor_list('ij', probe, partner)
    for i, j in zip(ii, jj):
        if i != j and symbols[i] == symbols[j] and occ[i] < 0.99 and occ[j] < 0.99:
            weights[i] = occ[i]
    return weights


def _molecule_atoms(graph: nx.Graph) -> list:
    """``(node_type, [atom indices])`` for every a_site / spacer node of the graph."""
    molecules = []
    for node, data in graph.nodes(data=True):
        if data.get('node_type') not in ('a_site', 'spacer'):
            continue
        indices = []
        for neighbor in graph.neighbors(node):
            edge = graph.get_edge_data(node, neighbor) or {}
            ndata = graph.nodes.get(neighbor, {})
            if (edge.get('edge_type') == 'contains' and ndata.get('node_type') == 'atom'
                    and ndata.get('vasp_index') is not None):
                indices.append(ndata['vasp_index'])
        molecules.append((data['node_type'], indices))
    return molecules


def _molecule_role(graph: nx.Graph, symbols: list, indices: list) -> str:
    """'cation', 'pseudohalide' (SCN⁻) or 'neutral' for one organic molecule.

    Cations carry N (ammonium, iminium, pyridinium…), P (phosphonium) or S without
    an S–O bond (sulfonium). S–C–N with no H is thiocyanate. Molecules with
    neither (H₂O, DMSO and other sulfoxides, neutral solvents) are neutral.
    """
    counts = {}
    for i in indices:
        counts[symbols[i]] = counts.get(symbols[i], 0) + 1
    if counts == {'C': 1, 'N': 1, 'S': 1}:
        return 'pseudohalide'
    if counts.get('N') or counts.get('P'):
        return 'cation'
    if counts.get('S'):
        s_nodes = [f'atom_{i}' for i in indices if symbols[i] == 'S']
        o_bonded = any(
            graph.nodes.get(nb, {}).get('symbol') == 'O'
            and (graph.get_edge_data(s, nb) or {}).get('edge_type') == 'bonded_to'
            for s in s_nodes if s in graph for nb in graph.neighbors(s)
        )
        return 'neutral' if o_bonded else 'cation'
    return 'neutral'


def _spacer_charge_balance(graph: nx.Graph, atoms, tolerance: float = CHARGE_TOLERANCE) -> dict:
    """Charge each spacer must carry for the cell to be neutral.

    q = -(halide + pseudohalide + metal charge) - (organic A-site cations, +1 each),
    divided by the number of cationic spacer molecules. q ≈ 1 → 'rp', q ≈ 2 → 'dj',
    otherwise 'inconclusive' (non-integer, another integer such as a +3 trication,
    an unknown metal, or no cationic spacer). Halide and metal ions are weighted with
    :func:`_split_site_weights`; molecules count once each.
    """
    symbols = atoms.get_chemical_symbols()
    weights = _split_site_weights(atoms)
    organic_atoms = set()
    pseudohalide = 0.0
    n_a_sites = n_spacers = n_neutral = 0
    for node_type, indices in _molecule_atoms(graph):
        elements = {symbols[i] for i in indices}
        if not elements & {'C', 'N'}:
            continue  # isolated atom (Cs, free halide…): counted by element below
        organic_atoms.update(indices)
        role = _molecule_role(graph, symbols, indices)
        if role == 'pseudohalide':
            pseudohalide -= 1
        elif role == 'neutral':
            n_neutral += 1
        elif node_type == 'a_site':
            n_a_sites += 1
        else:
            n_spacers += 1
    halide = -sum(weights[i] for i, s in enumerate(symbols) if s in _HALOGENS and i not in organic_atoms)
    unknown = sorted({s for s in symbols if s not in _NONMETALS and s not in PEROVSKITE_OXIDATION_STATES})
    metal = sum(PEROVSKITE_OXIDATION_STATES.get(s, 0) * weights[i]
                for i, s in enumerate(symbols) if s not in _NONMETALS)
    result = {
        'q': None, 'verdict': 'inconclusive', 'halide_charge': round(halide, 3),
        'pseudohalide_charge': pseudohalide, 'metal_charge': round(metal, 3),
        'n_spacers': n_spacers, 'n_organic_a_sites': n_a_sites, 'n_neutral_molecules': n_neutral,
        'unknown_metals': unknown,
    }
    if unknown or n_spacers == 0:
        return result
    q = (-(halide + pseudohalide + metal) - n_a_sites) / n_spacers
    result['q'] = round(q, 3)
    if abs(q - 1) <= tolerance:
        result['verdict'] = 'rp'
    elif abs(q - 2) <= tolerance:
        result['verdict'] = 'dj'
    return result


def _infer_structure_type_from_graph(
    slab_info: dict,
    spacers: list,
    cell: np.ndarray,
    graph: nx.Graph = None,
    octahedra: list = None,
    atoms=None,
    report: dict = None,
) -> str:
    """
    Infer structure type from slab information.

    Classification priority:
    1. Check for octahedra - bulk needs at least one
    2. Check for terminal X atoms - monolayer should have no terminal X
    3. Classify DJ/RP: charge per spacer from charge balance with the inorganic
       framework (+1 → RP, +2 → DJ) when ``atoms`` is given; otherwise, or when
       the charge is not +1/+2, the cationic-group vote (2+ groups = DJ).
    4. Default to bulk if not others
    
    Parameters
    ----------
    slab_info : dict
        Output from _identify_slabs_by_continuity
    spacers : list
        List of classified spacer molecules
    cell : np.ndarray
        Unit cell matrix
    graph : nx.Graph, optional
        Structural graph (needed for terminal X detection)
    octahedra : list, optional
        List of octahedra information (needed for bulk check)
    atoms : ase.Atoms, optional
        The analysed structure (with ``arrays['occupancy']`` when read from a
        CIF); enables the charge-balance rule.
    report : dict, optional
        Filled with the DJ/RP decision details (charge per spacer ``q``, both
        verdicts, ``rule_conflict``, ``charge_inconsistent``) when DJ/RP is decided.

    Returns
    -------
    str
        One of: 'bulk', 'dj', 'rp', 'monolayer', 'unknown'.

        ``twister`` is never inferred here. Twisted multilayers are
        user/creator-declared via ``q2DStructure.structure_type='twister'``
        and preserved by the analyzer; multi-slab geometry alone is normal
        for RP/DJ cells and must not promote a structure to twister.
    """
    # Step 1: Check for octahedra - bulk needs at least one
    n_octahedra = 0
    if octahedra:
        n_octahedra = len(octahedra)
    elif graph:
        # Count octahedra from graph
        for node in graph.nodes():
            if graph.nodes[node].get('node_type') == 'octahedron':
                n_octahedra += 1
    
    # If no octahedra, cannot be bulk
    if n_octahedra == 0:
        return 'unknown'
    
    # Step 2: Check for terminal X atoms
    # Monolayer structures have terminal X atoms (passivators on surface)
    # Bulk structures typically have no terminal X (all X atoms are shared between octahedra)
    has_terminal_x = False
    if graph:
        from .graph_construction import get_terminal_atoms
        terminal_atoms = get_terminal_atoms(graph)
        has_terminal_x = len(terminal_atoms) > 0
    
    # If no terminal X atoms and has octahedra, it's likely bulk
    # (all X atoms are shared between octahedra in 3D network)
    if not has_terminal_x and n_octahedra > 0:
        # No terminal X and has octahedra = bulk (will be confirmed by other checks)
        pass  # Continue with other checks
    
    slabs = slab_info.get('slabs', {})
    slab_z_ranges = slab_info.get('slab_z_ranges', {})
    discontinuity_regions = slab_info.get('discontinuity_regions', [])
    expected_layer_spacing = slab_info.get('expected_layer_spacing', 7.0)
    
    n_slabs = len(slabs)
    n_spacers = len(spacers)
    
    if n_slabs == 0:
        # No slabs but has octahedra - default to bulk
        return 'bulk' if n_octahedra > 0 else 'unknown'
    
    # Check for vacuum at cell boundaries and PBC connectivity
    cell_z = cell[2, 2]
    is_pbc_connected = False
    has_vacuum = False
    
    if slab_z_ranges:
        all_z_min = min(z[0] for z in slab_z_ranges.values())
        all_z_max = max(z[1] for z in slab_z_ranges.values())
        gap_at_bottom = all_z_min
        gap_at_top = cell_z - all_z_max
        
        # For bulk structures with PBC, the gap at bottom + gap at top
        # should equal approximately one layer spacing (they connect)
        # If total_boundary_gap ≈ expected_layer_spacing, it's PBC-connected (bulk)
        total_boundary_gap = gap_at_bottom + gap_at_top
        is_pbc_connected = abs(total_boundary_gap - expected_layer_spacing) < expected_layer_spacing * 0.3
        
        # Large gap at boundaries indicates 2D structure (not bulk)
        # But only if it's NOT a PBC-connected gap
        if is_pbc_connected:
            # PBC-connected: this is bulk, not 2D
            has_vacuum = False
        else:
            has_vacuum = (gap_at_bottom > expected_layer_spacing * 0.5 or 
                          gap_at_top > expected_layer_spacing * 0.5)
    
    # PRIORITY: PBC-connected + octahedra => bulk ONLY when no spacers.
    # Layered RP/DJ cells often false-trigger is_pbc_connected (e.g. NMSE #6:
    # total_boundary_gap≈4.4 Å vs expected≈6.3 Å within 30%) and must reach DJ/RP.
    if is_pbc_connected and n_octahedra > 0 and n_spacers == 0:
        return 'bulk'

    # Check for monolayer: single slab with significant vacuum AND terminal X atoms.
    # Skip when spacers exist so DJ/RP spacer voting can run.
    is_monolayer = False
    if n_slabs == 1 and has_vacuum and has_terminal_x and n_spacers == 0:
        if slab_z_ranges:
            all_z_min = min(z[0] for z in slab_z_ranges.values())
            all_z_max = max(z[1] for z in slab_z_ranges.values())
            gap_at_bottom = all_z_min
            gap_at_top = cell_z - all_z_max
            slab_thickness = all_z_max - all_z_min
            
            # If vacuum (total gap) is much larger than slab thickness, it's monolayer
            # Monolayer typically has vacuum >> slab, not just gaps between layers
            total_gap = gap_at_bottom + gap_at_top
            if total_gap > expected_layer_spacing * 1.5:
                is_monolayer = True
    
    if is_monolayer:
        return 'monolayer'
    
    # Classification logic
    if n_slabs == 1 and n_spacers == 0:
        if has_vacuum:
            return 'monolayer'
        else:
            return 'bulk'
    
    elif n_spacers > 0:
        # Step 3: Classify DJ/RP based on spacer nitrogen connectivity.
        # DJ: ≥2 cationic N groups (N atoms ≥3 bonds apart belong to different
        # groups; an N–C–N amidinium/guanidinium unit is one group).
        # RP: one cationic group.
        # Spacers whose N atoms are directly bonded are two cations fused by a
        # spurious bond (disordered / H-less CIFs): they do not vote, unless no
        # spacer can vote, in which case the previous minimum-path rule is used.

        dj_count = 0
        rp_count = 0
        legacy_votes = []

        for spacer in spacers:
            nh3_count = 0

            # Prefer geometry: cationic groups in the structural graph.
            # Raw nh3_count from identify_backbone is often inflated (e.g. 8–12) or
            # zero on merged RP pairs, so do not trust it alone for DJ/RP.
            if graph is not None:
                n_count = spacer.get_chemical_symbols().count('N')
                if n_count >= 1:
                    n_groups, merged = _count_cationic_groups(graph, spacer)
                    spacer.info['n_cationic_groups'] = n_groups
                    spacer.info['merged'] = merged
                    if merged:
                        nn_path = _min_spacer_nn_path_length(graph, spacer)
                        legacy_votes.append(
                            'dj' if n_count >= 2 and nn_path is not None and nn_path >= 3 else 'rp'
                        )
                        continue
                    if n_groups is not None:
                        nh3_count = 2 if n_groups >= 2 else 1

            # Fallback when no graph: attachments / stored nh3_count
            if nh3_count == 0 and hasattr(spacer, 'info'):
                stored = spacer.info.get('nh3_count', 0)
                if stored:
                    nh3_count = 2 if stored >= 2 else 1
                if nh3_count == 0:
                    n_attach = spacer.info.get('n_attachments', 0)
                    if n_attach >= 2:
                        nh3_count = 2
                    elif n_attach == 1:
                        nh3_count = 1
            
            if nh3_count >= 2:
                dj_count += 1
            elif nh3_count == 1:
                rp_count += 1
            else:
                if hasattr(spacer, 'info') and spacer.info.get('mol_type') == 'atomic':
                    dj_count += 1
                else:
                    rp_count += 1

        if dj_count == 0 and rp_count == 0 and legacy_votes:
            dj_count = legacy_votes.count('dj')
            rp_count = legacy_votes.count('rp')

        if dj_count > rp_count:
            group_label = 'dj'
        elif rp_count > dj_count:
            group_label = 'rp'
        else:
            group_label = 'dj' if dj_count > 0 else 'bulk'

        # Step 4: charge balance with the inorganic framework decides RP (+1 per
        # spacer) vs DJ (+2); the cationic-group vote above is the cross-check and
        # the fallback when the charge is not +1 or +2.
        if atoms is None or graph is None:
            if report is not None:
                report.update(group_verdict=group_label, charge_verdict=None,
                              rule_conflict=False, charge_inconsistent=None)
            return group_label
        balance = _spacer_charge_balance(graph, atoms)
        verdict = balance['verdict']
        label = verdict if verdict in ('rp', 'dj') else group_label
        if report is not None:
            report.update(balance)
            report.update(
                group_verdict=group_label,
                charge_verdict=verdict,
                rule_conflict=verdict in ('rp', 'dj') and verdict != group_label,
                charge_inconsistent=verdict not in ('rp', 'dj'),
            )
        return label
    
    elif n_slabs > 1:
        # Multiple slabs but no spacers detected
        # If PBC-connected, it's bulk (already checked above)
        # Otherwise, check for vacuum/discontinuities
        if has_vacuum or (len(discontinuity_regions) > 0 and not is_pbc_connected):
            # Has vacuum or discontinuities and NOT PBC-connected = likely DJ/RP
            # But if no spacers, default to bulk if has octahedra
            return 'bulk' if n_octahedra > 0 else 'dj'
        else:
            # Multiple slabs but PBC-connected = bulk
            return 'bulk'
    
    # Step 4: Default to bulk if has octahedra and no other classification
    if n_octahedra > 0:
        return 'bulk'
    
    return 'unknown'

def _infer_structure_type(
    graph: nx.Graph,
    layers: dict,
    spacers: list,
    octahedra: list,
    cell: np.ndarray,
    a_sites: list = None,
) -> str:
    """
    Infer structure type from graph patterns and spacer attachment analysis.
    
    Structure types:
    - 'bulk': 3D continuous, no spacers, corner-sharing in all directions
    - 'dj' (Dion-Jacobson): bifunctional spacers (2 NH3+ groups bridging slabs)
    - 'rp' (Ruddlesden-Popper): monofunctional spacers (1 NH3+ group each, paired)
    - 'monolayer': 1-2 slabs with vacuum, passivators on surface
    
    Key distinction:
    - DJ spacers: [NH3+]-R-[NH3+] → single molecule connects both slab faces
    - RP spacers: [NH3+]-R → two molecules face each other between slabs
    
    Parameters
    ----------
    graph : nx.Graph
        The structural connectivity graph
    layers : dict
        Layer information
    spacers : list
        List of spacer molecules
    octahedra : list
        List of octahedra information
    cell : np.ndarray
        Unit cell matrix
    a_sites : list, optional
        List of A-site cations (for atomic spacer detection)
        
    Returns
    -------
    str
        One of: 'bulk', 'dj', 'rp', 'monolayer', 'unknown'
    """
    n_layers = len(layers)
    n_spacers = len(spacers)
    n_octahedra = len(octahedra)
    
    if n_octahedra == 0:
        return 'unknown'
    
    # Check for vacuum (large c-axis compared to actual content)
    c_length = np.linalg.norm(cell[2])
    
    # Estimate structure extent in z-direction
    z_coords = []
    for oct in octahedra:
        if oct.get('central_atom_index') is not None:
            # Get z-coordinate from graph
            atom_node = f"atom_{oct['central_atom_index']}"
            if atom_node in graph.nodes:
                node_data = graph.nodes[atom_node]
                coords = node_data.get('direct_coordinates', [0, 0, 0])
                z_coords.append(coords[2] if len(coords) > 2 else 0)
    
    has_vacuum = False
    if z_coords:
        z_range = max(z_coords) - min(z_coords)
        # If z-range is much less than cell height, there's vacuum
        if c_length > 15 and z_range < c_length * 0.6:
            has_vacuum = True
    
    # Count surface vs central layers
    n_surface = sum(1 for l in layers.values() if l.get('position') == 'surface')
    n_central = sum(1 for l in layers.values() if l.get('position') == 'central')
    
    # No spacers case
    if n_spacers == 0:
        # Check for atomic spacers in interlayer positions
        # These might be Cs or other atoms used as spacers
        has_atomic_spacer = False
        if a_sites:
            # Count A-sites that are NOT in-plane with octahedra (interlayer)
            atomic_a_sites = [a for a in a_sites if not a.get('is_molecular', False)]
            if len(atomic_a_sites) > 0:
                # Check if any atomic A-site is at interlayer position
                # For now, assume they are in the cavity (not spacers)
                pass
        
        if has_vacuum:
            return 'monolayer'
        else:
            return 'bulk'
    
    # Has organic spacers -> analyze attachment patterns
    # Count spacer types based on nitrogen attachments
    dj_type_spacers = 0  # Bifunctional: 2+ attachment nitrogens
    rp_type_spacers = 0  # Monofunctional: 1 attachment nitrogen
    unknown_spacers = 0
    
    for spacer in spacers:
        spacer_type = spacer.info.get('spacer_type')
        n_attach = spacer.info.get('n_attachments', 0)
        attachment_n = spacer.info.get('attachment_nitrogens', [])
        
        # Use explicit spacer_type if available
        if spacer_type == 'dj':
            dj_type_spacers += 1
        elif spacer_type == 'rp':
            rp_type_spacers += 1
        # Fallback to counting attachments
        elif n_attach >= 2 or len(attachment_n) >= 2:
            dj_type_spacers += 1
        elif n_attach == 1 or len(attachment_n) == 1:
            rp_type_spacers += 1
        else:
            # Check for diamine pattern in formula
            symbols = spacer.get_chemical_symbols()
            n_count = symbols.count('N')
            if n_count >= 2:
                dj_type_spacers += 1  # Assume DJ for diamines
            elif n_count == 1:
                rp_type_spacers += 1
            else:
                unknown_spacers += 1
    
    # Determine structure type based on spacer patterns
    total_classified = dj_type_spacers + rp_type_spacers
    
    if total_classified == 0:
        # Couldn't classify spacers - use fallback logic
        if has_vacuum:
            return 'monolayer'
        else:
            return 'bulk'
    
    # DJ vs RP determination
    # DJ: Predominantly bifunctional spacers (diamines like BDA, EDA)
    # RP: Predominantly monofunctional spacers (monoamines like BA, PEA)
    
    dj_fraction = dj_type_spacers / total_classified
    rp_fraction = rp_type_spacers / total_classified
    
    if dj_fraction > 0.7:
        return 'dj'
    elif rp_fraction > 0.7:
        return 'rp'
    elif dj_fraction > rp_fraction:
        # Mixed but more DJ
        return 'dj'
    else:
        # Mixed but more RP, or equal
        return 'rp'
