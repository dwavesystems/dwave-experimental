# Copyright 2026 D-Wave
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

import itertools
from collections import namedtuple
from dataclasses import dataclass
from typing import Callable, Collection, Hashable, Iterator, Literal, Sequence, get_args

import networkx as nx
import numpy as np
from dwave.embedding import verify_embedding
from dwave.graphs import (
    zephyr_graph,
    pegasus_graph,
    chimera_graph,
)
from minorminer.utils.labeled_subgraph import get_graph_shape, graph_label_mapping

__all__ = ["greedy_quotient_sublattice_mapping"]

YieldType = Literal["node", "edge", "rail-edge"]
SearchStrategy = Literal["by_quotient_rail", "by_quotient_node", "by_rail_then_node"]
GraphFamily = Literal["zephyr", "pegasus", "chimera"]
GraphLabels = Literal["coordinate", "int", "nice"]
EmbeddingMapping = dict[Hashable, tuple[Hashable, ...]]

QuotientSearchMetadata = namedtuple(
    "QuotientSearchMetadata",
    ["max_num_yielded", "starting_num_yielded", "final_num_yielded"],
)


def _expected_coordinate_tuple_len(family: GraphFamily) -> int:
    """Return expected coordinate tuple length for a D-Wave graph family."""
    return 5 if family == "zephyr" else 4


@dataclass(frozen=True)
class _FamilyGeometry:
    """Quotient geometry of a graph family with ``m`` rows.

    This is the single place where the family-specific coordinate conventions are defined.

    Rails are indexed by ``(u, w, k)``: orientation ``u``, perpendicular block offset ``w`` in
    ``range(num_w)`` and rail index ``k``. Quotient nodes group the ``k`` indices of a rail
    position and are indexed by ``(u, w, j, z)`` (Zephyr) or ``(u, w, z)`` (Chimera, Pegasus).
    """

    family: GraphFamily
    m: int

    @property
    def graph_generator(self) -> Callable:
        """The ``dwave.graphs`` generator for the family."""
        return {"zephyr": zephyr_graph, "pegasus": pegasus_graph, "chimera": chimera_graph}[
            self.family
        ]

    @property
    def u_index(self) -> int:
        """Position of the orientation ``u`` in a node coordinate tuple."""
        return 2 if self.family == "chimera" else 0

    @property
    def num_w(self) -> int:
        """Number of perpendicular block offsets."""
        match self.family:
            case "zephyr":
                return 2 * self.m + 1
            case "pegasus":
                return 6 * self.m
            case _:
                return self.m

    def tile_counts(self, source_tile: int, target_tile: int) -> tuple[int, int]:
        """Return the source and target ``k`` counts (``tp``, ``t``).

        Pegasus quotient search is only implemented for single-rail sources (``tp=1``) in targets
        with rail pairs (``t=2``), independently of the graph ``tile`` metadata.
        """
        return (1, 2) if self.family == "pegasus" else (source_tile, target_tile)

    def quotient_nodes(self, boundary_last: bool = False) -> Iterator[tuple]:
        """Iterate over quotient node indices.

        If ``boundary_last`` is ``True`` (Zephyr only), the boundary offsets ``w=0`` and ``w=2m``
        are visited after all interior offsets.
        """
        m = self.m
        match self.family:
            case "zephyr":
                w_order = list(range(1, 2 * m)) + [0, 2 * m] if boundary_last else range(2 * m + 1)
                return itertools.product(range(2), w_order, range(2), range(m))
            case "pegasus":
                return itertools.product(range(2), range(6 * m), range(m - 1))
            case _:
                return itertools.product(range(2), range(m), range(m))

    def quotient_to_var(self, nq: tuple, k: int) -> tuple:
        """Return the node coordinate for quotient node ``nq`` and rail index ``k``."""
        match self.family:
            case "zephyr":
                return nq[:2] + (k,) + nq[2:]
            case "pegasus":
                u, w, z = nq
                return (u, w // 6, 2 * (w % 6) + k, z)
            case _:
                u, w, z = nq
                return (w * u + z * (1 - u), w * (1 - u) + z * u, u, k)

    def rail_nodes(self, u: int, w: int, k: int) -> Iterator[tuple]:
        """Iterate over the nodes of rail ``(u, w, k)``."""
        m = self.m
        match self.family:
            case "zephyr":
                for j in range(2):
                    for z in range(m):
                        yield (u, w, k, j, z)
            case "pegasus":
                for z in range(m - 1):
                    yield self.quotient_to_var((u, w, z), k)
            case _:
                for z in range(m):
                    yield self.quotient_to_var((u, w, z), k)


def _family_geometry(family: GraphFamily, m: int) -> _FamilyGeometry:
    """Return the :class:`_FamilyGeometry` for ``family``, raising for unsupported families."""
    if family not in get_args(GraphFamily):
        raise ValueError(f"Unknown graph family {family}")
    return _FamilyGeometry(family, m)


def _validate_graph_inputs(source: nx.Graph, target: nx.Graph) -> None:
    """Validate that source and target are supported NetworkX graphs.

    Both source and target graphs must be networkx graph instances with a
    ``'family'`` metadata key set to one of ``'zephyr'``, ``'pegasus'``, or
    ``'chimera'``. Each graph must also contain ``'rows'``, ``'columns'``, ``'tile'`` and
    ``'labels'`` metadata keys.

    Args:
        source: Source graph.
        target: Target graph.

    Raises:
        TypeError: If inputs are not NetworkX graphs.
        ValueError: If either graph is not a supported family graph or is missing
            'rows'/'columns'/'tile'/'labels' metadata.
    """
    if not isinstance(source, nx.Graph):
        raise TypeError("source must be a networkx.Graph instance")

    if not isinstance(target, nx.Graph):
        raise TypeError("target must be a networkx.Graph instance")

    valid_families = get_args(GraphFamily)
    source_family = source.graph.get("family")

    if source_family not in valid_families:
        raise ValueError(
            f"source graph should be a supported family graph {sorted(valid_families)}"
        )

    for graph_name, graph in zip(("source", "target"), (source, target)):
        for key in ("rows", "columns", "tile", "labels"):
            if key not in graph.graph:
                raise ValueError(f"{graph_name} graph is missing required '{key}' metadata")


def _extract_graph_properties(source: nx.Graph, target: nx.Graph) -> tuple[int, int, int]:
    """Extract and validate the row/tile metadata shared by source and target.

    Each graph must contain required metadata fields: 'rows' (number of rows) and
    'tile' (tile count). All metadata values must be positive integers. The source
    and target graphs must be of the same family and have matching row counts. The target tile
    count must be greater than or equal to the source tile count to accommodate the embedding.

    Args:
        source: Source graph.
        target: Target graph.

    Returns:
        Source rows, source tile count and target tile count.

    Raises:
        TypeError: If metadata values are not integers.
        ValueError: If the graph family is unknown, if the source and target are not of the same
            family, if graph shape metadata is inconsistent between the source and target, or if
            the target is smaller than the source.

    Note:
        The presence of the ``'rows'``, ``'columns'`` and ``'tile'`` metadata keys is not checked
        here; see :func:`_validate_graph_inputs`.
    """
    source_family = source.graph["family"]
    target_family = target.graph.get("family")
    if target_family != source_family:
        raise ValueError(
            "target graph should be the same family as the source graph "
            f"(source: {source_family}, target: {target_family})"
        )
    m = source.graph["rows"]
    tp, t = _family_geometry(source_family, m).tile_counts(
        source.graph["tile"], target.graph["tile"]
    )

    for v, name in zip((m, tp, t), ("rows", "source tile", "target tile")):
        if not isinstance(v, int):
            raise TypeError(f"graph '{name}' metadata must be an integer")
        if v <= 0:
            raise ValueError(f"graph '{name}' metadata must be positive")
    if not (m == target.graph["rows"] == target.graph["columns"] == source.graph["columns"]):
        raise ValueError("source and target must have matched square grid parameters")
    if t < tp:
        raise ValueError("target tile count must be >= source tile count")

    return m, tp, t


def _validate_search_parameters(
    search_strategy: SearchStrategy,
    yield_type: YieldType,
    embedding: EmbeddingMapping | None = None,
    *,
    source_family: GraphFamily,
    target_family: GraphFamily,
    source_labels: GraphLabels,
    target_labels: GraphLabels,
) -> None:
    """Validate high-level search parameters.

    ``search_strategy`` must be one of ``'by_quotient_rail'``, ``'by_quotient_node'``,
    or ``'by_rail_then_node'``; ``yield_type`` must be one of ``'node'``, ``'edge'``,
    or ``'rail-edge'``; and ``embedding`` must be ``None`` or a ``dict`` representing
    a one-to-one chain mapping where each value is a singleton target-node chain. For
    graphs with ``'coordinate'`` labels, keys and target nodes must be coordinate tuples
    of the expected family length.

    Args:
        search_strategy: Search mode.
        yield_type: Optimization objective.
        embedding: Optional initial one-to-one chain mapping in the input graph node
            label format. If None, no validation of the embedding is performed.
        source_family: Source graph family metadata value.
        target_family: Target graph family metadata value.
        source_labels: Source graph labels metadata value.
        target_labels: Target graph labels metadata value.

    Raises:
        ValueError: If ``search_strategy`` or ``yield_type`` is invalid, if
            ``embedding`` contains duplicate target nodes (i.e. is not one-to-one),
            if embedding chains are not singleton tuples, if coordinate-labelled source
            keys are not coordinate tuples of the expected family length, or if
            coordinate-labelled target nodes do not match family conventions
            (Zephyr=5, Pegasus/Chimera=4).
        TypeError: If ``embedding`` is provided but is not a dictionary.
    """
    valid_ksearch = get_args(SearchStrategy)
    valid_yield_type = get_args(YieldType)

    if search_strategy not in valid_ksearch:
        raise ValueError(
            f"search_strategy must be one of {sorted(valid_ksearch)}. Got '{search_strategy}'"
        )
    if yield_type not in valid_yield_type:
        raise ValueError(
            f"yield_type must be one of {sorted(valid_yield_type)}. Got '{yield_type}'"
        )
    if embedding is not None:
        if not isinstance(embedding, dict):
            raise TypeError(f"embedding must be a dictionary when provided. Got {type(embedding)}")
        source_coord_len = _expected_coordinate_tuple_len(source_family)
        target_coord_len = _expected_coordinate_tuple_len(target_family)

        # Validate chain format: values are singleton tuples.
        for key, value in embedding.items():
            if not isinstance(value, tuple) or len(value) != 1:
                raise ValueError(
                    "embedding values must be singleton tuples representing node "
                    f"chains. Got value {value} of type {type(value)}"
                    + (f" with length {len(value)}" if isinstance(value, tuple) else "")
                    + f" for key {key}"
                )

            if source_labels == "coordinate" and (
                not isinstance(key, tuple) or len(key) != source_coord_len
            ):
                raise ValueError(
                    f"source coordinate keys must be {source_coord_len}-tuples for "
                    f"family '{source_family}'. Got key {key}"
                )

            if target_labels == "coordinate":
                target_node = value[0]
                if not isinstance(target_node, tuple) or len(target_node) != target_coord_len:
                    raise ValueError(
                        f"target coordinate nodes must be {target_coord_len}-tuples "
                        f"for family '{target_family}'. Got target node "
                        f"{target_node} for source key {key}"
                    )
        # Check one-to-one constraint: flatten all chains and ensure no duplicates
        all_target_nodes = []
        for chain in embedding.values():
            all_target_nodes.extend(chain)
        if len(all_target_nodes) != len(set(all_target_nodes)):
            raise ValueError(
                "embedding must be a one-to-one mapping: duplicate target nodes "
                "detected across chains. "
            )


def _normalize_coordinate(
    graph: nx.Graph,
    m: int,
    t: int,
    add_singleton_nodes: bool = False,
    graph_family: GraphFamily | None = None,
    graph_labels: GraphLabels | None = None,
    graph_shape: tuple | None = None,
) -> tuple[nx.Graph, Callable[[Hashable], tuple], Callable[[tuple], Hashable]]:
    """Rebuild ``graph`` as a coordinate-labelled dwave.graphs graph for processing.

    This function maps graphs to the family-appropriate coordinate-labelled class
    without node vacancies, as required by some methods.

    Args:
        graph: NetworkX graph, either linear- or coordinate-labelled.
        m: Number of rows (must be consistent with ``graph``).
        t: Tile count for ``graph`` (must be consistent with ``graph``).
        add_singleton_nodes: If ``True``, add any missing nodes in the
            coordinate-labelled source graph as singleton nodes.
        graph_family: Optional graph family. If not provided, it is inferred from
            the graph metadata.
        graph_labels: Node label type (``'int'``, ``'coordinate'`` or ``'nice'``).
            If not provided, it is inferred from the graph metadata.
        graph_shape: Optional graph shape. If not provided, it is inferred from
            the graph metadata.

    Returns:
        A ``(graph, to_coordinate, from_coordinate)`` triple: the coordinate-labelled (tuple)
        graph, a callable mapping original labels to coordinates, and a callable that maps
        coordinate nodes back to the original label space.

    Raises:
        ValueError: If the graph family is unknown, or (for Pegasus single-rail
            search) the source contains odd ``k`` indices.
    """
    if graph_family is None:
        graph_family = graph.graph.get("family", None)
    if graph_labels is None:
        graph_labels = graph.graph.get("labels", None)
    if graph_shape is None:
        graph_shape = get_graph_shape(graph)
    glm = graph_label_mapping(graph_family, graph_shape, graph_labels, "coordinate")
    geometry = _family_geometry(graph_family, m)

    # As necessary convert edge_list to coordinates and define inversion
    edge_list = [(glm(n1), glm(n2)) for n1, n2 in graph.edges()]
    if graph_family == "pegasus" and t == 1:
        # Pegasus quotient search only works for single-rail source graphs, which are
        # defined by having only even k indices.
        # If any odd k nodes are present, raise an error.
        if any(glm(n)[2] % 2 != 0 for n in graph.nodes()):
            raise ValueError(
                "Pegasus quotient search requires that the source graph only "
                "contains nodes with even k indices, which defines a pegasus "
                "subgraph with single rails as opposed to pairs of rails."
            )

    generator_args = dict(coordinates=True, edge_list=edge_list)
    if add_singleton_nodes:
        if graph_family == "pegasus":
            # For Pegasus, we need to add singleton nodes with even k indices to
            # get the full single-rail graph
            generator_args["node_list"] = [
                geometry.quotient_to_var(nq, k)
                for nq in geometry.quotient_nodes()
                for k in range(t)
            ]
            generator_args["fabric_only"] = False
    else:
        generator_args["node_list"] = [glm(n) for n in graph.nodes()]

    _source = geometry.graph_generator(*graph_shape, **generator_args)
    return (
        _source,
        glm,
        graph_label_mapping(graph_family, graph_shape, "coordinate", graph_labels),
    )


def _convert_initial_embedding(
    embedding: EmbeddingMapping,
    geometry: _FamilyGeometry,
    tp: int,
    t: int,
    source_to_coordinate: Callable[[Hashable], tuple],
    target_to_coordinate: Callable[[Hashable], tuple],
) -> dict[tuple, tuple]:
    """Convert a user-supplied chain embedding to internal coordinate form, with validation.

    Source keys must be nodes of the full (defect-free) source lattice and target nodes must be
    nodes of the full (defect-free) target lattice. Target nodes that are absent from a defective
    target are permitted, but nodes outside the lattice, which the quotient structure cannot
    describe, are not.

    Args:
        embedding: Embedding in the label format of the input graphs, already checked for
            format and one-to-one targets by :func:`_validate_search_parameters`.
        geometry: Geometry of the graph family.
        tp: Source tile count.
        t: Target tile count.
        source_to_coordinate: Maps source labels to coordinates.
        target_to_coordinate: Maps target labels to coordinates.

    Returns:
        The embedding as a mapping from source coordinates to target coordinates.

    Raises:
        ValueError: If a key is not a node of the full source lattice, or a target node is not a
            node of the full target lattice.
    """
    valid_source = {
        geometry.quotient_to_var(nq, k) for nq in geometry.quotient_nodes() for k in range(tp)
    }
    valid_target = {
        geometry.quotient_to_var(nq, k) for nq in geometry.quotient_nodes() for k in range(t)
    }

    def _convert(
        label: Hashable,
        to_coordinate: Callable[[Hashable], tuple],
        valid: set[tuple],
        role: str,
    ) -> tuple:
        # Labels that do not belong to the graph can fail inside the label conversion, or be
        # converted to coordinates outside the lattice.
        try:
            coordinate = to_coordinate(label)
        except Exception:
            coordinate = None
        if coordinate not in valid:
            raise ValueError(
                f"embedding contains a {role} node {label!r} that is not a node of the full "
                f"{geometry.family} lattice of the {role} graph"
            )
        return coordinate

    return {
        _convert(k, source_to_coordinate, valid_source, "source"): _convert(
            v[0], target_to_coordinate, valid_target, "target"
        )
        for k, v in embedding.items()
    }


def _boundary_proposals(
    u: int,
    w: int,
    tp: int,
    t: int,
    embedding: dict[tuple[int, int, int, int, int], tuple[int, int, int, int, int]],
    j: int = 0,
    z: int = 0,
) -> set[tuple[int, int, int, int, int]]:
    r"""Generate candidate targets for boundary expansion.

    This routine applies only to Zephyr quotient search.

    For a fixed quotient index ``(u, w, j, z)``, this function proposes all target
    ``k`` locations in that rail, then removes the entries already occupied by the
    currently mapped source :math:`k \in \{0, \dots, tp-1\}`.

    Args:
        u: Zephyr orientation.
        w: Zephyr perpendicular block offset.
        tp: Source tile count.
        t: Target tile count.
        embedding: Current one-to-one proposal mapping.
        j: Zephyr shift identifier. Default is 0.
        z: Zephyr parallel tile offset. Default is 0.

    Returns:
        Available target coordinate nodes, each represented as the 5-tuple
        ``(u, w, k, j, z)``, with fixed ``(u, w, j, z)``.
    """
    all_target_coordinates = {(u, w, k, j, z) for k in range(t)}
    used_coordinates = {
        embedding[(u, w, k, j, z)] for k in range(tp) if (u, w, k, j, z) in embedding
    }
    return all_target_coordinates.difference(used_coordinates)


def _top_indices(counts: Sequence[int], num: int) -> list[int]:
    """Return the indices of the ``num`` largest ``counts``, ordered by descending score.

    Ties are broken in favour of the lower index. A partial selection is used for speed, and only
    the selected entries are sorted.
    """
    scores = np.asarray(counts)
    top = np.argpartition(scores, -num)[-num:]
    return [int(i) for i in top[np.lexsort((top, -scores[top]))]]


def _is_available(
    target_node: tuple,
    owners: dict[tuple, tuple],
    block: Collection[tuple],
) -> bool:
    """Check that a target node is not held by a source node outside ``block``."""
    owner = owners.get(target_node)
    return owner is None or owner in block


def _assign(
    embedding: dict[tuple, tuple],
    owners: dict[tuple, tuple],
    assignment: dict[tuple, tuple],
) -> None:
    """Update ``embedding`` in place, keeping the target-to-source map ``owners`` consistent."""
    for n_s in assignment:
        old = embedding.get(n_s)
        if old is not None and owners.get(old) == n_s:
            del owners[old]
    for n_s, n_t in assignment.items():
        embedding[n_s] = n_t
        owners[n_t] = n_s


def _max_weight_assignment(scores: np.ndarray) -> list[int]:
    """Assign each row of ``scores`` to a distinct column, maximizing the total score.

    This is the Hungarian algorithm (Jonker-Volgenant style shortest augmenting paths), which
    solves the rectangular assignment problem in :math:`O(n^2 m)` time for an ``n x m`` matrix
    with ``n <= m``, avoiding enumeration of all permutations.

    Args:
        scores: Array of shape ``(n, m)`` with ``n <= m``.

    Returns:
        List of length ``n`` giving the column assigned to each row.
    """
    cost = -np.asarray(scores, dtype=float)
    n, m = cost.shape
    # 1-indexed potentials, with row/column 0 acting as sentinels
    u = np.zeros(n + 1)
    v = np.zeros(m + 1)
    row_of_col = np.zeros(m + 1, dtype=int)
    way = np.zeros(m + 1, dtype=int)
    for i in range(1, n + 1):
        row_of_col[0] = i
        j0 = 0
        min_v = np.full(m + 1, np.inf)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = row_of_col[j0]
            reduced = cost[i0 - 1] - u[i0] - v[1:]
            free = ~used[1:]
            improved = free & (reduced < min_v[1:])
            min_v[1:][improved] = reduced[improved]
            way[1:][improved] = j0
            candidates = np.where(free, min_v[1:], np.inf)
            j1 = int(np.argmin(candidates)) + 1
            delta = candidates[j1 - 1]
            u[row_of_col[used]] += delta
            v[used] -= delta
            min_v[~used] -= delta
            j0 = j1
            if row_of_col[j0] == 0:
                break
        while j0 != 0:
            j1 = way[j0]
            row_of_col[j0] = row_of_col[j1]
            j0 = j1
    assignment = [0] * n
    for j in range(1, m + 1):
        if row_of_col[j] != 0:
            assignment[row_of_col[j] - 1] = j - 1
    return assignment


def _node_search(
    source: nx.Graph,
    target: nx.Graph,
    embedding: dict[tuple, tuple],
    *,
    expand_boundary_search: bool = True,
    ksymmetric: bool = False,
    yield_type: YieldType = "edge",
) -> dict[tuple, tuple]:
    r"""Greedy node-level quotient search.

    One-to-one embeddings are searched subject to the restriction that source nodes are mapped to
    target nodes with matched quotient graph structure.

    The following describes Zephyr graphs specifically, but the general approach applies to Chimera
    and Pegasus graphs with the appropriate quotient graph structure and coordinate conventions.

    The source and target are viewed in quotient blocks indexed by :math:`(u, w, j, z)`, each
    containing :math:`tp` source nodes. For each block, we propose target nodes with the same
    :math:`(u, w, j, z)` and varying target :math:`k`, optionally augmented with boundary proposals.

    The scoring objective is:

    .. math::

        \operatorname{score}(p) =
        \begin{cases}
        \sum\limits_{n \in B} \mathbf{1}[p_n \in V(T)] & \text{node yield}\\
        \sum\limits_{(n,m) \in E(S_B, S_\text{fixed})}
        \mathbf{1}[(p_n, \phi(m)) \in E(T)] & \text{edge yield}
        \end{cases}

    For a fixed quotient index :math:`q = (u, w, j, z)`, define the source block :math:`B_q` as

    .. math::

        B_q = \{(u, w, k, j, z) : k \in \{0, \dots, tp-1\}\}.

    A proposal :math:`p` is an assignment on that block, :math:`p: B_q \to V(T)`, and can be
    viewed as a length-``tp`` vector :math:`(p_0, \dots, p_{tp-1})` where :math:`p_k` is the
    proposed target node for source node :math:`(u, w, k, j, z)`.

    Here :math:`T` is the target graph, :math:`V(T)` is its node set, and :math:`E(T)` is its edge
    set. Let :math:`S` be the source graph and define the already-fixed outside set

    .. math::

        F_q = \{m \in V(S) \setminus B_q : m \in \operatorname{dom}(\phi)\},

    where :math:`\phi` is the current embedding. Then

    .. math::

        E(S_B, S_\text{fixed})
        := \{(n,m) \in E(S) : n \in B_q,\ m \in F_q\},

    i.e., the source edges that cross from the current block to already-fixed source nodes outside
    the block.

    In other words, node yield counts how many proposed nodes :math:`p_n` are present in
    :math:`V(T)`; while edge yield counts how many source edges crossing from the current block to
    already-fixed nodes are preserved as target edges :math:`(p_n, \phi(m)) \in E(T)`.

    Yield types in this node-level search are interpreted as follows: ``"node"`` maximises target
    node presence for each proposed block; ``"edge"`` maximises preserved cross-block
    source-to-fixed edge connectivity; and ``"rail-edge"`` follows the same node-level scoring as
    ``"edge"`` in this function (the distinction between ``"edge"`` and ``"rail-edge"`` is made
    in rail-level search).

    Args:
        source: Coordinate-labeled source graph.
        target: Coordinate-labeled target graph. The family should be matched to the source family.
        embedding: Current mapping, updated in-place.
        expand_boundary_search: Only applicable to Zephyr graphs, and ignored for Pegasus and
            Chimera graph families. If ``True``, allow mappings from boundary quotient nodes to
            adjacent (internal perpendicular block offset) nodes. Defaults to ``True``.
        ksymmetric: If ``True``, assume the order of source ``k`` indices is interchangeable
            for scoring and use top-``tp`` selection. Defaults to ``False``.
        yield_type: ``"node"``, ``"edge"``, or ``"rail-edge"``. Defaults to ``"edge"``.

    Returns:
        Updated embedding.

    Raises:
        ValueError: If graph geometry metadata is inconsistent.
            This includes source/target family mismatch and unsupported geometry assumptions.
    """
    expand_boundary_search = source.graph["family"] == "zephyr" and expand_boundary_search
    m, tp, t = _extract_graph_properties(source, target)
    geometry = _family_geometry(source.graph["family"], m)
    _quotient_to_var = geometry.quotient_to_var
    # When expanding boundaries, visit interior perpendicular block offsets first so boundary
    # expansion can reuse already-assigned assignments:
    quotient_node_iterator = geometry.quotient_nodes(boundary_last=expand_boundary_search)
    ksymmetric_original = ksymmetric
    owners = {n_t: n_s for n_s, n_t in embedding.items()}

    for nq in quotient_node_iterator:
        block = [_quotient_to_var(nq, k) for k in range(tp)]
        # Base proposals preserve (u, w, j, z) and search only over target k-indices:
        proposals = [_quotient_to_var(nq, k) for k in range(t)]

        if expand_boundary_search:
            u, w, j, z = nq
            if w == 0:
                ksymmetric = False
                # borrow candidates from adjacent internal perpendicular block offset
                proposals += list(_boundary_proposals(u, 1, tp, t, embedding, j, z))
            elif w == 2 * m:
                ksymmetric = False
                proposals += list(_boundary_proposals(u, 2 * m - 1, tp, t, embedding, j, z))
            else:
                ksymmetric = ksymmetric_original

        # Targets held by source nodes outside this block cannot be reused (injectivity):
        proposals = [p for p in proposals if _is_available(p, owners, block)]
        if len(proposals) < tp:
            continue

        if ksymmetric or yield_type == "node":
            if yield_type == "node":
                # symmetry doesn't matter: just count how many proposed nodes are present in the
                # target:
                def _score(n_t):
                    return int(target.has_node(n_t))

            else:
                # Count preserved edges from already-mapped neighboring source nodes into each
                # proposed target node.
                source_neighbours = list(source.neighbors(_quotient_to_var(nq, 0)))

                def _score(n_t):
                    return sum(
                        int(target.has_edge(embedding[n_s], n_t))
                        for n_s in source_neighbours
                        if n_s in embedding
                    )

            counts = [_score(n_t) for n_t in proposals]
            # Ordered by descending score so the best proposal goes to the lowest k.
            top_indices = _top_indices(counts, tp)
            selected = [proposals[idx] for idx in top_indices]
            new_score = sum(counts[idx] for idx in top_indices)
            existing = [embedding.get(_quotient_to_var(nq, k)) for k in range(tp)]
            if any(v is None for v in existing):
                # block not fully assigned yet: nothing to compare against, so accept
                existing_score = new_score - 1
            else:
                existing_score = sum(_score(v) for v in existing)
        else:
            # Nodes with different k indices in the source block are not interchangeable. The score
            # is a sum over k of a term depending only on (k, proposal), so the best assignment of
            # proposals to k indices is found by solving an assignment problem:
            score_matrix = np.array(
                [
                    [
                        sum(
                            int(target.has_edge(embedding[n], proposal))
                            for n in source.neighbors(_quotient_to_var(nq, k))
                            if n in embedding
                        )
                        for proposal in proposals
                    ]
                    for k in range(tp)
                ]
            )
            assignment = _max_weight_assignment(score_matrix)
            selected = [proposals[j] for j in assignment]
            new_score = int(sum(score_matrix[k, j] for k, j in enumerate(assignment)))
            existing = [embedding.get(_quotient_to_var(nq, k)) for k in range(tp)]
            if any(v is None for v in existing):
                # block not fully assigned yet: nothing to compare against, so accept
                existing_score = new_score - 1
            else:
                existing_score = sum(
                    int(target.has_edge(embedding[n], existing[k]))
                    for k in range(tp)
                    for n in source.neighbors(_quotient_to_var(nq, k))
                    if n in embedding
                )

        if new_score > existing_score:
            _assign(embedding, owners, dict(zip(block, selected)))

    return embedding


def _rail_search(
    source: nx.Graph,
    target: nx.Graph,
    embedding: dict[tuple, tuple],
    *,
    expand_boundary_search: bool = True,
    ksymmetric: bool = False,
    yield_type: YieldType = "edge",
) -> dict[tuple, tuple]:
    r"""Greedy rail-level quotient search for Zephyr, Chimera and Pegasus graphs.

    Implementation status: rail-level search supports Zephyr, Chimera, and Pegasus coordinate
    families.

    Rails are connected components that consist of connected node sequences of the same orientation:
    vertical (u=0) or horizontal (u=1) qubits. After removal of internal edges (those that connect
    qubits of differing orientation) rails are disconnected graph components.

    Rails are indexed by :math:`(u, w, k)`, where ``u`` denotes ``orientation`` and ``w`` denotes
    ``orthogonal_displacement``. For Zephyr these match the standard coordinate system.
    Zephyr rails contain all qubits (u, w, k, *, *).
    Chimera rails contain (*, w, u, k) for u=0, (w, *, u, k) for u=1.
    Pegasus rails contain (u, w//6, (2 w)%12 + k, *)

    Rails that differ only in the k index are related by automorphism in the fully-yielded graph.
    This code greedily searches for a mapping (1:1 embedding) of rails on the source graph to rails
    on the larger graph in order to maximize some objective outcome like edge-yield.

    The following description applies to Zephyr, but generalizes qualitatively to Chimera and
    Pegasus graphs:

    .. math::

        \mathcal{R}^{S}_{u,w} := \{(u, w, k_s) : k_s \in \{0, \dots, t_p-1\}\}.

    The search chooses :math:`t_p` target rails for each family :math:`\mathcal{R}^{S}_{u,w}`
    from candidate rails optionally augmented at boundaries (:math:`w=0` and :math:`w=2m`) using
    adjacent interior perpendicular block offsets.

    Let the target rail indexed by :math:`(u, w_t, k_t)` be

    .. math::

        R^{T}_{u,w_t,k_t} :=
        \{(u, w_t, k_t, j, z) : j \in \{0,1\},\ z \in \{0,\dots,m-1\}\}.

    We can define its objective for ``yield_type='edge'`` as the number of edges preserved within
    that rail, i.e., the number of edges in the target subgraph induced by the proposed rail. This
    is a proxy for the number of edges in the source rail that are preserved by the proposal, and
    is exact when the source rail is complete:

    .. math::

        Q(u,w_t,k_t) := |E(T[R^{T}_{u,w_t,k_t}])|,

    or, for ``yield_type='node'``, the number of present target nodes in that rail. Here :math:`T`
    is the target graph and :math:`E(T[R])` is the edge set of the target subgraph induced by node
    set :math:`R`.
    For ``yield_type='edge'``, each proposal also gets an external connectivity term counting
    preserved edges from already-embedded neighbouring source nodes into the proposed target rail.

    .. math::

        \operatorname{score}(u,w_t,k_t)
        = Q(u,w_t,k_t)
        + \sum \mathbf{1}[\text{external source edge maps to a target edge}].

    Depending on ``ksymmetric``, the algorithm either selects the top :math:`t_p` rail proposals by
    score (treating source :math:`k` order as interchangeable), or solves an assignment problem
    mapping proposal rails to source indices :math:`k_s \in \{0,\dots,t_p-1\}`.

    Yield types in this rail-level search are interpreted as follows: ``"node"`` scores each
    proposal rail by the number of present target nodes in that rail. ``"edge"`` prefers rails
    that both have many internal rail edges and connect well to already-embedded neighbouring
    rails. ``"rail-edge"`` focuses first on how good the rail itself is, measured by the number of
    target edges inside that rail; when the assignment problem is solved, it also includes the same
    already-embedded neighbour consistency term as ``"edge"``.

    Example: suppose two candidate target rails have the same internal rail structure, but one of
    them has more edges to neighbouring rails that are already fixed in the embedding. Then
    ``"edge"`` prefers that better-connected rail, while ``"rail-edge"`` treats the two rails as
    equivalent in the top-rail selection path because it only compares their internal rail
    structure there.

    Selected rails are then expanded back to node assignments for all :math:`(j,z)` in
    each source rail.

    Args:
        source: Coordinate-labeled source graph.
        target: Coordinate-labeled target graph.
        embedding: Current mapping, updated in-place.
        expand_boundary_search: If ``True``, include adjacent rail
            proposals when :math:`w` is at a boundary. Defaults to ``True``. Boundary expansion
            is only relevant for Zephyr, it is ignored for other graph families.
        ksymmetric: If ``True``, treat source :math:`k` order as interchangeable when scoring
            rails. Defaults to ``False``.
        yield_type: ``"node"``, ``"edge"``, or ``"rail-edge"``. Defaults to ``"edge"``.

    Returns:
        Updated embedding.

    Raises:
        ValueError: If duplicate target assignments are produced, or if the graph family is
            unknown.
    """
    expand_boundary_search = expand_boundary_search and source.graph["family"] == "zephyr"
    m, tp, t = _extract_graph_properties(source, target)
    geometry = _family_geometry(source.graph["family"], m)
    u_index = geometry.u_index
    rail_nodes = geometry.rail_nodes
    uw_iterator = list(itertools.product(range(2), range(geometry.num_w)))

    if yield_type == "node":
        rail_score = {
            (u, w, k): sum(target.has_node(node) for node in rail_nodes(u, w, k))
            for u, w in uw_iterator
            for k in range(t)
        }
    else:
        # Precompute per-rail edge number for fast proposal scoring.
        rail_score = {
            (u, w, k): target.subgraph({node for node in rail_nodes(u, w, k)}).number_of_edges()
            for u, w in uw_iterator
            for k in range(t)
        }

    # when optimising for edges, we consider all edges that do not share the same orientation
    source_external_edges = (
        source.edge_subgraph({e for e in source.edges() if e[0][u_index] != e[1][u_index]}).copy()
        if yield_type in ("edge", "rail-edge")
        else None
    )
    if source_external_edges is not None:
        # edge_subgraph drops nodes without external edges, but they are still queried for
        # neighbours:
        source_external_edges.add_nodes_from(source.nodes())
    if expand_boundary_search:
        uw_iterator = list(itertools.product(range(2), list(range(1, 2 * m)) + [0, 2 * m]))
    ksymmetric_original = ksymmetric
    owners = {n_t: n_s for n_s, n_t in embedding.items()}

    for u, w in uw_iterator:
        block = {n for k in range(tp) for n in rail_nodes(u, w, k)}
        # rail proposals preserve orientation in the target graph and only move in (w, k) quotient
        # graph.
        proposals = [(w, k) for k in range(t)]

        if expand_boundary_search:
            if w == 0:
                # b[1:3] is taken because those are the w and k indices
                proposals += [b[1:3] for b in _boundary_proposals(u, 1, tp, t, embedding)]
                ksymmetric = False
            elif w == 2 * m:
                proposals += [b[1:3] for b in _boundary_proposals(u, 2 * m - 1, tp, t, embedding)]
                ksymmetric = False
            else:
                ksymmetric = ksymmetric_original

        # Rails containing targets held by source nodes outside this block cannot be reused
        # (injectivity):
        proposals = [
            p for p in proposals if all(_is_available(n, owners, block) for n in rail_nodes(u, *p))
        ]
        if len(proposals) < tp:
            continue

        if ksymmetric or yield_type == "node":
            if yield_type in ("node", "rail-edge"):
                counts = [rail_score[(u, w_t, k_t)] for w_t, k_t in proposals]
            else:
                counts = [
                    rail_score[(u, w_t, k_t)]
                    + sum(
                        int(target.has_edge(embedding[neigh_r], n))
                        for n, n_s in zip(rail_nodes(u, w_t, k_t), rail_nodes(u, w, 0))
                        # neigh_r will be nodes in the source graph with a different orientation
                        # to the current rail, that are neighbours of nodes in the current rail.
                        # Note that we pick k=0 because ksymmetric means that all k indices in the
                        # source rail are interchangeable, so we can just look at one of them.
                        for neigh_r in source_external_edges.neighbors(n_s)
                        if neigh_r in embedding
                    )
                    for w_t, k_t in proposals
                ]

            p_indices = _top_indices(counts, tp)
            # Apply chosen rails to all nodes in the quotient rail block.
            _assign(
                embedding,
                owners,
                {
                    n1: n2
                    for k in range(tp)
                    for n1, n2 in zip(rail_nodes(u, w, k), rail_nodes(u, *proposals[p_indices[k]]))
                },
            )
        else:
            # this path is activated when ksymmetric is False and yield_type is either "edge" or
            # "rail-edge".

            # The score is a sum over source rails k_s of a term depending only on (k_s, proposal),
            # so the best assignment is found by solving an assignment problem.
            score_matrix = np.array(
                [
                    [
                        rail_score[(u,) + proposal]
                        + sum(
                            int(target.has_edge(embedding[n_neigh], n))
                            for n, n_s in zip(rail_nodes(u, *proposal), rail_nodes(u, w, k_s))
                            for n_neigh in source_external_edges.neighbors(n_s)
                            if n_neigh in embedding
                        )
                        for proposal in proposals
                    ]
                    for k_s in range(tp)
                ]
            )
            selected = [proposals[j] for j in _max_weight_assignment(score_matrix)]
            _assign(
                embedding,
                owners,
                {
                    n_s: n_t
                    for k in range(tp)
                    for n_s, n_t in zip(rail_nodes(u, w, k), rail_nodes(u, *selected[k]))
                },
            )

        if len(set(embedding.values())) != len(embedding):
            raise ValueError("Duplicate target coordinates detected in embedding")

    return embedding


def greedy_quotient_sublattice_mapping(
    source: nx.Graph,
    target: nx.Graph,
    *,
    search_strategy: SearchStrategy = "by_quotient_rail",
    embedding: EmbeddingMapping | None = None,
    expand_boundary_search: bool = True,
    ksymmetric: bool = False,
    yield_type: YieldType = "edge",
) -> tuple[EmbeddingMapping, QuotientSearchMetadata]:
    r"""Compute a high-yield quotient embedding for supported D-Wave graph families.

    This routine starts from a source graph with ``m`` rows and tile size ``tp``,
    and maps it into a target graph with the same ``m`` rows and tile size ``t >= tp``.
    It is designed for defective targets where a direct identity map may lose
    nodes or edges. Since a greedy method is used for embedding search, it is possible it fails to
    find a 1:1 embedding where one is viable. A complete method such as
    ``minorminer.subgraph.find_subgraph`` may be more appropriate in a scenario such as this,
    especially with customization of parameters to the target families. Similarly, when defect rates
    are high direct use of the ``minorminer.find_embedding`` heuristic may be a more efficient
    strategy (it will typically return a 1-to-many embedding in such cases).

    The quotient construction and greedy update rules in this implementation are based on Zephyr,
    Pegasus or Chimera coordinate blocks presented in the D-Wave networkx format.

    The search is organized around the **quotient graph** of the topology, formed by
    contracting fine-grained coordinate indices so that each equivalence class maps to a single
    quotient node. Two coarsenings are used:

    - **Quotient node** block :math:`(u, w, j, z)`: groups the ``tp`` source nodes that share
      orientation ``u``, perpendicular block offset ``w``, shift identifier ``j``, and parallel
      tile offset ``z`` but differ in qubit index :math:`k \in \{0, \dots, tp-1\}`.
    - **Quotient rail** block :math:`(u, w)`: groups all :math:`2 m \cdot tp` nodes that share
      orientation ``u`` and perpendicular block offset ``w`` (i.e. a whole Zephyr rail family)
      before any :math:`(k, j, z)` variation.

    The function can be used in (1) node-level mode (``search_strategy='by_quotient_node'``), where
    each quotient node block :math:`(u,w,j,z)` is optimized by choosing target candidates with the
    same :math:`(u,w,j,z)` and selecting the highest-yield proposals; (2) rail-level mode
    (``search_strategy='by_quotient_rail'``): optimise each quotient rail block :math:`(u,w,:)` by
    selecting rails :math:`(u,w_t,k_t)` that maximise yield; and (3) hybrid mode
    (``search_strategy='by_rail_then_node'``): rail search followed by node refinement.

    Family-specific support status:
        - Zephyr and Chimera: support all three search strategies.
        - Pegasus: supports all three strategies in the implemented quotient setting
            (``tp=1``, ``t=2``).

    When ``expand_boundary_search=True``, boundary perpendicular block offsets ``w=0`` and
    ``w=2m`` are augmented using proposals drawn from adjacent internal perpendicular block
    offsets. Whenever this behaviour is activated, nodes from the internal perpendicular block
    offsets are assigned first, so that the unassigned nodes in the internal perpendicular block
    offsets adjacent to the boundaries can be considered as proposals when optimising the
    boundary perpendicular block offsets.

    Yield types control what the greedy search tries to preserve. ``"node"`` tries to place as
    many source nodes as possible onto target nodes that actually exist. ``"edge"`` tries to
    preserve source edges throughout the search. ``"rail-edge"`` is a mixed strategy: during rail
    search it first prefers rails that are internally well-formed, and if a node-refinement phase
    runs afterward it switches to ordinary edge-preservation scoring. The final yield for both
    ``"edge"`` and ``"rail-edge"`` is reported as a number of preserved source edges.

    Multi-family API note: this function accepts Zephyr/Pegasus/Chimera graph metadata and
    coordinate-form embedding validation at the API boundary. Strategy coverage is implemented for
    Zephyr, Chimera, and Pegasus (with the Pegasus quotient-search constraints above).

    Args:
        source: Source graph (linear or coordinate labels) from a supported D-Wave topology
            family: ``'zephyr'``, ``'pegasus'``, or ``'chimera'``.
        target: Target graph (linear or coordinate labels) from a supported D-Wave topology
            family: ``'zephyr'``, ``'pegasus'``, or ``'chimera'``.
        search_strategy: Search strategy. One of ``'by_quotient_rail'``,
            ``'by_quotient_node'``, or ``'by_rail_then_node'``. See full docstrings for a
            description of these. Defaults to ``'by_quotient_rail'``.
        embedding: Optional initial one-to-one chain mapping. If omitted,
            the identity on source coordinate indices is used (wrapped in singleton chains).
            Defaults to ``None``. This must be a chain mapping where each source node maps to
            a singleton tuple target chain, e.g. ``{source_node: (target_node,)}``. Source keys
            and target nodes must be nodes of the full (defect-free) source and target lattices
            respectively; target nodes missing from a defective target are allowed.
        expand_boundary_search: Enable additional boundary proposals. Defaults to ``True``.
        ksymmetric: Assume source ``k`` ordering can be treated symmetrically during greedy
            selection when valid. This is an approximation that may reduce the objective.
            Defaults to ``False``.
        yield_type: Optimization objective: ``'node'``, ``'edge'``, or ``'rail-edge'``.
            See full docstrings for a description of these. Defaults to ``'edge'``.

    Returns:
        A pruned one-to-one chain embedding of the form ``source_node -> (target_node,)`` (singleton
        chains) that contains only mappings whose target node exists in the target, and a
        :class:`QuotientSearchMetadata` namedtuple with fields ``max_num_yielded``,
        ``starting_num_yielded``, and ``final_num_yielded``. Because the greedy scores are proxies
        for the objective, if the search lowers the yield below that of the starting embedding,
        the starting embedding is returned instead.

    .. note::
        If you want to embed a Zephyr graph with parameter ``mp`` < ``m``, where ``m`` is the row
        count of the target, you can use
        ``minorminer.utils.parallel_embeddings.find_sublattice_embeddings`` to locate a compatible
        ``mp``-row sublattice first, then pass that induced subgraph as the target.

        .. code-block:: python

            import networkx as nx
            import dwave.graphs as dnx
            from minorminer.utils.parallel_embeddings import find_sublattice_embeddings

            # Build an mp-row Zephyr tile and locate it in the original target.
            tile = dnx.zephyr_graph(mp, target.graph["tile"], coordinates=True)
            tile_embs = find_sublattice_embeddings(
                S=tile,
                T=target,
                max_num_emb=1,
                one_to_iterable=False,
            )

            if tile_embs:
                tile_to_target = tile_embs[0]  # pick the first one
                mp_nodes = set(tile_to_target.values())
                target_mp = target.subgraph(mp_nodes).copy()

                # Relabel to canonical mp coordinates expected by source/target metadata.
                target_to_tile = {tgt: tile_n for tile_n, tgt in tile_to_target.items()}
                target_mp = nx.relabel_nodes(target_mp, target_to_tile, copy=True)
                target_mp.graph.update(family="zephyr", rows=mp, columns=mp,
                                       tile=target.graph["tile"], labels="coordinate")

                emb_mp, metadata = greedy_quotient_sublattice_mapping(source, target_mp)

                # Map the final embedding back to the original target labels.
                emb_in_original_target = {
                    s: tuple(tile_to_target[v] for v in chain)
                    for s, chain in emb_mp.items()
                }

        If you want to refine a non-full-yield result with an external solver, run
        :func:`greedy_quotient_sublattice_mapping` first and only call the refinement routine when
        ``metadata.final_num_yielded < metadata.max_num_yielded``.

        .. code-block:: python

            emb, metadata = greedy_quotient_sublattice_mapping(source, target, yield_type="edge")
            if metadata.final_num_yielded < metadata.max_num_yielded:
                import minorminer

                initial_chains = {s: chain for s, chain in emb.items() if chain[0] in target}
                refined = minorminer.find_embedding(
                    S=source,
                    T=target,
                    initial_chains=initial_chains,
                    timeout=5,  # or whatever you want
                )

    Raises:
        TypeError: If ``source`` or ``target`` is not a NetworkX graph, or graph metadata
            values are not integers.
        ValueError: If the inputs are not matched, supported graphs (family, grid shape and
            tile metadata), or if ``search_strategy``, ``yield_type`` or ``embedding`` is invalid.
    """

    _validate_graph_inputs(source, target)
    m, tp, t = _extract_graph_properties(source, target)
    _validate_search_parameters(
        search_strategy,
        yield_type,
        embedding,
        source_family=source.graph["family"],
        target_family=target.graph["family"],
        source_labels=source.graph["labels"],
        target_labels=target.graph["labels"],
    )
    # Make sure source and target are in coordinate form (tuples)
    _source, source_to_coordinate, to_source = _normalize_coordinate(
        source, m, tp, add_singleton_nodes=True
    )
    _target, target_to_coordinate, to_target = _normalize_coordinate(target, m, t)

    # _source is padded with singleton nodes absent from the user's source; only the user's nodes
    # count towards the yield and appear in the returned embedding.
    source_nodes = {source_to_coordinate(n) for n in source.nodes()}

    if embedding is None:
        # Start with the identity mapping
        working_embedding = {n: n for n in _source.nodes()}
    else:
        # Convert chain format in the input label format to internal single-node
        # coordinate format. Target nodes absent from the (defective) target are allowed.
        working_embedding = _convert_initial_embedding(
            embedding,
            _family_geometry(source.graph["family"], m),
            tp,
            t,
            source_to_coordinate,
            target_to_coordinate,
        )

    if yield_type == "node":
        max_num_yielded = source.number_of_nodes()
        num_yielded = sum(
            _target.has_node(working_embedding[n]) for n in source_nodes if n in working_embedding
        )
    else:
        max_num_yielded = source.number_of_edges()
        num_yielded = sum(
            _target.has_edge(working_embedding[n1], working_embedding[n2])
            for n1, n2 in _source.edges()
            if n1 in working_embedding and n2 in working_embedding
        )

    full_yield = max_num_yielded == num_yielded
    starting_yield = num_yielded
    starting_embedding = dict(working_embedding)

    if not full_yield:
        supplement = search_strategy == "by_rail_then_node"

        if search_strategy == "by_quotient_rail" or supplement:
            working_embedding = _rail_search(
                source=_source,
                target=_target,
                embedding=working_embedding,
                # if search_strategy is by_rail_then_node, we expand boundary search only in the
                # node search, and disable it in the rail search:
                expand_boundary_search=((not supplement) and expand_boundary_search),
                ksymmetric=ksymmetric,
                yield_type=yield_type,
            )
            if supplement:
                working_embedding = _node_search(
                    source=_source,
                    target=_target,
                    embedding=working_embedding,
                    expand_boundary_search=expand_boundary_search,
                    ksymmetric=False,
                    yield_type=yield_type,
                )
        elif search_strategy == "by_quotient_node":
            working_embedding = _node_search(
                source=_source,
                target=_target,
                embedding=working_embedding,
                expand_boundary_search=expand_boundary_search,
                ksymmetric=ksymmetric,
                yield_type=yield_type,
            )

        if yield_type == "node":
            num_yielded = sum(
                _target.has_node(working_embedding[n])
                for n in source_nodes
                if n in working_embedding
            )
        else:
            num_yielded = sum(
                _target.has_edge(working_embedding[n1], working_embedding[n2])
                for n1, n2 in _source.edges()
                if n1 in working_embedding and n2 in working_embedding
            )
        full_yield = max_num_yielded == num_yielded

        if num_yielded < starting_yield:
            # The greedy proxy scores can fail to improve the exact objective (e.g. when the source
            # is not pristine), in which case the starting embedding is returned.
            working_embedding = starting_embedding
            num_yielded = starting_yield
            full_yield = max_num_yielded == num_yielded

    # If there are unfeasible mappings to target nodes, the final working_embedding might contain
    # entries that map to non-existent target nodes. We prune those out before returning the final
    # embedding:
    pruned_embedding = {
        to_source(k): to_target(v)
        for k, v in working_embedding.items()
        if k in source_nodes and v in _target.nodes()
    }

    # Convert to chain format for return value
    pruned_embedding = {k: (v,) for k, v in pruned_embedding.items()}

    if full_yield and yield_type != "node":
        # Pruning can drop isolated source nodes mapped to absent target nodes; they carry no
        # edges, so verify only the nodes that remain in the embedding.
        verify_embedding(
            emb=pruned_embedding, source=source.subgraph(pruned_embedding), target=target
        )

    metadata = QuotientSearchMetadata(
        max_num_yielded=max_num_yielded,
        starting_num_yielded=starting_yield,
        final_num_yielded=num_yielded,
    )
    return pruned_embedding, metadata
