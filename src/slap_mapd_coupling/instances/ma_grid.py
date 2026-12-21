"""Layout "ma_grid": the open grid of Ma et al. (2017) with the warehouse roles of this thesis.

A side test, not a model change. The warehouses of every fleet (graph v2) hang each workstation,
dock and slot off the aisles by one edge, so a workstation is a dead end with one door. This layout
keeps every rule of the environment and changes only the graph. It takes the 21 x 35 four-neighbour
grid of Ma et al. (``benchmarks.ma2017.MA2017_MAP``, 635 open cells) and puts the roles on its cells,
so that no role vertex is a leaf:

- the shelf blocks stay blocked cells, as in Ma et al.
- the workstations (delivery) stand on the bottom wall row, no two next to each other, so each has
  three open neighbours. The row above them is kept free of slots, so it stays a walkway.
- the docks (receiving) stand on the left wall column, no two next to each other.
- the slots (storage) are drawn from the endpoint strips beside the shelf blocks.
- the parking vertices (non-task endpoints) are drawn from the cells Ma et al. start agents on.

Every draw comes from the seed, so a seed is one warehouse, as in graph v2 (``warehouse_per_seed``).
With ``workstations_per_section`` above one, the workstations are grouped by their place along
the wall, neighbours together, and a group is a section of SKUs (A77).

The graph is well-formed or the constructor of ``WarehouseGraph`` refuses it. A draw it refuses
(a pocket of cells that only other endpoints lead to) is drawn again from the seed, attempt by
attempt, as graph v1 does with its topologies, and a seed that never gives one raises. Parking is
kept off the column next to the docks, which makes that rare.
"""

from __future__ import annotations

import random
from collections import Counter
from typing import Sequence

from slap_mapd_coupling.core.graph import Edge, Vertex, VertexId, VertexRole, WarehouseGraph
from slap_mapd_coupling.instances.generator import (
    GeneratedInstance,
    GeneratorParams,
    InstanceGenerationError,
)
from slap_mapd_coupling.instances.grid import BLOCKED, START, TASK_ENDPOINT, parse_map

# The display distance between neighbouring cells, the one of graph v2.
_SPACING = 1.5
# Columns of the aisle index. The section arm cuts zones by aisle, and a grid has none, so
# neighbouring columns share a band.
_BAND_WIDTH = 4

Cell = tuple[int, int]
# Draws of the roles tried for one seed before the layout is called infeasible.
_MAX_ATTEMPTS = 25


def _spaced(rng: random.Random, wall: Sequence[Cell], count: int, what: str) -> list[Cell]:
    """`count` cells of a wall, given in order along it, no two next to each other.

    Sorted draws of `count` from the first len(wall) - count + 1 places, the i-th moved up by i,
    leave a gap of at least one cell, so a wall that has room always gives them."""
    if count > (len(wall) + 1) // 2:
        raise InstanceGenerationError(
            f"ma_grid: cannot place {count} {what} with no two next to each other, "
            f"the wall holds {(len(wall) + 1) // 2}."
        )
    places = sorted(rng.sample(range(len(wall) - count + 1), count))
    return [wall[place + i] for i, place in enumerate(places)]


def build_ma_grid(params: GeneratorParams) -> GeneratedInstance:
    """The warehouse of one seed on the grid of Ma et al. (2017)."""
    # The map is read here and not at import, since benchmarks.ma2017 builds on the environment.
    from slap_mapd_coupling.benchmarks.ma2017 import MA2017_MAP

    rows = parse_map(MA2017_MAP)
    last = ""
    for attempt in range(_MAX_ATTEMPTS):
        # Attempt 0 draws from the stream of the seed alone, so a seed that works first time
        # does not depend on how many attempts the others needed.
        rng = random.Random(
            f"{params.seed}:ma_grid" if attempt == 0 else f"{params.seed}:{attempt}:ma_grid"
        )
        try:
            return _draw(params, rows, rng)
        except ValueError as error:
            if "endpoint-safe" not in str(error):
                raise
            last = str(error)
    raise InstanceGenerationError(
        f"ma_grid, seed {params.seed}: none of {_MAX_ATTEMPTS} draws of the roles was "
        f"well-formed (last: {last})."
    )


def _draw(params: GeneratorParams, rows: tuple[str, ...], rng: random.Random) -> GeneratedInstance:
    """One draw of the roles from `rng`. Raises if the graph is not endpoint-safe."""
    height, width = len(rows), len(rows[0])
    assert params.num_storage_vertices is not None

    strip = [(r, c) for r in range(height) for c in range(width) if rows[r][c] == TASK_ENDPOINT]
    starts = [(r, c) for r in range(height) for c in range(width) if rows[r][c] == START]
    workstations = _spaced(
        rng,
        [(height - 1, c) for c in range(1, width - 1)],
        params.num_delivery_vertices,
        "workstations on the bottom wall",
    )
    docks = _spaced(
        rng,
        [(r, 0) for r in range(1, height - 1)],
        params.num_receiving_vertices,
        "docks on the left wall",
    )
    taken = set(workstations) | set(docks)
    # The row above the workstation row stays free of slots, or the row cut off the workstations.
    slot_cells = [cell for cell in strip if cell not in taken and cell[0] != height - 2]
    if len(slot_cells) < params.num_storage_vertices:
        raise InstanceGenerationError(
            f"ma_grid: {params.num_storage_vertices} slots do not fit {len(slot_cells)} cells."
        )
    slots = set(rng.sample(slot_cells, params.num_storage_vertices))
    # Not the column next to the docks, or two docks and two parking vertices can close a pocket.
    parking_cells = [cell for cell in starts if cell not in taken and cell[1] != 1]
    if len(parking_cells) < params.num_endpoints:
        raise InstanceGenerationError(
            f"ma_grid: {params.num_endpoints} parking vertices do not fit {len(parking_cells)} cells."
        )
    parking = set(rng.sample(parking_cells, params.num_endpoints))

    roles: dict[Cell, VertexRole] = {}
    for r in range(height):
        for c in range(width):
            if rows[r][c] == BLOCKED:
                continue
            cell = (r, c)
            if cell in workstations:
                roles[cell] = VertexRole(delivery=True)
            elif cell in docks:
                roles[cell] = VertexRole(receiving=True)
            elif cell in slots:
                roles[cell] = VertexRole(storage=True)
            elif cell in parking:
                roles[cell] = VertexRole(endpoint=True)
            else:
                roles[cell] = VertexRole()
    ids: dict[Cell, VertexId] = {cell: i for i, cell in enumerate(roles)}

    # A section is a group of neighbouring workstations along the wall, named by the smallest id.
    section: dict[VertexId, VertexId] = {}
    per_section = params.workstations_per_section
    if per_section > 1:
        ordered = sorted(workstations, key=lambda cell: cell[1])
        for start in range(0, len(ordered), per_section):
            members = [ids[cell] for cell in ordered[start : start + per_section]]
            section.update({v: min(members) for v in members})

    vertices = {
        ids[cell]: Vertex(id=ids[cell], role=role, section=section.get(ids[cell]))
        for cell, role in roles.items()
    }
    edges = tuple(
        Edge(source=ids[cell], target=ids[(cell[0] + dr, cell[1] + dc)], cost=params.default_edge_cost)
        for cell in roles
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
        if (cell[0] + dr, cell[1] + dc) in roles
    )
    graph = WarehouseGraph(vertices=vertices, edges=edges, wait_cost=params.wait_cost)

    bands = {ids[cell]: cell[1] // _BAND_WIDTH for cell in roles}
    band_sizes = Counter(bands.values())
    return GeneratedInstance(
        layout="ma_grid",
        graph=graph,
        positions={ids[cell]: (cell[1] * _SPACING, cell[0] * _SPACING) for cell in roles},
        aisle_index=bands,
        aisle_lengths=tuple(band_sizes[band] for band in sorted(band_sizes)),
        cross_aisle_rows=(),
        num_transit_vertices=sum(not role.is_task_endpoint for role in roles.values()),
    )
