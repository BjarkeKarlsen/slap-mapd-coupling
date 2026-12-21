"""Layout "ma_grid" (instances/ma_grid.py): the open grid of Ma et al. (2017) with the roles of this
thesis on it, so that no workstation, dock or slot is a dead end. Well-formed or refused.
"""

import pytest

from slap_mapd_coupling.instances.generator import (
    GeneratorParams,
    InstanceGenerationError,
    generate_instance,
)
from slap_mapd_coupling.instances.validation import check_connectivity, check_well_formedness

FLEET = 16


def settings(seed: int = 0, **changes) -> dict:
    base = {
        "layout": "ma_grid",
        "num_delivery_vertices": 8,
        "num_receiving_vertices": 8,
        "num_storage_vertices": 80,
        "workstations_per_section": 4,
        "one_way_fraction": 0.0,
        "num_endpoints": FLEET,
        "wait_cost": 0.2,
        "seed": seed,
    }
    return {**base, **changes}


def build(seed: int = 0, **changes):
    return generate_instance(GeneratorParams(**settings(seed, **changes)))


def neighbours(graph, vertex):
    return {e.target for e in graph.edges if e.source == vertex}


def test_role_counts_follow_the_request():
    graph = build().graph
    roles = [v.role for v in graph.vertices.values()]
    assert len(graph.vertices) == 635
    assert sum(r.storage for r in roles) == 80
    assert sum(r.delivery for r in roles) == 8
    assert sum(r.receiving for r in roles) == 8
    assert sum(r.endpoint for r in roles) == FLEET


@pytest.mark.parametrize("seed", range(40))
def test_every_seed_is_connected_and_well_formed(seed):
    graph = build(seed).graph
    assert check_connectivity(graph).ok
    assert check_well_formedness(graph, FLEET).ok


def test_no_role_vertex_is_a_dead_end():
    for seed in range(10):
        graph = build(seed).graph
        for vertex in graph.vertices.values():
            if vertex.role.is_task_endpoint:
                assert len(neighbours(graph, vertex.id)) >= 3, (seed, vertex.id)
        stations = [v.id for v in graph.vertices.values() if v.role.delivery]
        # no two workstations are neighbours, so each keeps its three open sides
        for a in stations:
            assert not neighbours(graph, a) & set(stations)


def test_a_seed_is_one_warehouse():
    a, b, c = build(3), build(3), build(4)
    assert a.graph == b.graph and a.positions == b.positions
    assert {v.id for v in a.graph.vertices.values() if v.role.storage} != {
        v.id for v in c.graph.vertices.values() if v.role.storage
    }


def test_sections_are_neighbouring_workstations_named_by_the_smallest_id():
    graph = build(5).graph
    stations = [v for v in graph.vertices.values() if v.role.delivery]
    sections = {}
    for v in stations:
        sections.setdefault(v.section, []).append(v.id)
    assert len(sections) == 2 and all(len(m) == 4 for m in sections.values())
    assert all(name == min(members) for name, members in sections.items())
    assert all(v.section is None for v in graph.vertices.values() if not v.role.delivery)


def test_one_workstation_per_section_leaves_the_section_unset():
    graph = build(0, workstations_per_section=1).graph
    assert all(v.section is None for v in graph.vertices.values())


def test_the_instance_checks_its_own_walkable_count():
    instance = build()
    assert instance.num_transit_vertices == 635 - 112
    assert instance.layout == "ma_grid"
    assert len(set(instance.positions.values())) == len(instance.positions)


@pytest.mark.parametrize(
    "changes",
    [
        {"num_aisles": 7},
        {"num_transit_vertices": 523},
        {"num_storage_vertices": None},
        {"one_way_fraction": 0.5},
        {"random_edge_costs": True},
        {"station_placement": "rack_faces"},
        {"workstations_per_section": 3},
    ],
)
def test_settings_that_do_not_apply_are_refused(changes):
    with pytest.raises(ValueError):
        GeneratorParams(**settings(0, **changes))


def test_more_workstations_than_the_wall_holds_is_an_error():
    with pytest.raises(InstanceGenerationError):
        build(0, num_delivery_vertices=40, workstations_per_section=1)
