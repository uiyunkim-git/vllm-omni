"""central's orphaned-network-namespace check (see netns_watchdog_loop)."""

import pytest

pytestmark = pytest.mark.unit

HEADER = "Iface\tDestination\tGateway \tFlags\tRefCnt\tUse\tMetric\tMask\t\tMTU\tWindow\tIRTT\n"


def _table(tmp_path, body):
    p = tmp_path / "route"
    p.write_text(HEADER + body)
    return str(p)


def test_default_route_present(central_main, tmp_path):
    t = _table(tmp_path,
               "eth0\t00000000\t010012AC\t0003\t0\t0\t0\t00000000\t0\t0\t0\n"
               "eth0\t000012AC\t00000000\t0001\t0\t0\t0\t0000FFFF\t0\t0\t0\n")
    assert central_main.has_default_route(t)


def test_orphaned_namespace_has_no_routes(central_main, tmp_path):
    # What central saw on 2026-12-08: lo only, an empty route table.
    assert not central_main.has_default_route(_table(tmp_path, ""))


def test_subnet_route_alone_is_not_enough(central_main, tmp_path):
    t = _table(tmp_path, "eth0\t000012AC\t00000000\t0001\t0\t0\t0\t0000FFFF\t0\t0\t0\n")
    assert not central_main.has_default_route(t)


def test_unreadable_table_never_kills_central(central_main, tmp_path):
    assert central_main.has_default_route(str(tmp_path / "missing"))
