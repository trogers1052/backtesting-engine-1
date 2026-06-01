"""Tests for ProfileManager (validation/universal/profiles.py).

The psycopg2 connection is replaced with an in-memory fake so the SQL
branching / row transforms are exercised without a real DB.
"""
from unittest.mock import MagicMock, patch

import pytest

from backtesting.validation.universal.models import (
    GateResult,
    SymbolResult,
    ValidationReport,
)
from backtesting.validation.universal.profiles import ProfileManager


class FakeCursor:
    """Minimal cursor supporting context-manager + fetch overrides."""

    def __init__(self, fetchone=None, fetchall=None, rowcount=0):
        self._fetchone = fetchone
        self._fetchall = fetchall if fetchall is not None else []
        self.rowcount = rowcount
        self.executed = []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params=None):
        self.executed.append((sql, params))

    def fetchone(self):
        return self._fetchone

    def fetchall(self):
        return self._fetchall


class FakeConn:
    def __init__(self, cursor):
        self._cursor = cursor
        self.closed = False
        self.committed = False
        self.rolledback = False

    def cursor(self, cursor_factory=None):
        return self._cursor

    def commit(self):
        self.committed = True

    def rollback(self):
        self.rolledback = True

    def close(self):
        self.closed = True


@pytest.fixture
def pm():
    return ProfileManager()


def _bt(total_return=0.12, total_trades=20, win_rate=0.6, sharpe=1.2,
        pf=2.0, dd=5.0):
    return MagicMock(
        total_return=total_return, total_trades=total_trades, win_rate=win_rate,
        sharpe_ratio=sharpe, profit_factor=pf, max_drawdown_pct=dd,
    )


def test_compute_config_hash_deterministic():
    h1 = ProfileManager.compute_config_hash("mining")
    h2 = ProfileManager.compute_config_hash("mining")
    assert h1 == h2
    assert len(h1) == 16
    # Different sectors -> different hashes
    assert ProfileManager.compute_config_hash("tech") != h1


def test_close_is_safe(pm):
    pm.close()  # no connection yet -> no-op
    pm._conn = FakeConn(FakeCursor())
    pm.close()
    assert pm._conn.closed


def test_has_profile_true_false(pm):
    cur = FakeCursor(fetchone=(1,))
    pm._conn = FakeConn(cur)
    assert pm.has_profile("AEM") is True

    cur2 = FakeCursor(fetchone=None)
    pm._conn = FakeConn(cur2)
    assert pm.has_profile("ZZZ") is False


def test_is_stale_no_row(pm):
    pm._conn = FakeConn(FakeCursor(fetchone=None))
    assert pm.is_stale("AEM", "mining") is True


def test_is_stale_compares_hash(pm):
    current = ProfileManager.compute_config_hash("mining")
    pm._conn = FakeConn(FakeCursor(fetchone=(current,)))
    assert pm.is_stale("AEM", "mining") is False

    pm._conn = FakeConn(FakeCursor(fetchone=("deadbeef",)))
    assert pm.is_stale("AEM", "mining") is True


def test_delete_symbol_returns_rowcount(pm):
    pm._conn = FakeConn(FakeCursor(rowcount=3))
    assert pm.delete_symbol("AEM") == 3
    assert pm._conn.committed


def test_promote_jv(pm):
    pm._conn = FakeConn(FakeCursor(rowcount=1))
    assert pm.promote_jv("AEM", "mining_core_3") is True

    pm._conn = FakeConn(FakeCursor(rowcount=0))
    assert pm.promote_jv("AEM", "nope") is False


def test_get_known_combos_none(pm):
    pm._conn = FakeConn(FakeCursor(fetchall=[]))
    assert pm.get_known_combos("AEM") is None


def test_get_known_combos_transforms_rows(pm):
    rows = [
        {"combo_name": "c1", "rules": ["r1", "r2"], "tier": "varsity"},
        {"combo_name": "c2", "rules": ["r3"], "tier": "jv"},
    ]
    pm._conn = FakeConn(FakeCursor(fetchall=rows))
    combos = pm.get_known_combos("AEM")
    assert combos == [("c1", {"rules": ["r1", "r2"]}), ("c2", {"rules": ["r3"]})]


def test_get_winning_configs_none(pm):
    pm._conn = FakeConn(FakeCursor(fetchall=[]))
    assert pm.get_winning_configs("AEM") is None


def test_get_winning_configs_parses_kwargs(pm):
    rows = [
        {"label": "best", "rules": ["r1"], "kwargs": '{"profit_target": 0.1}'},
        {"label": "second", "rules": ["r2"], "kwargs": {"profit_target": 0.07}},
    ]
    pm._conn = FakeConn(FakeCursor(fetchall=rows))
    configs = pm.get_winning_configs("AEM")
    assert configs[0][0] == "best"
    assert configs[0][1]["profit_target"] == 0.1
    assert configs[0][1]["rules"] == ["r1"]
    # dict kwargs left as-is
    assert configs[1][1]["profit_target"] == 0.07


def test_list_profiles(pm):
    rows = [{"symbol": "AEM", "best_sharpe": 1.5}]
    pm._conn = FakeConn(FakeCursor(fetchall=rows))
    assert pm.list_profiles() == rows


def test_save_profile_varsity_and_jv(pm):
    cur = FakeCursor(rowcount=1)
    pm._conn = FakeConn(cur)

    report = ValidationReport(
        label="mining_core_3 config",
        kwargs={"rules": ["commodity_breakout", "death_cross"], "profit_target": 0.1},
        backtest=_bt(),
        gates=[GateResult("Bootstrap", True, "edge")],
    )
    # A combo result that qualifies for JV (>=5 trades, sharpe>=0, not in varsity)
    jv_kwargs = {"rules": ["seasonality"], "profit_target": 0.08}
    jv_result = _bt(total_trades=10, sharpe=0.5)
    # A combo result that does NOT qualify (too few trades)
    weak_kwargs = {"rules": ["dollar_weakness"]}
    weak_result = _bt(total_trades=2, sharpe=0.5)

    sr = SymbolResult(
        symbol="AEM",
        sector="mining",
        validated_reports=[report],
        combo_results=[
            ("mining_jv_2", jv_kwargs, jv_result),
            ("mining_weak", weak_kwargs, weak_result),
            # combo_name already in varsity -> skipped
            ("mining_core_3", {"rules": []}, _bt(total_trades=10)),
        ],
        individual_results=[("x", {}, _bt())],
        sweep_results=[("s", {}, _bt())],
        recommendation="deploy",
    )
    saved = pm.save_profile(sr)
    # 1 varsity + 1 jv = 2
    assert saved == 2


def test_upsert_profile_handles_db_error(pm):
    class BoomCursor(FakeCursor):
        def execute(self, sql, params=None):
            raise RuntimeError("db down")

    conn = FakeConn(BoomCursor())
    ok = pm._upsert_profile(
        conn, "AEM", "mining", "hash", "full", "varsity",
        "label", "combo", ["r1"], {"profit_target": 0.1},
    )
    assert ok is False
    assert conn.rolledback
