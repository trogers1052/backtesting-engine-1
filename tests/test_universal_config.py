"""Tests for the sector configuration registry (validation/universal/config.py)."""
from backtesting.validation.universal.config import (
    GENERIC_CONFIG,
    GENERIC_ENTRY_RULES,
    SECTOR_REGISTRY,
    SYMBOL_SECTORS,
    SectorConfig,
    get_sector_config,
    get_symbol_sector,
)


def test_registry_has_expected_sectors():
    for s in ["mining", "energy", "tech", "financial", "utility", "generic"]:
        assert s in SECTOR_REGISTRY
        assert isinstance(SECTOR_REGISTRY[s], SectorConfig)


def test_individual_rules_includes_generics():
    cfg = SECTOR_REGISTRY["mining"]
    rules = cfg.individual_rules
    # Sector rules + all generic entry rules
    for gr in GENERIC_ENTRY_RULES:
        assert gr in rules
    assert "commodity_breakout" in rules


def test_get_sector_config_known():
    assert get_sector_config("tech").name == "tech"


def test_get_sector_config_unknown_falls_back_to_generic():
    assert get_sector_config("does_not_exist") is GENERIC_CONFIG


def test_get_symbol_sector_known():
    info = get_symbol_sector("AEM")
    assert info["sector"] == "mining"
    assert info["sub_sector"] == "gold_miner"
    assert "name" in info and "tier" in info


def test_get_symbol_sector_unknown_returns_defaults():
    info = get_symbol_sector("ZZZZ")
    assert info == {
        "sector": "generic",
        "sub_sector": "unknown",
        "name": "ZZZZ",
        "tier": "Unknown",
    }


def test_all_mapped_symbols_reference_real_sectors():
    for sym, info in SYMBOL_SECTORS.items():
        assert info["sector"] in SECTOR_REGISTRY, f"{sym} -> {info['sector']}"
