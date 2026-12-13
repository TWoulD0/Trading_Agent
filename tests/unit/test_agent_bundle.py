"""Model bundle (plan §9.9): saves everything, and refuses to load on any mismatch."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from ai_trader.agents.bundle import (
    MANIFEST_FILE,
    MODEL_FILE,
    SCALER_FILE,
    BundleError,
    BundleSpec,
    load_bundle,
    save_bundle,
)
from ai_trader.environments.market_data import CostConfig
from ai_trader.environments.specs import AccountSpec
from ai_trader.environments.trading_env import EnvConfig, RewardConfig
from ai_trader.features.builder import V1_INPUTS
from ai_trader.features.scaler import TrainScaler
from ai_trader.risk.sizing import RiskConfig
from tests.sim_helpers import xm_spec


def _spec(**over):
    base = {"input_version": "m3-v1", "input_names": V1_INPUTS, "input_list_hash": "abc",
            "env": EnvConfig(), "risk": RiskConfig(), "costs": CostConfig(),
            "account": AccountSpec(), "symbol": xm_spec(), "data_id": "d1"}
    base.update(over)
    return BundleSpec.build(**base)


def _scaler(names=V1_INPUTS):
    n = len(names)
    return TrainScaler(columns=list(names), mean=[0.0] * n, std=[1.0] * n,
                       bounded=[False] * n, clip=5.0, fit_rows=10, fit_start_utc="a",
                       fit_end_utc="b")


@pytest.fixture
def bundle(tmp_path):
    model = tmp_path / "weights.zip"
    model.write_bytes(b"not real weights, only bytes for the hash test")
    out = tmp_path / "bundle"
    save_bundle(out, model_file=model, scaler=_scaler(), spec=_spec(),
                info={"seed": 3, "validation_scores": {"sharpe": 0.1}})
    return out


def test_bundle_round_trip_has_every_field(bundle) -> None:
    b = load_bundle(bundle, _spec())
    m = b.manifest
    assert m["info"]["seed"] == 3
    mm = m["must_match"]
    for key in ("input_version", "input_names", "input_list_hash", "account_inputs",
                "action_map", "env", "risk", "costs", "account", "symbol", "data_id"):
        assert key in mm
    assert set(m["files"]) == {MODEL_FILE, SCALER_FILE}
    assert b.scaler.columns == list(V1_INPUTS)


@pytest.mark.parametrize("change", [
    {"input_names": V1_INPUTS[:-1]},
    {"input_list_hash": "other"},
    {"input_version": "m3-v2"},
    {"data_id": "d2"},
    {"risk": RiskConfig(risk_fraction=0.005)},
    {"costs": CostConfig(slippage_points=6.0)},
    {"env": EnvConfig(reward=RewardConfig(lambda_dd=1.0))},
    {"account": AccountSpec(leverage=50.0)},
    {"symbol": replace(xm_spec(), swap_long_points=-1.0)},
])
def test_any_setup_mismatch_is_refused(bundle, change) -> None:
    with pytest.raises(BundleError, match="does not match"):
        load_bundle(bundle, _spec(**change))


@pytest.mark.parametrize("name", [MODEL_FILE, SCALER_FILE])
def test_changed_files_are_refused(bundle, name) -> None:
    path = bundle / name
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(BundleError, match="changed"):
        load_bundle(bundle, _spec())


def test_missing_file_or_other_version_is_refused(bundle) -> None:
    m = json.loads((bundle / MANIFEST_FILE).read_text())
    m["bundle_version"] = 99
    (bundle / MANIFEST_FILE).write_text(json.dumps(m))
    with pytest.raises(BundleError, match="version"):
        load_bundle(bundle, _spec())
    (bundle / MODEL_FILE).unlink()
    m["bundle_version"] = 1
    (bundle / MANIFEST_FILE).write_text(json.dumps(m))
    with pytest.raises(BundleError, match="missing"):
        load_bundle(bundle, _spec())


def test_save_refuses_a_scaler_for_other_inputs(tmp_path) -> None:
    model = tmp_path / "w.zip"
    model.write_bytes(b"x")
    with pytest.raises(BundleError):
        save_bundle(tmp_path / "b", model_file=model, scaler=_scaler(V1_INPUTS[:3]),
                    spec=_spec(), info={})
