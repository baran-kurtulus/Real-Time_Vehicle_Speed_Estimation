import pytest

from vse.config import load_config, speed_config, violation_config


def test_default_config_maps_to_module_configs():
    conf = load_config()
    sc = speed_config(conf["speed"])
    assert sc.zone == "measure" and sc.method == "regression"
    assert set(sc.lane_scale) == {1, 2, 3}
    assert sc.factor(2) == pytest.approx(conf["speed"]["lane_scale"][1] * conf["speed"]["scale"])
    vc = violation_config(conf["violations"])
    assert vc.limit_kmh == conf["violations"]["limit_kmh"]


def test_overrides_and_defaults():
    vc = violation_config({}, limit=50, tolerance=2)
    assert vc.threshold() == pytest.approx(52)
    sc = speed_config({"lane_scale": {1: 1.1}})
    assert sc.factor(1) == pytest.approx(1.1) and sc.factor(3) == 1.0
