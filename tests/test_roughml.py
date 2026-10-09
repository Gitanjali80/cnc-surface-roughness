import pytest

from roughml.data import MATERIALS, generate, theoretical_ra
from roughml.model import RoughnessModel, optimize


@pytest.fixture(scope="module")
def trained():
    return RoughnessModel(seed=0).fit(generate(800, seed=1))


def test_theoretical_ra():
    # f=0.2 mm/rev, r=0.8 mm -> 1000*0.04/25.6 = 1.5625 um
    assert theoretical_ra(0.2, 0.8) == pytest.approx(1.5625)


def test_generator_is_physical():
    df = generate(500, seed=2)
    assert (df.ra_um > 0).all()
    assert set(df.material) <= set(MATERIALS)
    # Real Ra is never far below the kinematic limit.
    assert (df.ra_um > 0.5 * theoretical_ra(df.feed, df.nose_radius)).all()


def test_accuracy_and_interval_coverage(trained):
    m = trained.evaluate(generate(1000, seed=3))
    assert m["r2"] > 0.9
    assert m["mape"] < 0.3
    assert 0.8 < m["interval_coverage"] < 0.98


def test_physics_features_help_with_small_data():
    train, test = generate(300, seed=4), generate(1000, seed=5)
    pure = RoughnessModel(physics=False).fit(train).evaluate(test)["mape"]
    phys = RoughnessModel(physics=True).fit(train).evaluate(test)["mape"]
    assert phys < pure


def test_optimizer_respects_spec(trained, tmp_path):
    p = tmp_path / "m.joblib"
    trained.save(p)
    best = optimize(RoughnessModel.load(p), 1.6, "steel_1045", 0.8, steps=12)
    assert not best.empty
    assert (best.ra_hi <= 1.6).all()
    assert best.mrr_cm3_min.is_monotonic_decreasing
