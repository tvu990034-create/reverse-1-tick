import numpy as np

from reverse_tick.engine import TickDirectionalEngine


def test_engine_emits_one_prediction_for_every_tick_including_cold_start():
    engine = TickDirectionalEngine(min_training_rows=10)
    prediction, diagnostics = engine.fit_predict(
        np.empty((0, 3), dtype=np.float32), np.empty(0, dtype=np.int8),
        np.ones((5, 3), dtype=np.float32), training_cutoff_ns=123,
    )
    assert len(prediction) == 5
    assert set(prediction.tolist()) == {0}
    assert diagnostics.model == "cold_start_flat"


def test_engine_returns_only_up_down_flat():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(300, 4)).astype(np.float32)
    y = np.where(x[:, 0] > 0, 1, -1).astype(np.int8)
    prediction, _ = TickDirectionalEngine(min_training_rows=30).fit_predict(
        x[:250], y[:250], x[250:], training_cutoff_ns=999,
    )
    assert len(prediction) == 50
    assert set(prediction.tolist()).issubset({-1, 0, 1})
