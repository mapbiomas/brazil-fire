"""M4 live network view (M4_netviz): snapshots, SVG and the training panel."""
import os
import sys
import unittest

import numpy as np

CORE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src', 'fire_catalog', 'core'))
sys.path.insert(0, CORE)

import M4_netviz as nv  # noqa: E402
from M4_algorithms_dnn import _accepts_snapshot  # noqa: E402


def fake_snapshot(step=100, seed=0, layers=(3, 7, 14, 7, 1)):
    rng = np.random.default_rng(seed)
    n = 40
    y = np.array([0, 1] * (n // 2))
    acts = [rng.random((n, k)) for k in layers]
    weights = [rng.normal(size=(a, b)) for a, b in zip(layers[:-1], layers[1:])]
    return nv.make_snapshot(step, 1000, layers, ["nir", "swir2", "nbr"], weights, acts, acts[-1][:, 0], y)


HISTORY = {"steps": [100, 200], "loss": [0.6, 0.4], "acc": [0.7, 0.8], "val_acc": [0.68, 0.79]}


class SnapshotTests(unittest.TestCase):
    def test_activations_are_split_by_class(self):
        snap = fake_snapshot()
        self.assertEqual([len(a) for a in snap["act_fire"]], [3, 7, 14, 7, 1])
        self.assertEqual(len(snap["weights"]), 4)

    def test_round_trip_through_npz_keys(self):
        snap = fake_snapshot()
        data = {"y_true": snap["y_true"], "preds_1": snap["preds"], **nv.snapshot_to_arrays(1, snap)}
        back = nv.snapshot_from_arrays(data, 1, inputs=snap["inputs"], history=HISTORY)
        self.assertEqual(back["layers"], snap["layers"])
        self.assertEqual(back["step"], 200)
        for a, b in zip(back["weights"], snap["weights"]):
            np.testing.assert_allclose(a, b)
        self.assertIsNone(nv.snapshot_from_arrays(data, 5))


class SvgTests(unittest.TestCase):
    def test_one_circle_per_neuron_and_input_labels(self):
        svg = nv.network_svg(fake_snapshot())
        self.assertEqual(svg.count("<title>"), 3 + 7 + 14 + 7 + 1)
        for name in ("nir", "swir2", "nbr", "P(fire)"):
            self.assertIn(name, svg)

    def test_changed_neurons_get_a_halo(self):
        svg = nv.network_svg(fake_snapshot(seed=1), previous=fake_snapshot(seed=2))
        self.assertIn(nv.BLINK, svg)
        self.assertNotIn(nv.BLINK, nv.network_svg(fake_snapshot()))

    def test_panel_has_network_curves_and_histogram(self):
        html = nv.panel_html(fake_snapshot(200), HISTORY, title="training_0001_test")
        self.assertIn("training_0001_test", html)
        self.assertIn("validation accuracy", html)
        self.assertEqual(html.count("<svg"), 3)


class CallbackTests(unittest.TestCase):
    def test_snapshot_keyword_detection(self):
        self.assertTrue(_accepts_snapshot(lambda h, e, p, y, snapshot=None: None))
        self.assertTrue(_accepts_snapshot(lambda *a, **kw: None))
        self.assertFalse(_accepts_snapshot(lambda h, e, p, y: None))


class PanelWidgetTests(unittest.TestCase):
    def test_update_then_time_travel(self):
        panel = nv.TrainingPanel(title="t")
        panel.update(fake_snapshot(100, 1), HISTORY)
        panel.update(fake_snapshot(200, 2), HISTORY)
        self.assertIn("checkpoint 2", panel.view.value)
        panel.finish()
        self.assertEqual(panel.slider.max, 1)
        panel.slider.value = 0
        self.assertIn("checkpoint 1", panel.view.value)


def _has_tf():
    try:
        import tensorflow  # noqa: F401
        return True
    except Exception:
        return False


@unittest.skipUnless(_has_tf(), "TensorFlow not installed")
class RealTrainingTests(unittest.TestCase):
    def test_training_sends_one_network_snapshot_per_checkpoint(self):
        import tempfile
        import M4_algorithms_dnn as dnn
        rng = np.random.default_rng(0)
        n = 600
        y = (rng.random(n) < .4).astype(int)
        X = np.stack([rng.normal(.05, .02, n), np.where(y, .19, .26) + rng.normal(0, .05, n)], 1)
        got = []
        from unittest.mock import patch
        patcher = patch.object(dnn, "CONFIG", {})
        patcher.start()
        self.addCleanup(patcher.stop)
        trainer = dnn.ModelTrainer(num_input=2, layers=[7, 14, 7], lr=0.001)
        trainer._bands_input = ["blue", "nir"]
        with tempfile.TemporaryDirectory() as tmp:
            trainer.train(X[:480], y[:480], X[480:], y[480:], batch_size=64, n_iters=40,
                          update_chart_fn=lambda h, e, p, t, snapshot=None: got.append(snapshot),
                          snapshot_dir=tmp)
            data = dict(np.load(os.path.join(tmp, "snapshots_data.npz")))
        self.assertEqual(len(got), 20)
        self.assertEqual(got[-1]["layers"], [2, 7, 14, 7, 1])
        self.assertEqual([w.shape for w in got[-1]["weights"]], [(2, 7), (7, 14), (14, 7), (7, 1)])
        self.assertIsNotNone(nv.snapshot_from_arrays(data, 19, ["blue", "nir"]))


if __name__ == "__main__":
    unittest.main()
