"""The arms on made-up data, and the whole step from training to the saved results."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")

from src.v1_mnist.component.p4_guided_retraining.hard_example_mining.curriculum import (  # noqa: E402
    Schedule,
)
from src.v1_mnist.component.p4_guided_retraining.hard_example_mining.order_and_exclusion import (  # noqa: E402
    stage,
)
from src.v1_mnist.component.p4_guided_retraining.hard_example_mining.order_and_exclusion.arms import (  # noqa: E402
    left_out_mask,
    make_order_exclusion_builder,
)
from src.v1_mnist.component.p4_guided_retraining.hard_example_mining.order_and_exclusion.settings import (  # noqa: E402
    OrderExclusionSettings,
    read_arms,
    read_comparisons,
)
from src.v1_mnist.component.utils import retraining_data  # noqa: E402
from src.v1_mnist.component.utils.config_files import read_yaml  # noqa: E402
from src.v1_mnist.component.utils.retraining_settings import (  # noqa: E402
    ExperimentSettings,
    TrainSettings,
)
from src.v1_mnist.tests.p4_guided_retraining.synthetic_data import (  # noqa: E402
    NUM_CLASSES,
    make_data,
)

CODE_ROOT = Path(__file__).resolve().parents[6]
CONFIG = read_yaml(CODE_ROOT / "src/v1_mnist/component/configs/curriculum_order_exclusion.yaml")
SCHEDULE = {"initial_fraction": 0.1, "step_fraction": 0.1, "step_epochs": 1}
EPOCHS = 4


def _settings(folder: Path) -> OrderExclusionSettings:
    """The real arms and comparisons with a 4-epoch recipe and two seeds, writing to ``folder``."""
    protocol, config = folder / "protocol.md", folder / "config.yaml"
    protocol.write_text("rules", encoding="utf-8")
    config.write_text("arms", encoding="utf-8")
    arms = read_arms(CONFIG["arms"], {"proposal"})
    empty = SimpleNamespace()
    experiment = ExperimentSettings(
        section="curriculum_order_exclusion", config_path=config, run_id="run", output_dir=folder / "run",
        seeds=(1, 2), device="cpu",
        train=TrainSettings(epochs=EPOCHS, lr=0.001, weight_decay=0.0, step_size=10, gamma=0.1, batch_size=32,
                            num_classes=NUM_CLASSES),
        arms=arms, options={"schedules": {"proposal": SCHEDULE}}, data_root=folder, cnn_checkpoint=folder,
        embeddings_dir=folder, pool_dir=folder, bootstrap_resamples=1, bootstrap_seed=1, macro_f1_guard=None,
        damage_tolerance=0.0, protocol_path=protocol, stamp_path=folder, som_config="", analysis=empty,  # type: ignore[arg-type]
    )
    return OrderExclusionSettings(experiment, "exploratory",
                                  read_comparisons(CONFIG["comparisons"], {a.name for a in arms}), folder / "figures")


def test_each_arm_changes_one_thing(tmp_path: Path) -> None:
    """Check the training amount, the images left out and the timing of every arm against standard training."""
    settings, data = _settings(tmp_path), make_data()
    build = make_order_exclusion_builder(settings)
    plans = {arm.name: build(arm, data, 1) for arm in settings.experiment.arms}
    images = len(data.train.labels)
    for name, plan in plans.items():
        assert [len(plan.epoch_indices(e)) for e in range(EPOCHS)] == [images] * EPOCHS, name
    left_out = left_out_mask(data, Schedule(**SCHEDULE), EPOCHS, 1)
    assert not (left_out & ~data.som_pool).any() and left_out.sum() == 7   # 12 pool images, 5 reached
    for name in ("order_only", "order_only_random"):
        info = plans[name].info
        assert (info["images_left_out"], info["times_shown_min"], info["times_shown_max"]) == (0, EPOCHS, EPOCHS)
        assert info["chosen_images"] == 12
        assert info["chosen_images_shown_by_epoch"] == sorted(info["chosen_images_shown_by_epoch"])
    for name in ("exclusion_only", "exclusion_only_random"):
        assert plans[name].info["images_left_out"] == 7
    shown = np.concatenate([plans["exclusion_only"].epoch_indices(e) for e in range(EPOCHS)])
    assert not left_out[shown].any()


def test_random_controls_copy_the_class_mix_and_change_with_the_seed(tmp_path: Path) -> None:
    """Check that a random arm differs from its SOM arm only in which images are chosen."""
    settings, data = _settings(tmp_path), make_data()
    build = make_order_exclusion_builder(settings)
    arms = {arm.name: arm for arm in settings.experiment.arms}
    for name in ("order_only", "exclusion_only"):
        som, control = build(arms[name], data, 1), build(arms[f"{name}_random"], data, 1)
        assert som.info["chosen_images_by_class"] == control.info["chosen_images_by_class"]
        assert som.info.get("chosen_images_shown_by_epoch") is not None
        again, other = build(arms[f"{name}_random"], data, 1), build(arms[f"{name}_random"], data, 2)
        assert np.array_equal(control.epoch_indices(0), again.epoch_indices(0))
        assert not np.array_equal(control.epoch_indices(0), other.epoch_indices(0))


def test_the_step_trains_compares_and_never_overwrites(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the whole step on made-up images: train, continue, compare, save, refuse a second time."""
    settings = _settings(tmp_path)
    monkeypatch.setattr(retraining_data, "load_retraining_data", lambda *_: make_data())
    with pytest.raises(FileNotFoundError):
        stage.summarise_run(settings)
    assert stage.train_arms(settings, tmp_path, ["standard"], [1]) == 1
    assert stage.train_arms(settings, tmp_path) == 9   # the finished run is kept
    results = stage.summarise_run(settings)
    assert (results["test_used"], results["split"], results["status"]) == (False, "val", "exploratory")
    assert [(c["arm"], c["minus"]) for c in results["comparisons"]][:2] == [
        ("order_only", "standard"), ("exclusion_only", "standard")]
    saved = json.loads(settings.results_path.read_text(encoding="utf-8"))
    assert saved["protocol_sha256"] == settings.fingerprints()["protocol_sha256"]
    record = json.loads(settings.experiment.metrics_path("order_only", 1).read_text(encoding="utf-8"))
    assert saved["arms"]["order_only"]["overall_error"]["per_seed"][0] == pytest.approx(
        1 - record["history"][-1]["val_accuracy"])
    assert (settings.experiment.tables_dir / "comparisons.csv").is_file()
    assert [p.suffix for p in (settings.figures_dir / "pdf").iterdir()] == [".pdf"]
    with pytest.raises(FileExistsError):
        stage.summarise_run(settings)
    with pytest.raises(FileExistsError):
        stage.train_arms(settings, tmp_path)


def test_changed_rules_stop_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that runs made under different versions of the protocol are never mixed."""
    settings = _settings(tmp_path)
    monkeypatch.setattr(retraining_data, "load_retraining_data", lambda *_: make_data())
    stage.train_arms(settings, tmp_path, ["standard"], [1])
    settings.experiment.protocol_path.write_text("other rules", encoding="utf-8")
    with pytest.raises(RuntimeError, match="protocol_sha256"):
        stage.train_arms(settings, tmp_path)
    with pytest.raises(RuntimeError, match="protocol_sha256"):
        stage.summarise_run(settings)
