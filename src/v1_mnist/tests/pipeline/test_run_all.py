"""The step runners in pipeline/ list their steps in order and never overwrite results.

- run_all.py runs every runner in proposal order, and Phase 3 in the order its steps
  depend on each other (checked with --dry-run).
- The three Phase 3 runners list every step with an existing script and config, run one
  step with --only, and never overwrite a run folder that already exists.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from src.v1_mnist.component.pipeline.common import (
    CONFIG_DIR,
    P3,
    STEP_RUNNERS,
    P3Step,
    results_folder,
)
from src.v1_mnist.component.pipeline.p3_novelty_detection import (
    run_novelty_benchmark,
    run_qe_novelty_detection,
    run_u_matrix_analysis,
)
from src.v1_mnist.component.pipeline.run_all import (
    REPRODUCTION_STEPS,
    RUNNER_STEPS,
    groups,
    phase3_steps,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
RUN_ALL = REPO_ROOT / "src" / "v1_mnist" / "component" / "pipeline" / "run_all.py"
PIPELINE = REPO_ROOT / "src" / "v1_mnist" / "component" / "pipeline" / "p3_novelty_detection"
RUNNERS: dict[str, list[P3Step]] = {
    "run_qe_novelty_detection.py": run_qe_novelty_detection.STEPS,
    "run_u_matrix_analysis.py": run_u_matrix_analysis.STEPS,
    "run_novelty_benchmark.py": run_novelty_benchmark.STEPS,
}


def run_all(*args: str) -> subprocess.CompletedProcess[str]:
    """Run run_all.py as a dry run with the given arguments."""
    return subprocess.run([sys.executable, str(RUN_ALL), *args, "--dry-run"],
                          cwd=REPO_ROOT, capture_output=True, text=True, timeout=300)


def run_runner(runner: str, *args: str) -> subprocess.CompletedProcess[str]:
    """Run one pipeline runner with the given arguments."""
    return subprocess.run([sys.executable, str(PIPELINE / runner), *args],
                          cwd=REPO_ROOT, capture_output=True, text=True, timeout=300, check=False)


def flat(include_reproductions: bool) -> list[str]:
    """Return the step names in run order, as one list."""
    return [name for _, names in groups(include_reproductions) for name in names]


# ---- run_all.py: Phases 1 and 2 ----------------------------------------------


def test_dry_run_lists_every_step_in_order() -> None:
    """Check dry run lists every step in order."""
    result = run_all("--from", "data_pipeline")
    assert result.returncode == 0, result.stdout + result.stderr
    starts = [result.stdout.index(f"$ python {path.relative_to(REPO_ROOT).as_posix()}")
              for path in STEP_RUNNERS.values()]
    assert starts == sorted(starts)
    assert "run_interactive_report.py" in result.stdout


def test_from_and_to_limit_the_steps() -> None:
    """Check from and to limit the steps."""
    result = run_all("--from", "cluster_analysis", "--to", "cluster_analysis")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "run_cluster_analysis.py" in result.stdout
    assert "run_error_pattern_analysis.py" not in result.stdout
    assert "run_interactive_report.py" not in result.stdout


def test_from_after_to_is_refused() -> None:
    """Check that from after to is refused."""
    result = run_all("--from", "error_pattern_analysis", "--to", "cluster_analysis")
    assert result.returncode != 0
    assert "--from must not come after --to" in result.stderr


# ---- run_all.py: Phase 3 order -----------------------------------------------


def test_every_phase3_step_is_planned_exactly_once() -> None:
    """Check that every phase3 step is planned exactly once."""
    planned = flat(include_reproductions=True)
    every_step = [step.name for steps in RUNNER_STEPS.values() for step in steps]
    assert sorted(planned) == sorted(every_step)
    assert len(planned) == len(set(planned))


def test_reproduction_steps_are_left_out_by_default() -> None:
    """Check that reproduction steps are left out by default."""
    assert not REPRODUCTION_STEPS & set(flat(include_reproductions=False))
    assert REPRODUCTION_STEPS <= set(flat(include_reproductions=True))


def test_steps_come_after_the_steps_whose_results_they_read() -> None:
    """Check that steps come after the steps whose results they read."""
    names = flat(include_reproductions=False)
    first = names.index("qe_novelty")
    benchmark = names.index("svhn_benchmark")
    assert first < benchmark
    for later in ("qe_threshold_sweep", "qe_umatrix_validation_figure", "proposal_gap_analysis", "svhn_som_overlay"):
        assert benchmark < names.index(later), later


def test_qe_ood_comes_before_the_benchmark_that_reproduces_it() -> None:
    """svhn_benchmark checks its QE AUROC against qe_ood's metrics (qe_reference_metrics)."""
    names = flat(include_reproductions=True)
    assert names.index("qe_ood") < names.index("svhn_benchmark")


def test_planned_steps_keep_each_runners_own_order() -> None:
    """Splitting a runner into groups must not reorder its steps."""
    for runner, steps in RUNNER_STEPS.items():
        planned = [name for r, names in groups(include_reproductions=True) if r == runner for name in names]
        assert planned == [step.name for step in steps], runner


def test_plan_builds_one_step_per_group_with_the_steps_option() -> None:
    """Check plan builds one step per group with the steps option."""
    plan = phase3_steps(dry_run=True)
    assert len(plan) == len(groups(include_reproductions=False))
    assert all("--steps" in step.args and "--dry-run" in step.args for step in plan)


def test_default_run_all_leaves_phase3_out() -> None:
    """Check default run all leaves phase3 out."""
    result = run_all()
    assert result.returncode == 0, result.stdout + result.stderr
    assert "p3_novelty_detection" not in result.stdout


def test_from_novelty_detection_runs_only_phase3_in_order() -> None:
    """Check from novelty detection runs only phase3 in order."""
    result = run_all("--from", "novelty_detection")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "run_som_nnsom_training.py" not in result.stdout
    assert "run_interactive_report.py" not in result.stdout
    starts = [result.stdout.index(f"$ python src/v1_mnist/component/pipeline/p3_novelty_detection/{runner}")
              for runner, _ in groups(include_reproductions=False)[:2]]
    assert starts == sorted(starts)
    assert "qe_threshold_sweep" in result.stdout and "svhn_som_overlay" in result.stdout
    assert "--steps qe_ood" not in result.stdout


def test_with_reproductions_adds_the_three_historical_steps() -> None:
    """Check that with reproductions adds the three historical steps."""
    result = run_all("--from", "novelty_detection", "--with-reproductions")
    assert result.returncode == 0, result.stdout + result.stderr
    for name in REPRODUCTION_STEPS:
        assert name in result.stdout


def test_to_novelty_detection_builds_the_report_before_phase3() -> None:
    """Check to novelty detection builds the report before phase3."""
    result = run_all("--from", "error_pattern_analysis", "--to", "novelty_detection")
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.index("run_interactive_report.py") < result.stdout.index("p3_novelty_detection")


def test_runner_refuses_only_and_steps_together() -> None:
    """Check that runner refuses only and steps together."""
    result = subprocess.run(
        [sys.executable, str(PIPELINE / "run_qe_novelty_detection.py"), "--only", "qe_novelty", "--steps", "qe_ood"],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=300, check=False)
    assert result.returncode != 0
    assert "use --only or --steps, not both" in result.stderr


# ---- the Phase 3 runners ------------------------------------------------------


@pytest.mark.parametrize("runner", RUNNERS)
def test_every_step_has_a_script_and_a_config(runner: str) -> None:
    """Check that every step has a script and a config."""
    for step in RUNNERS[runner]:
        assert (P3 / step.script).is_file(), step.script
        assert (REPO_ROOT / CONFIG_DIR / step.config).is_file(), step.config


@pytest.mark.parametrize("runner", RUNNERS)
def test_step_names_are_unique(runner: str) -> None:
    """Check that step names are unique."""
    names = [step.name for step in RUNNERS[runner]]
    assert len(names) == len(set(names))


@pytest.mark.parametrize("runner", RUNNERS)
def test_runner_dry_run_lists_every_step_in_order(runner: str) -> None:
    """Check runner dry run lists every step in order."""
    result = run_runner(runner, "--dry-run")
    assert result.returncode == 0, result.stdout + result.stderr
    starts = [result.stdout.index(f"] {step.label}") for step in RUNNERS[runner]]
    assert starts == sorted(starts)
    assert "Dry run finished." in result.stdout


@pytest.mark.parametrize("runner", RUNNERS)
def test_only_runs_one_step(runner: str) -> None:
    """Check only runs one step."""
    steps = RUNNERS[runner]
    result = run_runner(runner, "--only", steps[0].name, "--dry-run")
    assert result.returncode == 0, result.stdout + result.stderr
    assert steps[0].label in result.stdout
    assert all(step.label not in result.stdout for step in steps[1:])


@pytest.mark.parametrize("runner", RUNNERS)
def test_unknown_step_is_refused(runner: str) -> None:
    """Check that unknown step is refused."""
    result = run_runner(runner, "--only", "not_a_step")
    assert result.returncode != 0
    assert "invalid choice" in result.stderr


def test_config_needs_only() -> None:
    """Check that config needs only."""
    result = run_runner("run_u_matrix_analysis.py", "--config", "other.yaml")
    assert result.returncode != 0
    assert "--config needs --only" in result.stderr


def test_results_folder_is_output_folder_plus_run_id(tmp_path: Path) -> None:
    """Check that results folder is output folder plus run ID."""
    plain = tmp_path / "plain.yaml"
    plain.write_text(yaml.safe_dump({"run_id": "run_a", "output_root": str(tmp_path / "out")}))
    nested = tmp_path / "nested.yaml"
    nested.write_text(yaml.safe_dump({"ood_datasets": [{"run_id": "run_b"}], "output_dir": str(tmp_path / "out")}))
    unnamed = tmp_path / "unnamed.yaml"
    unnamed.write_text(yaml.safe_dump({"seed": 42}))
    assert results_folder(plain) == tmp_path / "out" / "run_a"
    assert results_folder(nested) == tmp_path / "out" / "run_b"
    assert results_folder(unnamed) is None


def _phase3_run(tmp_path: Path, recorded: bool) -> tuple[P3Step, Path]:
    """The first QE step's config in a dataset folder of its own, with its run folder already made."""
    step = RUNNERS["run_qe_novelty_detection.py"][0]
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / step.config).write_text(
        yaml.safe_dump({"run_id": "run_a", "output_root": str(tmp_path / "out")}))
    folder = tmp_path / "out" / "run_a"
    folder.mkdir(parents=True)
    if recorded:
        (folder / "run_complete.json").write_text("{}")
    return step, tmp_path / "configs"


def test_existing_results_are_never_overwritten(tmp_path: Path) -> None:
    """Check that existing results are never overwritten."""
    step, configs = _phase3_run(tmp_path, recorded=True)
    result = run_runner("run_qe_novelty_detection.py", "--only", step.name, "--config", str(configs / step.config))
    assert result.returncode != 0
    assert "never overwritten" in result.stdout + result.stderr


def test_a_recorded_phase3_run_is_skipped(tmp_path: Path) -> None:
    """Check that a recorded phase3 run is skipped."""
    step, configs = _phase3_run(tmp_path, recorded=True)
    result = run_runner("run_qe_novelty_detection.py", "--steps", step.name, "--config-dir", str(configs))
    assert result.returncode == 0
    assert "Skipping" in result.stdout + result.stderr


def test_a_phase3_run_folder_without_its_record_stops_the_run(tmp_path: Path) -> None:
    """The folder is made when the step starts: without a record the step may have been cut off."""
    step, configs = _phase3_run(tmp_path, recorded=False)
    result = run_runner("run_qe_novelty_detection.py", "--steps", step.name, "--config-dir", str(configs))
    assert result.returncode != 0
    assert "has no run_complete.json" in result.stdout + result.stderr
    dry = run_runner("run_qe_novelty_detection.py", "--steps", step.name, "--config-dir", str(configs), "--dry-run")
    assert dry.returncode == 0 and "a real run would stop here" in dry.stdout + dry.stderr


# Configs of the other phases (1, 2 and 4); only Phase 3 configs must belong to a Phase 3 runner.
OTHER_PHASE_CONFIGS = {
    "base.yaml", "cnn_baseline.yaml", "som.yaml", "som_10x10_robustness.yaml", "som_20x20_robustness.yaml",
    "error_pattern_baselines.yaml", "som_optuna.yaml", "retraining.yaml", "som_reanalysis.yaml",
    "novelty_after_retraining.yaml", "held_out_class_novelty.yaml",
    "som_reanalysis_msp_arm.yaml", "error_detector_budget.yaml", "feature_layer_ablation.yaml",
    "grid_comparison.yaml", "hotspot_cross_fitting.yaml", "curriculum_order_exclusion.yaml",
}
# Not a step: the shared input fingerprints.
SUPPORTING_CONFIGS = {"phase3_shared_provenance.yaml"}


def test_every_phase3_config_is_a_step_or_listed_as_supporting() -> None:
    """A new Phase 3 config must belong to a runner or a run_all study step (or be listed here)."""
    from src.v1_mnist.component.pipeline.study_steps import STUDY_STEPS

    step_configs = {step.config for steps in RUNNERS.values() for step in steps}
    study_configs = {config for step in STUDY_STEPS.values() for config in step.configs}
    on_disk = {path.name for path in (REPO_ROOT / CONFIG_DIR).glob("*.yaml")}
    missing = on_disk - OTHER_PHASE_CONFIGS - SUPPORTING_CONFIGS - step_configs - study_configs
    assert not missing, f"Configs that no Phase 3 runner uses: {sorted(missing)}"
    assert not step_configs - on_disk, "A step names a config that does not exist"


def test_a_step_never_comes_before_the_step_whose_results_it_reads() -> None:
    """svhn_score_export writes the arrays that qe_energy_knn_paired reads."""
    names = [step.name for step in run_novelty_benchmark.STEPS]
    assert names.index("svhn_score_export") < names.index("qe_energy_knn_paired")
    assert names.index("unified_novelty_benchmark") < names.index("autoencoder_scaling_diagnostic")
    for source in ("svhn_benchmark", "required_baselines_knn", "qe_msp_paired_comparison"):
        assert names.index(source) < names.index("consolidate_evidence")


def test_phase3_steps_pass_the_config_folder_on() -> None:
    """Check that phase3 steps pass the config folder on."""
    plan = phase3_steps(dry_run=True, config_dir="src/other/configs")
    for step in plan:
        position = step.args.index("--config-dir")
        assert step.args[position + 1] == "src/other/configs"


def test_config_dir_chooses_the_configs_of_every_step() -> None:
    """With --config-dir, the Phase 1 and 2 runners get that folder's cnn_baseline.yaml and som.yaml."""
    folder = "src/v1_fashion_mnist/component/configs"
    result = run_all("--config-dir", folder, "--from", "data_pipeline")
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"{folder}/cnn_baseline.yaml" in result.stdout
    assert f"{folder}/som.yaml" in result.stdout
    assert "src/v1_mnist/component/configs/" not in result.stdout


# ---- the study steps after the core Phase 2 chain -----------------------------------------------

from src.v1_mnist.component.pipeline.run_all import (  # noqa: E402
    STEP_NAMES,
    optional_steps,
    study_plan,
)
from src.v1_mnist.component.pipeline.study_steps import (  # noqa: E402
    STUDY_STEPS,
    optuna_grids,
)

FASHION_DIR = "src/v1_fashion_mnist/component/configs"


def test_steps_follow_the_proposal_order() -> None:
    """Check that steps follow the proposal order."""
    assert STEP_NAMES == [
        "data_pipeline", "cnn_baseline_training",                       # Phase 1
        "som_nnsom_training", "cluster_analysis", "error_pattern_analysis",
        "error_pattern_baselines", "error_detector_budget", "hotspot_cross_fitting",
        "grid_comparison", "som_optuna", "feature_layer_ablation",      # Phase 2
        "novelty_detection", "novelty_statements", "held_out_class_novelty",   # Phase 3
        "guided_retraining", "curriculum_order_exclusion", "guided_retraining_test",   # Phase 4
    ]


def test_the_test_step_runs_only_when_asked_for() -> None:
    """Check the test step runs only when asked for."""
    default = run_all()
    assert default.returncode == 0
    assert "guided_retraining" not in default.stdout + default.stderr
    only = run_all("--from", "guided_retraining")
    assert "guided_retraining_test" not in only.stdout + only.stderr


def test_a_step_without_its_config_is_skipped_with_a_message(tmp_path: Path) -> None:
    """Check that a step without its config is skipped with a message."""
    (tmp_path / "base.yaml").write_text("dataset:\n  name: fashion_mnist\n", encoding="utf-8")
    assert study_plan(STUDY_STEPS["held_out_class_novelty"], str(tmp_path), dry_run=True) == []


def test_study_commands_are_listed_not_run_in_a_dry_run() -> None:
    """Check that study commands are listed not run in a dry run."""
    step = STUDY_STEPS["som_optuna"]
    folder = FASHION_DIR
    commands = step.commands(folder)
    assert [c.label for c in commands][-1] == "som_optuna: summary table"
    assert all(not c.listed_only for c in commands)
    # study_plan marks them listed-only in a dry run (if the step is not finished already).
    planned = study_plan(step, folder, dry_run=True)
    assert all(c.listed_only for c in planned)


def test_optuna_grids_come_from_the_config() -> None:
    """Check that Optuna grids come from the config."""
    assert optuna_grids("src/v1_mnist/component/configs/som_optuna.yaml") == ["10x10", "15x15", "20x20"]


def test_every_study_step_passes_its_own_config() -> None:
    """Check that every study step passes its own config."""
    mnist = "src/v1_mnist/component/configs"
    assert [name for name, step in STUDY_STEPS.items() if step.missing(mnist)] == []
    for name, step in STUDY_STEPS.items():
        if step.missing(mnist):
            continue
        for command in step.commands(mnist):
            config = command.args[command.args.index("--config") + 1]
            assert config.startswith("src/v1_mnist/component/configs/"), (name, command.label)
            assert (REPO_ROOT / config).is_file(), (name, config)



def test_every_study_step_script_starts_without_pythonpath(tmp_path: Path) -> None:
    """run_all.py starts these scripts directly, so each must put the code root on its own import path."""
    mnist = "src/v1_mnist/component/configs"
    scripts = sorted({command.script for step in STUDY_STEPS.values() for command in step.commands(mnist)})
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    for script in scripts:
        result = subprocess.run([sys.executable, str(script), "--help"], cwd=tmp_path, env=env,
                                capture_output=True, text=True, check=False)
        assert result.returncode == 0, (script.name, result.stderr[-500:])


def test_phase3_step_labels_name_the_configs_dataset() -> None:
    """A Fashion-MNIST run prints Fashion-MNIST in its step names; MNIST's names are unchanged."""
    steps = ("--steps", "qe_u_matrix", "qe_umatrix_validation_figure", "--dry-run")
    fashion = run_runner("run_u_matrix_analysis.py", "--config-dir", FASHION_DIR, *steps)
    mnist = run_runner("run_u_matrix_analysis.py", *steps)
    assert fashion.returncode == 0 and mnist.returncode == 0, fashion.stderr + mnist.stderr
    assert "on Fashion-MNIST validation" in fashion.stdout and " MNIST validation" not in fashion.stdout
    assert "on MNIST validation" in mnist.stdout

def test_reproductions_are_optional_only_for_mnist() -> None:
    """Check that reproductions are optional only for MNIST."""
    assert optional_steps() == REPRODUCTION_STEPS
    assert optional_steps(FASHION_DIR) == frozenset()


def test_phase3_runner_skips_steps_whose_config_is_not_in_the_folder(tmp_path: Path) -> None:
    """Check that phase3 runner skips steps whose config is not in the folder."""
    (tmp_path / "base.yaml").write_text("dataset:\n  name: fashion_mnist\n", encoding="utf-8")
    result = run_runner("run_qe_novelty_detection.py", "--config-dir", str(tmp_path), "--dry-run")
    assert result.returncode == 0, result.stderr
    assert "not part of this dataset's study" in result.stdout + result.stderr


def test_missing_robustness_maps_are_trained_before_the_headline_map() -> None:
    """Check that missing robustness maps are trained before the headline map."""
    from src.v1_mnist.component.pipeline.run_all import robustness_maps
    for config_dir in (CONFIG_DIR, FASHION_DIR):
        todo = robustness_maps(str(config_dir), exists=lambda path: False)
        assert [Path(c).name for c in todo] == ["som_20x20_robustness.yaml", "som_10x10_robustness.yaml"]
        assert robustness_maps(str(config_dir), exists=lambda path: True) == []



# ---- a half-finished step continues where it stopped ---------------------------------------------

from src.v1_mnist.component.pipeline.common import Step  # noqa: E402
from src.v1_mnist.component.pipeline.study_steps import StudyStep  # noqa: E402


def _three_part_step(tmp_path: Path) -> StudyStep:
    """Build a study step with three marked parts and one unmarked part."""
    marks = {part: tmp_path / f"{part}.json" for part in ("pools", "check", "summary")}
    script = Path(__file__)

    def commands(_d: str) -> list[Step]:
        """Return the parts of the toy step."""
        return [Step("pools", script, done=marks["pools"]), Step("check", script, done=marks["check"]),
                Step("no marker", script), Step("summary", script, done=marks["summary"])]

    return StudyStep("toy", (), commands, lambda _d: [tmp_path / "never_finished"])


def test_a_half_finished_step_continues_at_its_first_missing_part(tmp_path: Path) -> None:
    """Check a half finished step continues at its first missing part."""
    step = _three_part_step(tmp_path)
    (tmp_path / "pools.json").write_text("{}")
    (tmp_path / "check.json").write_text("{}")
    planned = study_plan(step, str(tmp_path), dry_run=True)
    assert [c.label for c in planned] == ["no marker", "summary"]      # finished parts skipped, order kept
    assert all(c.listed_only for c in planned)


def test_a_step_with_no_part_finished_is_planned_in_full(tmp_path: Path) -> None:
    """Check that a step with no part finished is planned in full."""
    planned = study_plan(_three_part_step(tmp_path), str(tmp_path), dry_run=False)
    assert [c.label for c in planned] == ["pools", "check", "no marker", "summary"]
    assert not any(c.listed_only for c in planned)


@pytest.mark.parametrize("config_dir", ["src/v1_mnist/component/configs", FASHION_DIR])
def test_every_phase4_part_names_the_file_its_script_refuses_to_overwrite(config_dir: str) -> None:
    """Both datasets have finished Phase 4, so every part's done file exists (needs the DVC data)."""
    parts = [c for name in ("guided_retraining", "guided_retraining_test") for c in STUDY_STEPS[name].commands(config_dir)]
    if all(c.done is None for c in parts):
        pytest.skip("Phase 4 settings cannot be loaded here (Phase 1 embeddings not pulled with DVC)")
    assert [c.label for c in parts if c.done is None] == []
    assert [c.label for c in parts if not c.done.exists()] == []
    names = {c.label: c.done.name for c in parts}
    assert names["hard_example_mining"] == "results.json"
    assert names["targeted_augmentation: check"] == "augmentation_check.json"
    assert names["targeted_augmentation: summary"] == "validation_summary.json"
    assert names["targeted_augmentation: final_test"] == "test_results.json"
    assert names["curriculum_comparison: breakdown"] == "test_breakdown.json"
    assert names["som_reanalysis: analyze"] == "statements.json"
    assert names["novelty_after_retraining: compare"] == "results.json"


# ---- an interrupted step is never taken for finished ---------------------------------------------


def test_a_run_folder_without_its_final_file_is_not_finished(tmp_path: Path) -> None:
    """Run folders are made when a step starts, so only the final result file means "finished"."""
    folder = tmp_path / "run"
    folder.mkdir()                                         # the step started, then was interrupted
    step = StudyStep("toy", (), lambda _d: [Step("toy: all", Path(__file__))], lambda _d: [folder / "results.json"])
    assert step.finished(str(tmp_path)) is None
    assert [c.label for c in study_plan(step, str(tmp_path), dry_run=True)] == ["toy: all"]
    (folder / "results.json").write_text("{}")
    assert step.finished(str(tmp_path)) == [folder / "results.json"]


@pytest.mark.parametrize("config_dir", ["src/v1_mnist/component/configs", FASHION_DIR])
def test_every_study_step_is_finished_by_a_result_file_not_a_folder(config_dir: str) -> None:
    """Check that every study step is finished by a result file not a folder."""
    checked = 0
    for name, step in STUDY_STEPS.items():
        if step.missing(config_dir):
            continue
        try:
            paths = step.results(config_dir)
        except Exception:  # noqa: BLE001 - settings that need the DVC data cannot load everywhere
            continue
        checked += 1
        assert paths, name
        assert all(path.suffix in (".json", ".csv") for path in paths), (name, paths)
    if checked == 0:
        pytest.skip("no study step's settings can be loaded here (DVC data not pulled)")
