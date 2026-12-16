"""Phase-2 synthetic tests: schema, GT signs, gyro, splits, degradations."""

import numpy as np
import pytest

from synthetic.dataset import build_dataset
from synthetic.degradations import apply_low_light_noise, apply_motion_blur
from synthetic.generator import (
    SCENARIOS,
    ClipSpec,
    GeneratorConfig,
    camera_poses,
    generate_sample,
    render_frames,
)
from synthetic.gyro import GyroConfig, simulate_gyro
from synthetic.schema import (
    load_sample,
    motion_gt_from_poses,
    save_sample,
    validate_sample,
)
from synthetic.splits import assign_splits

SMALL = GeneratorConfig(
    frame_width=64, frame_height=48, canvas_width=640, canvas_height=480,
    n_frames=12, fps=30.0, fov_deg=60.0,
)


def _spec(**kw):
    base = {"clip_id": "c0", "source_id": "source-000", "scenario": "pan_shake",
            "seed": 7, "canvas_seed": 3}
    return ClipSpec(**{**base, **kw})


# --- motion_gt_from_poses sign conventions -------------------------------

def _poses(cx=None, cy=None, theta=None, scale=None, n=5):
    cx = np.full(n, 640.0) if cx is None else cx
    cy = np.full(n, 360.0) if cy is None else cy
    theta = np.zeros(n) if theta is None else theta
    scale = np.ones(n) if scale is None else scale
    return np.column_stack([cx, cy, theta, scale])


def test_gt_pan_right_moves_content_left():
    gt = motion_gt_from_poses(_poses(cx=640 + 10 * np.arange(5)), 320, 240)
    assert gt[1, 0] == pytest.approx(-10.0, abs=1e-6)
    assert gt[1, 1] == pytest.approx(0.0, abs=1e-6)
    assert gt[1, 3] == pytest.approx(0.0, abs=1e-9)
    assert np.allclose(gt[0], 0.0)


def test_gt_roll_increases_content_rotates_opposite():
    gt = motion_gt_from_poses(_poses(theta=0.1 * np.arange(5)), 320, 240)
    assert gt[1, 2] == pytest.approx(-0.1, abs=1e-9)


def test_gt_zoom_out_sampling_shrinks_content():
    gt = motion_gt_from_poses(
        _poses(scale=np.array([1.0, 1.1, 1.21, 1.331, 1.4641])), 320, 240)
    assert gt[1, 3] == pytest.approx(-np.log(1.1), abs=1e-9)


# --- schema validation / roundtrip ---------------------------------------

def test_generated_sample_validates():
    sample = generate_sample(_spec(), SMALL)
    validate_sample(sample)  # must not raise
    assert sample.frames.shape == (12, 3, 48, 64)
    assert sample.motion_gt.shape == (12, 4)
    assert sample.valid_mask.shape == (12, 48, 64)
    assert len(sample.gyro) > 0


def test_save_load_roundtrip(tmp_path):
    sample = generate_sample(_spec(motion_blur=True, low_light=True), SMALL)
    path = save_sample(tmp_path / "s.npz", sample)
    loaded = load_sample(path)
    assert np.array_equal(loaded.frames, sample.frames)
    assert np.allclose(loaded.gyro, sample.gyro)
    assert np.allclose(loaded.motion_gt, sample.motion_gt)
    assert loaded.source_id == sample.source_id
    assert loaded.degradations["motion_blur"] is True


def test_validate_rejects_bad_confidence_and_shape():
    sample = generate_sample(_spec(), SMALL)
    sample.confidence[0] = 2.0
    with pytest.raises(ValueError, match="confidence"):
        validate_sample(sample)
    sample2 = generate_sample(_spec(), SMALL)
    sample2.motion_gt = sample2.motion_gt[:5]
    with pytest.raises(ValueError, match="motion_gt"):
        validate_sample(sample2)


def test_validate_rejects_nonmonotonic_timestamps():
    sample = generate_sample(_spec(), SMALL)
    sample.timestamps[3] = sample.timestamps[2]
    with pytest.raises(ValueError, match="timestamps"):
        validate_sample(sample)


# --- gyro -----------------------------------------------------------------

def _gyro_cfg(**kw):
    base = {"rate_hz": 200.0, "bias_std_rad_s": 0.0, "noise_std_rad_s": 0.0,
            "time_offset_std_sec": 0.0, "drop_rate": 0.0, "burst_drop_prob": 0.0}
    return GyroConfig(**{**base, **kw})


def test_gyro_integrates_to_theta_change():
    poses = camera_poses("rotation", seed=1, n_frames=60, fps=30.0)
    ts = np.arange(60) / 30.0
    gyro = simulate_gyro(poses, ts, fx=300.0, fy=300.0, seed=0,
                         config=_gyro_cfg())
    integrated = np.trapezoid(gyro[:, 3], gyro[:, 0])
    assert integrated == pytest.approx(poses[-1, 2] - poses[0, 2], abs=0.05)
    assert np.all(np.diff(gyro[:, 0]) > 0)


def test_gyro_deterministic_and_rate():
    poses = camera_poses("pan_shake", seed=2, n_frames=60, fps=30.0)
    ts = np.arange(60) / 30.0
    a = simulate_gyro(poses, ts, 300.0, 300.0, seed=5, config=_gyro_cfg())
    b = simulate_gyro(poses, ts, 300.0, 300.0, seed=5, config=_gyro_cfg())
    assert np.allclose(a, b)
    assert len(a) == pytest.approx(59 / 30 * 200, rel=0.05)


def test_gyro_bias_and_drops():
    poses = camera_poses("pan", seed=3, n_frames=60, fps=30.0)
    ts = np.arange(60) / 30.0
    clean = simulate_gyro(poses, ts, 300.0, 300.0, seed=5, config=_gyro_cfg())
    cfg = _gyro_cfg(bias_std_rad_s=0.05, noise_std_rad_s=0.01,
                    drop_rate=0.5, burst_drop_prob=0.0)
    dropped = simulate_gyro(poses, ts, 300.0, 300.0, seed=5, config=cfg)
    assert len(dropped) < 0.7 * len(clean)
    assert np.max(np.diff(dropped[:, 0])) > 3 * (1 / 200.0)


def test_gyro_disabled_gives_empty():
    cfg = GeneratorConfig(
        frame_width=64, frame_height=48, canvas_width=640, canvas_height=480,
        n_frames=12, simulate_gyro=False)
    sample = generate_sample(_spec(), cfg)
    assert sample.gyro.shape == (0, 4)
    validate_sample(sample)


# --- splits ----------------------------------------------------------------

def test_splits_disjoint_complete_deterministic():
    ids = [f"source-{i:03d}" for i in range(100)]
    a = assign_splits(ids, seed=123)
    b = assign_splits(ids, seed=123)
    assert a == b
    assert set(a) == set(ids)
    counts = {s: list(a.values()).count(s) for s in ("train", "val", "test")}
    assert counts == {"train": 70, "val": 15, "test": 15}
    c = assign_splits(ids, seed=999)
    assert c != a


def test_splits_small_n_edge_cases():
    assert assign_splits([], seed=0) == {}
    one = assign_splits(["only"], seed=0)
    assert set(one.values()) == {"train"}
    three = assign_splits(["a", "b", "c"], seed=0)
    assert set(three.values()) == {"train", "val", "test"}
    with pytest.raises(ValueError):
        assign_splits(["a"], seed=0, ratios=(0.5, 0.5, 0.5))


# --- scenarios / degradations ----------------------------------------------

def test_all_scenarios_deterministic_and_shaped():
    legacy_first = {
        "pan_shake": [454.407033, 363.053239, 0.013049, 1.0],
        "rotation_shake": [634.407033, 393.053239, 0.00099, 1.0],
        "zoom_pan": [514.407033, 323.053239, 0.013049, 1.15],
        "low_texture": [574.407033, 363.053239, 0.013049, 1.0],
    }
    for scenario in SCENARIOS:
        p1 = camera_poses(scenario, seed=100)
        p2 = camera_poses(scenario, seed=100)
        assert p1.shape == (60, 4)
        assert np.allclose(p1, p2)
        assert np.all(np.isfinite(p1))
        if scenario in legacy_first:  # v1-identical row 0 (seed=100)
            assert np.allclose(p1[0], legacy_first[scenario], atol=1e-5)


def test_running_shake_larger_than_pan():
    pan = camera_poses("pan", seed=4)
    run = camera_poses("running", seed=4)
    pan_jitter = np.std(np.diff(pan[:, 1]))
    run_jitter = np.std(np.diff(run[:, 1]))
    assert run_jitter > pan_jitter


def test_motion_blur_reduces_variance():
    from synthetic.generator import make_canvas
    canvas = make_canvas(3, canvas_w=640, canvas_h=480)
    poses = camera_poses("pan_shake", seed=7, n_frames=12,
                         canvas_w=640, canvas_h=480)
    frames, _ = render_frames(canvas, poses, 64, 48, compute_mask=False)
    blurred = apply_motion_blur(frames, poses, max_kernel=15)
    assert blurred.shape == frames.shape
    assert np.std(blurred[3].astype(float)) < np.std(frames[3].astype(float))


def test_low_light_darkens_and_is_deterministic():
    from synthetic.generator import make_canvas
    canvas = make_canvas(3, canvas_w=640, canvas_h=480)
    poses = camera_poses("pan_shake", seed=7, n_frames=12,
                         canvas_w=640, canvas_h=480)
    frames, _ = render_frames(canvas, poses, 64, 48, compute_mask=False)
    dark = apply_low_light_noise(frames, seed=42)
    dark2 = apply_low_light_noise(frames, seed=42)
    assert np.array_equal(dark, dark2)
    assert dark.mean() < frames.mean()


def test_rolling_shutter_changes_pixels_and_mask_valid():
    cfg = SMALL
    plain = generate_sample(_spec(), cfg)
    rs = generate_sample(_spec(rolling_shutter=True), cfg)
    assert not np.array_equal(plain.frames, rs.frames)
    validate_sample(rs)
    assert rs.valid_mask.mean() > 0.5
    assert plain.valid_mask.mean() > 0.5


def test_variable_fps_and_intrinsics():
    cfg = GeneratorConfig(
        frame_width=64, frame_height=48, canvas_width=640, canvas_height=480,
        n_frames=12, fov_deg=90.0)
    sample = generate_sample(_spec(fps=24.0), cfg)
    assert sample.fps == 24.0
    assert sample.timestamps[1] == pytest.approx(1 / 24)
    # 90 deg horizontal FOV at W=64 -> fx = 32 / tan(45deg) = 32
    assert sample.intrinsics[0, 0] == pytest.approx(32.0, abs=1e-6)


# --- end-to-end tiny dataset -------------------------------------------------

def test_build_dataset_tiny(tmp_path):
    raw = {
        "seed": 0, "frame_width": 64, "frame_height": 48,
        "canvas_width": 640, "canvas_height": 480, "n_frames": 12,
        "fps_choices": [30], "n_sources": 4, "scenarios_per_source": 1,
        "scenarios": ["pan_shake", "walking"],
        "low_texture_source_fraction": 0.25,
        "degradation_probs": {"motion_blur": 1.0, "low_light": 0.0,
                              "rolling_shutter": 0.0},
        "gyro": {"enabled": True, "rate_hz": 100},
        "split": {"seed": 1, "ratios": [0.5, 0.25, 0.25]},
    }
    rows = build_dataset(raw, tmp_path / "ds")
    assert len(rows) == 4
    by_source: dict[str, set] = {}
    for row in rows:
        by_source.setdefault(row["source_id"], set()).add(row["split"])
        sample = load_sample(tmp_path / "ds" / row["files"]["sample"])
        assert sample.split == row["split"]
        assert (tmp_path / "ds" / row["files"]["video"]).exists()
        import cv2
        cap = cv2.VideoCapture(str(tmp_path / "ds" / row["files"]["video"]))
        n_read = 0
        while cap.read()[0]:
            n_read += 1
        cap.release()
        assert n_read == 12
    # leakage guarantee: one split per source
    assert all(len(v) == 1 for v in by_source.values())
    assert (tmp_path / "ds" / "manifest.jsonl").exists()
    assert (tmp_path / "ds" / "dataset.json").exists()
