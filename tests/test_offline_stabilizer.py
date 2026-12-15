import json

import cv2
import numpy as np
import pytest

from stabilization.offline import OfflineStabilizer, StabilizerConfig

WIDTH, HEIGHT, FPS, N_FRAMES = 160, 120, 30, 30


def _write_video(path, frames) -> None:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT)
    )
    assert writer.isOpened()
    for frame in frames:
        writer.write(frame)
    writer.release()


def _textured_frames_with_shake() -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    canvas = np.full((HEIGHT * 3, WIDTH * 3, 3), 30, dtype=np.uint8)
    for _ in range(500):
        x, y = int(rng.integers(0, canvas.shape[1])), int(rng.integers(0, canvas.shape[0]))
        color = tuple(int(c) for c in rng.integers(80, 256, size=3))
        cv2.circle(canvas, (x, y), int(rng.integers(3, 14)), color, -1)
    frames = []
    for i in range(N_FRAMES):
        cx = WIDTH + int(20 * np.sin(i / 3.0))  # jitter on top of a slow drift
        cy = HEIGHT + int(12 * np.cos(i / 3.7))
        frames.append(canvas[cy : cy + HEIGHT, cx : cx + WIDTH].copy())
    return frames


def test_stabilize_textured_clip_end_to_end(tmp_path):
    src = tmp_path / "shaky.mp4"
    out = tmp_path / "stable.mp4"
    diag = tmp_path / "diag.json"
    _write_video(src, _textured_frames_with_shake())

    result = OfflineStabilizer(smoothing_radius=5).stabilize(src, out, diag)

    assert result.frame_count == N_FRAMES
    assert result.fps == pytest.approx(FPS, abs=1.0)
    assert result.output_width <= WIDTH and result.output_height <= HEIGHT
    assert result.output_width == WIDTH - 2 * result.crop_margin_x

    cap = cv2.VideoCapture(str(out))
    assert cap.isOpened()
    count = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        assert frame.shape[:2] == (result.output_height, result.output_width)
        count += 1
    cap.release()
    assert count == N_FRAMES

    payload = json.loads(diag.read_text(encoding="utf-8"))
    assert payload["input"]["frame_count"] == N_FRAMES
    assert len(payload["timestamps_ms"]) == N_FRAMES
    assert len(payload["interframe"]) == N_FRAMES
    assert payload["output"]["crop_margin_x"] == result.crop_margin_x


def test_blank_video_fails_softly_without_crashing(tmp_path):
    src = tmp_path / "blank.mp4"
    out = tmp_path / "blank_out.mp4"
    _write_video(src, [np.full((HEIGHT, WIDTH, 3), 128, np.uint8) for _ in range(10)])

    result = OfflineStabilizer().stabilize(src, out)

    assert out.exists()
    assert result.frame_count == 10
    # No keypoints anywhere: every inter-frame estimate is low-confidence.
    assert result.low_confidence_frames == 9
    assert result.mean_confidence == 0.0


def test_missing_input_raises(tmp_path):
    with pytest.raises(RuntimeError, match="cannot open"):
        OfflineStabilizer().stabilize(tmp_path / "nope.mp4", tmp_path / "out.mp4")


def test_config_from_json_rejects_unknown_keys(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"smoothing_radius": 3, "bogus": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown config keys"):
        StabilizerConfig.from_json(bad)


def test_config_file_in_repo_loads():
    cfg = StabilizerConfig.from_json("configs/offline_stabilizer.json")
    assert cfg.smoothing_radius == 15
    assert cfg.border_mode == "replicate"
