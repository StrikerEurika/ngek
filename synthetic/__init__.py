"""Phase-2 synthetic data pipeline (schema, gyro, degradations, splits)."""

from synthetic.degradations import apply_low_light_noise, apply_motion_blur
from synthetic.generator import (
    SCENARIOS,
    ClipSpec,
    GeneratorConfig,
    camera_poses,
    generate_sample,
    make_canvas,
    render_clip,
    render_frames,
)
from synthetic.gyro import GyroConfig, simulate_gyro, true_gyro_rates
from synthetic.schema import (
    SCHEMA_VERSION,
    Sample,
    intrinsics,
    load_sample,
    motion_gt_from_poses,
    save_sample,
    validate_sample,
)
from synthetic.splits import assign_splits

__all__ = [
    "SCENARIOS",
    "SCHEMA_VERSION",
    "ClipSpec",
    "GeneratorConfig",
    "GyroConfig",
    "Sample",
    "apply_low_light_noise",
    "apply_motion_blur",
    "assign_splits",
    "camera_poses",
    "generate_sample",
    "intrinsics",
    "load_sample",
    "make_canvas",
    "motion_gt_from_poses",
    "render_clip",
    "render_frames",
    "save_sample",
    "simulate_gyro",
    "true_gyro_rates",
    "validate_sample",
]
