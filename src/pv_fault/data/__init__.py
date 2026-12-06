"""Data acquisition, PV I-V curve physics, labeling, and t-SNE visualization."""

from pv_fault.data.dataset import FEATURE_NAMES, build_or_load_dataset, verify_labeling_rules
from pv_fault.data.iv_physics import ModuleSpec, solve_iv_features
from pv_fault.data.pvwatts import MissingNRELAPIKeyError, load_weather_irradiance_series
from pv_fault.data.visualization import plot_tsne_projection

__all__ = [
    "FEATURE_NAMES",
    "MissingNRELAPIKeyError",
    "ModuleSpec",
    "build_or_load_dataset",
    "load_weather_irradiance_series",
    "plot_tsne_projection",
    "solve_iv_features",
    "verify_labeling_rules",
]
