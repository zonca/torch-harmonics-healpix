"""torch-harmonics-healpix: Bridge HEALPix to torch-harmonics for spherical CNNs."""

from typing import Any

__version__ = "0.1.0"

# Torch-dependent imports are lazy so that torch-free consumers (the
# classical baselines, the NaMaster pipeline, dataset exports) can import
# the data-generation and MCMC modules without torch installed.
from .data_generation import generate_power_spectrum, generate_map, generate_dataset
from .data_generation_test2 import (
    generate_polarization_power_spectra,
    generate_polarization_map,
    create_sky_mask,
    generate_test2_dataset,
)
from .mcmc_baseline import mcmc_estimate_ell_p, evaluate_mcmc_baseline
from .mcmc_baselines_test2_3 import (
    mcmc_estimate_ell_ep_bp,
    evaluate_mcmc_test2,
    evaluate_mcmc_test3,
)

# Model imports are lazy to avoid requiring torch-harmonics for basic usage
def __getattr__(name: str) -> Any:
    if name in ("HealpixToEquiangular", "EquiangularToHealpix"):
        from . import healpix_resample
        return getattr(healpix_resample, name)
    if name == "SpectralCNN":
        from .models import SpectralCNN
        return SpectralCNN
    if name == "MultiResSpectralCNN":
        from .models import MultiResSpectralCNN
        return MultiResSpectralCNN
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "HealpixToEquiangular",
    "EquiangularToHealpix",
    "generate_power_spectrum",
    "generate_map",
    "generate_dataset",
    "generate_polarization_power_spectra",
    "generate_polarization_map",
    "create_sky_mask",
    "generate_test2_dataset",
    "mcmc_estimate_ell_p",
    "evaluate_mcmc_baseline",
    "mcmc_estimate_ell_ep_bp",
    "evaluate_mcmc_test2",
    "evaluate_mcmc_test3",
    "SpectralCNN",
    "MultiResSpectralCNN",
]
