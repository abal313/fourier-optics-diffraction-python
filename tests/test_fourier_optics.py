import numpy as np
from fourier_optics.diffraction import (
    angular_spectrum_propagate,
    laguerre_gaussian_mode,
    gaussian_beam_analytic_waist,
    estimate_d4sigma_waist,
    circular_aperture,
    analytic_airy_profile,
    total_optical_power,
)
from fourier_optics.holography import (
    synthetic_resolution_target,
    gerchberg_saxton,
    quantize_slm_phase,
    evaluate_hologram_reconstruction,
)


def test_parseval_power_conservation_and_paraxial_waist():
    n = 256
    L = 4.0e-3
    x = np.linspace(-L / 2, L / 2, n)
    dx = float(x[1] - x[0])
    X, Y = np.meshgrid(x, x)
    wavelength = 632.8e-9
    w0 = 0.30e-3

    u0 = laguerre_gaussian_mode(X, Y, w0=w0, p=0, ell=0)
    z = 0.45
    uz = angular_spectrum_propagate(u0, dx=dx, wavelength=wavelength, z=z, band_limited=True, pad_factor=2)

    p0 = total_optical_power(u0, dx)
    pz = total_optical_power(uz, dx)
    assert abs(pz - p0) / p0 < 0.01

    w_num = estimate_d4sigma_waist(np.abs(uz) ** 2, X, Y)
    w_ana = float(gaussian_beam_analytic_waist(z, w0=w0, wavelength=wavelength))
    assert abs(w_num - w_ana) / w_ana < 0.01


def test_band_limited_asm_matches_airy_and_beats_naive():
    n = 256
    L = 4.0e-3
    x = np.linspace(-L / 2, L / 2, n)
    dx = float(x[1] - x[0])
    X, Y = np.meshgrid(x, x)
    wavelength = 632.8e-9
    ap_d = 0.28e-3
    z_far = 0.35

    u_ap = circular_aperture(X, Y, diameter=ap_d)
    u_bl = angular_spectrum_propagate(u_ap, dx=dx, wavelength=wavelength, z=z_far, band_limited=True, pad_factor=2)
    u_nv = angular_spectrum_propagate(u_ap, dx=dx, wavelength=wavelength, z=z_far, band_limited=False, pad_factor=1)

    mid = n // 2
    s_bl = np.abs(u_bl[mid, :]) ** 2
    s_bl /= np.max(s_bl)
    s_nv = np.abs(u_nv[mid, :]) ** 2
    s_nv /= np.max(s_nv)
    s_ana = analytic_airy_profile(x, diameter=ap_d, wavelength=wavelength, z=z_far)

    err_bl = float(np.sqrt(np.mean((s_bl - s_ana) ** 2)))
    err_nv = float(np.sqrt(np.mean((s_nv - s_ana) ** 2)))
    assert err_bl < 0.025
    assert err_bl < err_nv


def test_wgs_reduces_speckle_and_slm_bit_ordering():
    target = synthetic_resolution_target(n=128)
    source = np.ones_like(target)
    ph_gs, err_gs, spk_gs = gerchberg_saxton(target, source, n_iter=35, weighted=False, seed=7)
    ph_wgs, _, spk_wgs = gerchberg_saxton(target, source, n_iter=35, weighted=True, weight_alpha=0.55, seed=7)

    assert err_gs[-1] < err_gs[0]
    assert spk_wgs[-1] < spk_gs[-1]

    r8 = evaluate_hologram_reconstruction(quantize_slm_phase(ph_wgs, 8), source, target)
    r2 = evaluate_hologram_reconstruction(quantize_slm_phase(ph_wgs, 2), source, target)
    r1 = evaluate_hologram_reconstruction(quantize_slm_phase(ph_wgs, 1), source, target)
    assert r8["diffraction_efficiency"] > r2["diffraction_efficiency"] > r1["diffraction_efficiency"]
