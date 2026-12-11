import math
import numpy as np
from scipy.special import genlaguerre, j1

# Scalar wave diffraction & beam propagation routines (Fourier optics self-study toolkit)
# Ref: Goodman, "Introduction to Fourier Optics" (4th ed.);
#      Matsushima & Shimobaba, Opt. Express 17(22), 19662-19673 (2009).


def angular_spectrum_propagate(u0, dx, wavelength, z, band_limited=True, pad_factor=2):
    """
    Propagate a 2D complex optical field u0(x, y, 0) by distance z using the
    Angular Spectrum Method (ASM). When band_limited=True, applies the
    Matsushima & Shimobaba spatial-frequency cutoff to suppress high-frequency
    phase-chirp aliasing at long propagation distances.
    """
    if z == 0.0:
        return u0.astype(np.complex128, copy=True)

    ny, nx = u0.shape
    if pad_factor > 1:
        py = ny * (pad_factor - 1) // 2
        px = nx * (pad_factor - 1) // 2
        u_work = np.pad(u0, ((py, py), (px, px)), mode="constant", constant_values=0.0)
    else:
        py = px = 0
        u_work = u0

    wy, wx = u_work.shape
    fx = np.fft.fftfreq(wx, d=dx)
    fy = np.fft.fftfreq(wy, d=dx)
    FX, FY = np.meshgrid(fx, fy)

    k = 2.0 * np.pi / wavelength
    radicand = 1.0 - (wavelength * FX) ** 2 - (wavelength * FY) ** 2
    kz = k * np.sqrt(np.maximum(radicand, 0.0))

    # Propagating waves only (evanescent modes decay immediately for z >> lambda)
    mask = radicand >= 0.0
    if band_limited:
        dfx = 1.0 / (wx * dx)
        dfy = 1.0 / (wy * dx)
        fx_lim = 1.0 / (wavelength * np.sqrt((2.0 * dfx * abs(z)) ** 2 + 1.0))
        fy_lim = 1.0 / (wavelength * np.sqrt((2.0 * dfy * abs(z)) ** 2 + 1.0))
        mask = mask & (np.abs(FX) <= fx_lim) & (np.abs(FY) <= fy_lim)

    H = np.exp(1j * kz * z) * mask
    uz_pad = np.fft.ifft2(np.fft.fft2(u_work) * H)
    if pad_factor > 1:
        return uz_pad[py : py + ny, px : px + nx]
    return uz_pad


def laguerre_gaussian_mode(X, Y, w0, p=0, ell=2):
    """
    Normalized Laguerre-Gaussian LG_{p, ell} complex amplitude at beam waist z = 0.
    Supports both radial index p >= 0 and azimuthal topological charge ell.
    """
    r = np.hypot(X, Y)
    phi = np.arctan2(Y, X)
    rho2 = 2.0 * (r ** 2) / (w0 ** 2)
    lag_poly = genlaguerre(p, abs(ell))(rho2)
    norm_c = math.sqrt(2.0 * math.factorial(p) / (math.pi * math.factorial(p + abs(ell)))) / w0
    amp = norm_c * ((np.sqrt(2.0) * r / w0) ** abs(ell)) * np.exp(-(r ** 2) / (w0 ** 2)) * lag_poly
    return amp * np.exp(1j * ell * phi)


def gaussian_beam_analytic_waist(z, w0, wavelength):
    z_r = np.pi * (w0 ** 2) / wavelength
    return w0 * np.sqrt(1.0 + (np.asarray(z, dtype=np.float64) / z_r) ** 2)


def estimate_d4sigma_waist(intensity, X, Y):
    """Second-moment beam radius w = sqrt(2 * <r^2>) for an axisymmetric beam."""
    tot = float(np.sum(intensity))
    if tot <= 0.0:
        return 0.0
    r2 = X ** 2 + Y ** 2
    return float(np.sqrt(2.0 * np.sum(r2 * intensity) / tot))


def circular_aperture(X, Y, diameter):
    return (np.hypot(X, Y) <= 0.5 * diameter).astype(np.complex128)


def analytic_airy_profile(x_axis, diameter, wavelength, z):
    """Exact Fraunhofer Airy intensity profile [2 J1(u) / u]^2 along a 1D slice."""
    u = np.pi * diameter * x_axis / (wavelength * z)
    out = np.ones_like(u, dtype=np.float64)
    nz = np.abs(u) > 1e-12
    out[nz] = (2.0 * j1(u[nz]) / u[nz]) ** 2
    return out


def total_optical_power(field, dx):
    return float(np.sum(np.abs(field) ** 2) * (dx ** 2))
