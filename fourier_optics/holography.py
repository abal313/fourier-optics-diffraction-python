import numpy as np


def synthetic_resolution_target(n=256):
    """USAF-inspired bar groups + concentric rings for 4f spatial filtering and CGH tests."""
    img = np.zeros((n, n), dtype=np.float64)
    for k in range(5):
        y0 = 36 + k * 22
        img[y0 : y0 + 10, 36:116] = 1.0
        x0 = 142 + k * 18
        img[36:116, x0 : x0 + 8] = 1.0

    yy, xx = np.ogrid[:n, :n]
    r = np.hypot(xx - n // 2, yy - int(0.71 * n))
    img += ((np.cos(0.45 * r) > 0.2) & (r < 0.21 * n) & (r > 0.04 * n)).astype(np.float64)
    return np.clip(img, 0.0, 1.0)


def filter_4f_system(img, r_low=18.0, r_high=14.0, slit_half_width=8.0):
    """
    Simulate an ideal coherent 4f optical processor with three Fourier-plane masks:
      - Circular low-pass pupil (smoothing)
      - Circular high-pass DC block (isotropic edge extraction)
      - Horizontal slit pupil (extracts vertical bar structures)
    """
    n = img.shape[0]
    F = np.fft.fftshift(np.fft.fft2(img))
    yy, xx = np.ogrid[:n, :n]
    cy, cx = n // 2, n // 2
    r = np.hypot(xx - cx, yy - cy)

    mask_lp = (r <= r_low).astype(np.float64)
    mask_hp = (r >= r_high).astype(np.float64)
    mask_slit = (np.abs(yy - cy) <= slit_half_width).astype(np.float64)

    img_lp = np.abs(np.fft.ifft2(np.fft.ifftshift(F * mask_lp)))
    img_hp = np.abs(np.fft.ifft2(np.fft.ifftshift(F * mask_hp)))
    img_slit = np.abs(np.fft.ifft2(np.fft.ifftshift(F * mask_slit)))
    return np.log1p(np.abs(F)), img_lp, img_hp, img_slit


def quantize_slm_phase(phase_rad, n_bits):
    """Uniformly quantize phase in [-pi, pi) to 2^n_bits discrete SLM phase levels."""
    if n_bits is None or n_bits <= 0:
        return phase_rad
    n_levels = 1 << n_bits
    step = (2.0 * np.pi) / n_levels
    wrapped = np.mod(phase_rad + np.pi, 2.0 * np.pi) - np.pi
    q_idx = np.floor((wrapped + np.pi) / step) % n_levels
    return (q_idx + 0.5) * step - np.pi


def evaluate_hologram_reconstruction(phase_slm, source_amp, target_amp):
    """
    Evaluate Fourier-plane reconstruction of a phase-only SLM hologram:
      - NRMSE (optimal amplitude scaling)
      - Diffraction efficiency eta (fraction of optical power inside target ROI)
      - Speckle contrast C = std(I_ROI) / mean(I_ROI)
    """
    u_slm = source_amp * np.exp(1j * phase_slm)
    u_far = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(u_slm))) / np.sqrt(target_amp.size)
    rec_amp = np.abs(u_far)
    rec_int = rec_amp ** 2

    scale = float(np.sum(target_amp * rec_amp) / (np.sum(rec_int) + 1e-12))
    nrmse = float(np.sqrt(np.mean((scale * rec_amp - target_amp) ** 2) / (np.mean(target_amp ** 2) + 1e-12)))

    roi = target_amp > 0.5
    diff_eff = float(np.sum(rec_int[roi]) / (np.sum(rec_int) + 1e-12))
    roi_int = rec_int[roi]
    speckle = float(np.std(roi_int) / (np.mean(roi_int) + 1e-12))

    return {
        "rec_amp": scale * rec_amp,
        "nrmse": nrmse,
        "diffraction_efficiency": diff_eff,
        "speckle_contrast": speckle,
    }


def gerchberg_saxton(target_amp, source_amp, n_iter=60, weighted=False, weight_alpha=0.65, seed=7):
    """
    Standard Gerchberg-Saxton (weighted=False) and Weighted Gerchberg-Saxton
    (weighted=True, Di Leonardo et al. 2007 style amplitude feedback) for
    phase-only Fourier holography.
    """
    rng = np.random.default_rng(seed)
    phase_slm = rng.uniform(-np.pi, np.pi, size=target_amp.shape)
    roi = target_amp > 0.5
    weights = np.ones_like(target_amp, dtype=np.float64)

    nrmse_hist = []
    speckle_hist = []

    for _ in range(n_iter):
        u_slm = source_amp * np.exp(1j * phase_slm)
        u_far = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(u_slm))) / np.sqrt(target_amp.size)
        rec_amp = np.abs(u_far)
        rec_int = rec_amp ** 2

        scale = np.sum(target_amp * rec_amp) / (np.sum(rec_int) + 1e-12)
        nrmse = float(np.sqrt(np.mean((scale * rec_amp - target_amp) ** 2) / (np.mean(target_amp ** 2) + 1e-12)))
        roi_int = rec_int[roi]
        speckle = float(np.std(roi_int) / (np.mean(roi_int) + 1e-12))
        nrmse_hist.append(nrmse)
        speckle_hist.append(speckle)

        if weighted:
            mean_roi_amp = np.mean(rec_amp[roi]) + 1e-12
            ratio = mean_roi_amp / (rec_amp + 1e-6)
            weights[roi] = weights[roi] * (ratio[roi] ** weight_alpha)
            weights[roi] /= np.mean(weights[roi])
            constrained_amp = target_amp * weights
        else:
            constrained_amp = target_amp

        u_far_c = constrained_amp * np.exp(1j * np.angle(u_far))
        u_back = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(u_far_c)))
        phase_slm = np.angle(u_back)

    return phase_slm, nrmse_hist, speckle_hist
