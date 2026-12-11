import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
    filter_4f_system,
    gerchberg_saxton,
    quantize_slm_phase,
    evaluate_hologram_reconstruction,
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
})


def main():
    parser = argparse.ArgumentParser(description="Fourier optics diffraction & SLM holography simulations.")
    parser.add_argument("--grid", type=int, default=256, help="Spatial grid size N x N (default: 256)")
    parser.add_argument("--iters", type=int, default=60, help="GS/WGS iteration count (default: 60)")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    fig_dir = os.path.join(base_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    n = args.grid
    L = 4.0e-3
    x = np.linspace(-L / 2, L / 2, n)
    dx = float(x[1] - x[0])
    X, Y = np.meshgrid(x, x)
    wavelength = 632.8e-9  # HeNe 632.8 nm

    # ------------------------------------------------------------------
    # Figure 1: Band-Limited ASM vs Naive ASM + Airy Disk & Gaussian Waist
    # ------------------------------------------------------------------
    # Circular aperture Airy disk validation in Fraunhofer regime (F = a^2/(lambda*z) << 1)
    ap_d = 0.28e-3
    z_far = 0.35  # Fresnel number F = (0.14e-3)^2 / (632.8e-9 * 0.35) = 0.088
    u_ap = circular_aperture(X, Y, diameter=ap_d)
    u_airy_bl = angular_spectrum_propagate(u_ap, dx=dx, wavelength=wavelength, z=z_far, band_limited=True, pad_factor=2)
    u_airy_naive = angular_spectrum_propagate(u_ap, dx=dx, wavelength=wavelength, z=z_far, band_limited=False, pad_factor=1)

    mid = n // 2
    slice_bl = np.abs(u_airy_bl[mid, :]) ** 2
    slice_bl /= np.max(slice_bl)
    slice_nv = np.abs(u_airy_naive[mid, :]) ** 2
    slice_nv /= np.max(slice_nv)
    slice_ana = analytic_airy_profile(x, diameter=ap_d, wavelength=wavelength, z=z_far)

    # Paraxial Gaussian waist validation
    w0_g = 0.30e-3
    u_g0 = laguerre_gaussian_mode(X, Y, w0=w0_g, p=0, ell=0)
    p0 = total_optical_power(u_g0, dx)
    z_pts = np.linspace(0.0, 0.80, 9)
    w_bl_pts, w_nv_pts = [], []
    for zv in z_pts:
        uz_bl = angular_spectrum_propagate(u_g0, dx=dx, wavelength=wavelength, z=float(zv), band_limited=True, pad_factor=2)
        uz_nv = angular_spectrum_propagate(u_g0, dx=dx, wavelength=wavelength, z=float(zv), band_limited=False, pad_factor=1)
        w_bl_pts.append(estimate_d4sigma_waist(np.abs(uz_bl) ** 2, X, Y) * 1e3)
        w_nv_pts.append(estimate_d4sigma_waist(np.abs(uz_nv) ** 2, X, Y) * 1e3)
    p_end = total_optical_power(uz_bl, dx)
    print(f"Gaussian power conservation at z=0.80 m: P(z)/P(0) = {p_end/p0:.5f}")

    z_fine = np.linspace(0.0, 0.80, 120)
    w_ana = gaussian_beam_analytic_waist(z_fine, w0=w0_g, wavelength=wavelength) * 1e3

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3), dpi=220)
    ax1.plot(x * 1e3, slice_ana, "-", color="#1f618d", lw=2.2, label=r"Analytical Fraunhofer $[2 J_1(u)/u]^2$")
    ax1.plot(x * 1e3, slice_bl, "--", color="#c0392b", lw=1.7, label="Band-Limited ASM ($2\\times$ pad)")
    ax1.plot(x * 1e3, slice_nv, ":", color="#7f8c8d", lw=1.4, label="Unfiltered Naive ASM (wrap-around)")
    ax1.set_xlim(-2.0, 2.0)
    ax1.set_xlabel("Transverse Position $x$ (mm)")
    ax1.set_ylabel("Normalized Intensity")
    ax1.set_title(r"(a) Circular Aperture Diffraction ($D = 280\ \mu\mathrm{m}$, $z = 0.35\ \mathrm{m}$)", fontsize=10.1, weight="bold")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right", fontsize=8.0)

    ax2.plot(z_fine, w_ana, "-", color="#1f618d", lw=2.1, label=r"Exact Paraxial $w(z) = w_0\sqrt{1+(z/z_R)^2}$")
    ax2.plot(z_pts, w_bl_pts, "o", color="#c0392b", ms=5.5, label="Band-Limited ASM ($D4\\sigma$)")
    ax2.plot(z_pts, w_nv_pts, "x", color="#7f8c8d", ms=5.5, label="Unpadded Naive ASM")
    ax2.set_xlabel("Propagation Distance $z$ (m)")
    ax2.set_ylabel("Beam Radius $w(z)$ (mm)")
    ax2.set_title(r"(b) Gaussian Beam Expansion ($w_0 = 300\ \mu\mathrm{m}$, $\lambda = 632.8\ \mathrm{nm}$)", fontsize=9.8, weight="bold")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper left", fontsize=8.0)

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "asm_analytical_validation.png"))
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Laguerre-Gaussian OAM Modes (LG_{0,2} and LG_{1,1})
    # ------------------------------------------------------------------
    u_lg02 = laguerre_gaussian_mode(X, Y, w0=0.45e-3, p=0, ell=2)
    u_lg02_z = angular_spectrum_propagate(u_lg02, dx=dx, wavelength=wavelength, z=0.45, band_limited=True, pad_factor=2)
    ref_wave = np.exp(1j * 2.0 * np.pi * (1800.0 * X))
    interf_02 = np.abs(u_lg02_z / np.max(np.abs(u_lg02_z)) + 0.65 * ref_wave) ** 2

    u_lg11 = laguerre_gaussian_mode(X, Y, w0=0.40e-3, p=1, ell=1)
    u_lg11_z = angular_spectrum_propagate(u_lg11, dx=dx, wavelength=wavelength, z=0.35, band_limited=True, pad_factor=2)

    fig, axes = plt.subplots(1, 4, figsize=(14.4, 3.6), dpi=220)
    i_lg02 = np.abs(u_lg02_z) ** 2; i_lg02 /= np.max(i_lg02)
    im0 = axes[0].imshow(i_lg02, cmap="magma", extent=[-2, 2, -2, 2], vmin=0, vmax=1)
    axes[0].set_title(r"$\mathrm{LG}_{0,2}$ Norm. Intensity ($z=0.45\ \mathrm{m}$)", fontsize=9.4, weight="bold")
    axes[0].set_xlabel("$x$ (mm)"); axes[0].set_ylabel("$y$ (mm)")
    plt.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].imshow(np.angle(u_lg02_z), cmap="twilight", extent=[-2, 2, -2, 2])
    axes[1].set_title(r"$\mathrm{LG}_{0,2}$ Helical Phase $\Phi$ (rad)", fontsize=9.7, weight="bold")
    axes[1].set_xlabel("$x$ (mm)"); axes[1].set_ylabel("$y$ (mm)")
    plt.colorbar(im1, ax=axes[1], fraction=0.046)

    im2 = axes[2].imshow(interf_02, cmap="inferno", extent=[-2, 2, -2, 2])
    axes[2].set_title(r"Fork Interferogram ($\Delta\ell = 2$)", fontsize=9.7, weight="bold")
    axes[2].set_xlabel("$x$ (mm)"); axes[2].set_ylabel("$y$ (mm)")
    plt.colorbar(im2, ax=axes[2], fraction=0.046)

    i_lg11 = np.abs(u_lg11_z) ** 2; i_lg11 /= np.max(i_lg11)
    im3 = axes[3].imshow(i_lg11, cmap="magma", extent=[-2, 2, -2, 2], vmin=0, vmax=1)
    axes[3].set_title(r"Higher-Order $\mathrm{LG}_{1,1}$ ($z=0.35\ \mathrm{m}$)", fontsize=9.4, weight="bold")
    axes[3].set_xlabel("$x$ (mm)"); axes[3].set_ylabel("$y$ (mm)")
    plt.colorbar(im3, ax=axes[3], fraction=0.046)

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "oam_vortex_propagation.png"))
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: 4f Spatial Filtering + Standard GS vs Weighted GS + SLM Bit Sweep
    # ------------------------------------------------------------------
    target = synthetic_resolution_target(n=n)
    spec_log, img_lp, img_hp, img_slit = filter_4f_system(target, r_low=18.0, r_high=14.0, slit_half_width=7.0)

    gauss_src = np.exp(-(X ** 2 + Y ** 2) / ((0.95e-3) ** 2))
    ph_gs, err_gs, spk_gs = gerchberg_saxton(target, gauss_src, n_iter=args.iters, weighted=False, seed=7)
    ph_wgs, err_wgs, spk_wgs = gerchberg_saxton(target, gauss_src, n_iter=args.iters, weighted=True, weight_alpha=0.55, seed=7)

    bit_depths = [None, 8, 6, 4, 3, 2, 1]
    bit_labels = ["Cont.", "8-bit", "6-bit", "4-bit", "3-bit", "2-bit", "1-bit"]
    eff_gs_list, eff_wgs_list, spk_gs_list, spk_wgs_list = [], [], [], []
    print("\nSLM Depth | GS Eff(%) | WGS Eff(%) | GS NRMSE(%) | WGS NRMSE(%) | GS Speckle | WGS Speckle")
    for lbl, b in zip(bit_labels, bit_depths):
        rg = evaluate_hologram_reconstruction(quantize_slm_phase(ph_gs, b), gauss_src, target)
        rw = evaluate_hologram_reconstruction(quantize_slm_phase(ph_wgs, b), gauss_src, target)
        eff_gs_list.append(rg["diffraction_efficiency"] * 100.0)
        eff_wgs_list.append(rw["diffraction_efficiency"] * 100.0)
        spk_gs_list.append(rg["speckle_contrast"])
        spk_wgs_list.append(rw["speckle_contrast"])
        print(f"{lbl:9s} | {rg['diffraction_efficiency']*100:9.2f} | {rw['diffraction_efficiency']*100:10.2f} | "
              f"{rg['nrmse']*100:11.2f} | {rw['nrmse']*100:12.2f} | {rg['speckle_contrast']:10.3f} | {rw['speckle_contrast']:11.3f}")

    eval_8 = evaluate_hologram_reconstruction(quantize_slm_phase(ph_wgs, 8), gauss_src, target)
    eval_2 = evaluate_hologram_reconstruction(quantize_slm_phase(ph_wgs, 2), gauss_src, target)

    fig, axes = plt.subplots(2, 4, figsize=(14.4, 6.8), dpi=220)
    axes[0, 0].imshow(target, cmap="gray")
    axes[0, 0].set_title("(a) Input Target $g(x,y)$", fontsize=9.6, weight="bold"); axes[0, 0].axis("off")

    axes[0, 1].imshow(spec_log, cmap="viridis")
    axes[0, 1].set_title(r"(b) Fourier Plane $\log(1+|G|)$", fontsize=9.6, weight="bold"); axes[0, 1].axis("off")

    axes[0, 2].imshow(img_hp, cmap="gray")
    axes[0, 2].set_title(r"(c) $4f$ High-Pass Edge Filter", fontsize=9.6, weight="bold"); axes[0, 2].axis("off")

    axes[0, 3].imshow(img_slit, cmap="gray")
    axes[0, 3].set_title(r"(d) $4f$ Horizontal Slit Filter", fontsize=9.6, weight="bold"); axes[0, 3].axis("off")

    axes[1, 0].imshow(eval_8["rec_amp"], cmap="gray")
    axes[1, 0].set_title(f"(e) 8-Bit WGS SLM\n$\\eta={eval_8['diffraction_efficiency']*100:.1f}\\%$, $C={eval_8['speckle_contrast']:.2f}$", fontsize=9.3, weight="bold")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(eval_2["rec_amp"], cmap="gray")
    axes[1, 1].set_title(f"(f) 2-Bit WGS SLM\n$\\eta={eval_2['diffraction_efficiency']*100:.1f}\\%$, $C={eval_2['speckle_contrast']:.2f}$", fontsize=9.3, weight="bold")
    axes[1, 1].axis("off")

    iters = np.arange(1, args.iters + 1)
    axes[1, 2].plot(iters, spk_gs, "--", color="#c0392b", lw=1.7, label="Standard GS")
    axes[1, 2].plot(iters, spk_wgs, "-", color="#1f618d", lw=2.0, label="Weighted GS (WGS)")
    axes[1, 2].set_xlabel("Iteration")
    axes[1, 2].set_ylabel("ROI Speckle Contrast $C$")
    axes[1, 2].set_title("(g) Speckle Convergence (GS vs. WGS)", fontsize=9.5, weight="bold")
    axes[1, 2].grid(True, alpha=0.3)
    axes[1, 2].legend(fontsize=8.0)

    x_b = np.arange(len(bit_labels))
    axes[1, 3].plot(x_b, eff_gs_list, "o--", color="#c0392b", lw=1.6, label="GS Efficiency (%)")
    axes[1, 3].plot(x_b, eff_wgs_list, "s-", color="#1f618d", lw=1.9, label="WGS Efficiency (%)")
    axes[1, 3].set_xticks(x_b)
    axes[1, 3].set_xticklabels(bit_labels, fontsize=8.0, rotation=25)
    axes[1, 3].set_ylabel(r"Diffraction Efficiency $\eta$ (%)")
    axes[1, 3].set_title("(h) SLM Phase Quantization Sweep", fontsize=9.5, weight="bold")
    axes[1, 3].grid(True, alpha=0.3)
    axes[1, 3].legend(loc="lower left", fontsize=8.0)

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fourier_spatial_filtering_and_gs.png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
