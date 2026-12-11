# Fourier Optics, Scalar Diffraction & Phase-Only SLM Holography in Python

An independent self-study and computational optics repository built to bridge my Electrical Engineering background (2D-FFT, DSP, and electromagnetic wave propagation) with core graduate-level **Fourier Optics and Photonics** topics (following Goodman's *Introduction to Fourier Optics* and Matsushima & Shimobaba, *Opt. Express* 2009).

## Implemented Modules

1. **Band-Limited Angular Spectrum Propagation (`fourier_optics/diffraction.py`):**
   - Compares **Band-Limited ASM** ($2\times$ aperture zero-padding + Matsushima–Shimobaba spatial-frequency cutoff) against naive unfiltered ASM.
   - Validated quantitatively against both the exact **Fraunhofer Airy disk** $[2 J_1(u)/u]^2$ for a $280\ \mu\text{m}$ circular aperture and exact paraxial **Gaussian beam waist** expansion $w(z) = w_0\sqrt{1+(z/z_R)^2}$ (including Parseval power conservation).
   - Generates arbitrary radial/azimuthal **Laguerre-Gaussian ($\mathrm{LG}_{p,\ell}$) optical vortex modes** (via `scipy.special.genlaguerre`) with off-axis fork interferometry.
2. **Coherent $4f$ Spatial Filtering & Weighted Gerchberg-Saxton CGH (`fourier_optics/holography.py`):**
   - Simulates low-pass, high-pass DC-blocking, and directional slit pupil masks in the Fourier plane.
   - Compares **Standard Gerchberg-Saxton (GS)** against **Weighted Gerchberg-Saxton (WGS)** for reducing ROI speckle contrast.
   - Evaluates **Diffraction Efficiency ($\eta$)**, **NRMSE**, and **Speckle Contrast ($C$)** across continuous, 8-bit, 6-bit, 4-bit, 3-bit, 2-bit, and 1-bit binary phase-only SLM quantization.

## Directory Structure

```text
├── fourier_optics/
│   ├── diffraction.py       # Band-limited ASM, Airy disk, LG_{p,ell} modes, D4sigma waist & power check
│   └── holography.py        # 4f pupil masks, GS / Weighted GS phase retrieval, SLM bit-depth quantization
├── tests/
│   └── test_fourier_optics.py
├── figures/
│   ├── asm_analytical_validation.png
│   ├── oam_vortex_propagation.png
│   └── fourier_spatial_filtering_and_gs.png
├── simulate_optics.py
├── requirements.txt
└── LICENSE
```

## Usage

```bash
pip install -r requirements.txt
python3 simulate_optics.py --grid 256 --iters 60
```

## Simulation Outputs

### 1. Analytical Validation: Airy Disk Diffraction & Gaussian Waist Expansion
![ASM Analytical Validation](figures/asm_analytical_validation.png)

### 2. Laguerre-Gaussian OAM Modes ($\mathrm{LG}_{0,2}$, Fork Interferogram & $\mathrm{LG}_{1,1}$)
![OAM Vortex Propagation](figures/oam_vortex_propagation.png)

### 3. $4f$ Spatial Filtering, GS vs. WGS Speckle Suppression & SLM Quantization Sweep
![Fourier Spatial Filtering and GS](figures/fourier_spatial_filtering_and_gs.png)
