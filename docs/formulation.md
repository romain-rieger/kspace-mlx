# Numerical formulation (working notes)

Status: draft written from the published k-Wave papers. Every item marked **[verify]** must be checked against the papers / k-Wave manual and settled by a validation test before it is relied upon.

## 1. Governing equations (first-order, lossy, nonlinear form)

Coupled first-order equations solved by k-Wave (Treeby et al., JASA 2012):

- Momentum: ∂u/∂t = −(1/ρ0) ∇p
- Mass (split into Cartesian components ρ_ξ, ξ ∈ {x, y}): ∂ρ_ξ/∂t = −ρ0 ∂u_ξ/∂ξ  (+ convective term u·∇ρ0 for heterogeneous ρ0, **[verify]** how it is handled in practice)
- Equation of state: p = c0² ( ρ + d·∇ρ0 + (B/2A) ρ²/ρ0 − L ρ ),  with ρ = Σ_ξ ρ_ξ

Phase 1 only uses the linear, lossless, homogeneous case: p = c0² Σ_ξ ρ_ξ.

## 2. k-space pseudospectral discretisation (staggered grid, staggered time)

Operator notation: F, F⁻¹ = forward/inverse FFT along the relevant axis or axes; k_ξ = wavenumber vector along ξ; k = |k|.

k-space correction (exact for homogeneous media in the linear case):

  κ = sinc(c_ref k Δt / 2),  with sinc(x) = sin(x)/x,

where c_ref is a reference sound speed (k-Wave default: c_ref = max(c0), optional `medium.sound_speed_ref`; read in `kspaceFirstOrder_setSoundSpeedRef.m`. In Phase 1 the medium is homogeneous, so c_ref = c0). For c0 = c_ref the scheme is exact in time: p(n Δt) = F⁻¹{cos(c0 k n Δt) F p0} (settled by test T10, `tests/test_solver2d.py`: e_inf 3.5e-14 after 200 steps in float64).

Time stepping (pressure at integer steps n, velocity at half steps n ± 1/2):

1. ∂p/∂ξ |ⁿ = F⁻¹{ i k_ξ e^{+i k_ξ Δξ/2} κ F{pⁿ} }   (shift to the staggered position; real part of the inverse 2D FFT)
2. u_ξ^{n+1/2} = u_ξ^{n−1/2} − (Δt/ρ0^{(ξ)}) ∂p/∂ξ |ⁿ    (ρ0^{(ξ)}: density interpolated on the staggered grid along ξ)
3. ∂u_ξ/∂ξ |^{n+1/2} = F⁻¹{ i k_ξ e^{−i k_ξ Δξ/2} κ F{u_ξ^{n+1/2}} }
4. ρ_ξ^{n+1} = ρ_ξⁿ − Δt ρ0 ∂u_ξ/∂ξ |^{n+1/2}
5. p^{n+1} = c0² Σ_ξ ρ_ξ^{n+1}   (+ Stokes absorption in Phase 3, power-law absorption and nonlinear terms in Phase 7)

Implementation notes:
- Settled (Phase 1): operators are stored in FFT order (`numpy.fft.fftfreq` order = `ifftshift` of k-Wave's `kx_vec`); the solver precomputes the 2D products `i k_x e^{±i k_x dx/2} κ` (and along y). k-Wave builds them in double and casts them with `DataCast`; kspace-mlx builds them in float64 on the host and casts them to the backend dtype (tests T4–T6, `tests/test_operators.py`).
- 1D FFTs along one axis vs N-D FFT with a 1D multiplier: compare the cost on MLX (Phase 5, benchmarks). Phase 1 uses 2D FFTs, as k-Wave.
- Nyquist component for even N (settled, T6 and T10): k-Wave's `kx_vec` contains −π/Δx once; the shift multiplier there is real (i(−π/Δx)e^{∓iπ/2} = ∓π/Δx), so a real field keeps a Hermitian spectrum and taking the real part of the inverse FFT loses nothing. The product of the two multipliers is −k_x², so the Nyquist mode propagates exactly like the others.

## 3. Perfectly matched layer (split-field, multiplicative form)

For each direction ξ, an absorption profile α_ξ(ξ) is non-zero only inside the PML:

  α_ξ = `PMLAlpha` · (c_ref/Δξ) · (Δ/N_pml)^4  [1/s], Δ = depth into the PML in grid points (1 … N_pml on the regular grid; on the staggered grid 0.5 … N_pml − 0.5 on the left layer and 1.5 … N_pml + 0.5 on the right one). Defaults: `PMLAlpha` = 2, `PMLSize` = 20 points (2D), `PMLInside` = true. Settled against k-Wave's `getPML` (test T7, e_inf 1.1e-16). A wave crossing the layer at normal incidence is attenuated by ∫α/c dx = 2·N_pml/5 Np = 8 Np for the defaults.

Update with PML (velocity):

  u_ξ^{n+1/2} = e^{−α_ξΔt/2} [ e^{−α_ξΔt/2} u_ξ^{n−1/2} − (Δt/ρ0) ∂p/∂ξ |ⁿ ]

Same form for ρ_ξ with the regular-grid profile; the u_ξ update uses the staggered-grid profile (settled, T7 and C1/C2).

Measured reflection (validation case C2, Phase 1). Gaussian `p0` (σ = 2.5 points), 128 × 128 grid with PML vs 384 × 384 reference grid, sensors 6 points from the PML inner edge; R = 20 log10(max_t|p_small − p_large| / max_t|p_large|), worst sensor:

| PML settings | R float64 (numpy) | R float32 (mlx) |
|---|---|---|
| no PML (α = 0) | +3.6 dB | +3.6 dB |
| α = 0.25 | −14.7 dB | −14.7 dB |
| α = 0.5 | −33.2 dB | −33.2 dB |
| α = 1 | −70.7 dB | −70.7 dB |
| 10 points, α = 2 | −80.5 dB | −80.5 dB |
| 20 points, α = 2 (default) | −124.9 dB | −104.5 dB |
| 20 points, α = 4 | −118.9 dB | −104.7 dB |

Down to about −80 dB the PML sets R and both precisions agree. Below, float32 reaches its rounding floor (about −104 dB: two float32 runs differ by about 6e-6 relative), so R in float32 measures rounding, not the PML. Acceptance criteria (Romain, 2026-12-08): float64, |R − R_kWave double| < 0.1 dB; float32, R < −90 dB at every sensor, 14 dB above the float32 floor and 9.5 dB below a PML of half the default thickness. A steeper profile (α = 4) reflects more than the default in float64: the discretised profile then causes its own reflection. This case is easy for the PML (smooth pulse, near-normal incidence); a harder case is planned for Phase 2.

`PMLInside=false` (Romain's current axisymmetric script): the PML is added outside the user grid, which is enlarged by `PMLSize` points on each side; `p0` is smoothed on the user grid before the enlargement, and `p_final` is returned on the user grid (settled, validation case C1c).

## 4. Sources and sensors

- **Initial pressure p0** (settled, Phase 1): k-Wave smooths p0 by default (`Smooth` option): the spectrum is multiplied by a 2D Blackman window (α = 0.16) built by rotation of a 1D window, symmetric along odd dimensions and periodic (N+1 points, last dropped) along even ones, then max|p0| is restored (test T8 against k-Wave's `smooth`, e_inf 6.1e-16). At the first time step: p = p0, ρ_ξ = p0 / (2 c0²) in 2D, and u_ξ(−Δt/2) = +(Δt/(2ρ0)) ∂p0/∂ξ on the staggered grid, from u(Δt/2) = −u(−Δt/2) (zero velocity at t = 0). The first recorded sample is p0 at t = 0 (validation C1, e_inf ≤ 4.2e-13 vs k-Wave double).
- **Time-varying pressure source, additive mode:** injected as a mass source into each ρ_ξ, scaled so that the amplitude is consistent with a pressure source (scaling ∝ 2Δt/(N c0 Δξ) **[verify]**), with a k-space source correction (filter ∝ cos(c_ref k Δt/2) **[verify]**). Also implement `additive-no-correction` and `dirichlet`.
- **Velocity source** (Phase 2): same logic on u_ξ (`u_mask`, `ux`, `uy`, `u_mode`). Scaling, source correction and the staggered position of the injection point **[verify]** against `kspaceFirstOrder_scaleSourceTerms.m` and a test.
- **Dirichlet pressure source** (Phase 2, used for free surfaces with p = 0): in k-Wave the split densities ρ_ξ are overwritten at the masked points at each step; the velocity on the staggered grid is not constrained, so the effective position of the reflecting plane is defined to within Δξ/2 **[verify]** with a test (C4c).
- **Source signals:** one signal for all masked points, or one signal per point (matrix N_points × Nt, points in column-major order of the mask) **[verify]** ordering against k-Wave.
- **`u_non_staggered`:** velocity shifted back to the pressure grid by a half-cell spectral shift along each axis **[verify]**; in the axisymmetric case the radial shift uses the WSWA symmetry **[verify]**.
- **Sensors:** binary mask → linear indices; recording of p and p_final (Phase 1; later u, p_max, p_rms, intensity). Ordering of points = MATLAB column-major order, i.e. `find(mask)` (settled, test T9). `p` has shape (n_points, Nt); column n is the pressure at t = n Δt.

## 5. Axisymmetric case (Phase 4)

Coordinates: x = axial, y = r ≥ 0 (radial). The divergence of the velocity contains the extra term u_r / r:

  ∂ρ_r/∂t = −ρ0 (∂u_r/∂r + u_r/r)   **[verify]** split of this term between components.

Spectral treatment along r: on the half-domain r ≥ 0, p is even in r and u_r is odd in r. k-Wave represents this with whole-sample-symmetric / whole-sample-antisymmetric (WSWA) discrete trigonometric transforms; its default `RadialSymmetry='WSWA-FFT'` computes them **with FFTs on a mirrored grid** (domain doubled along r) **[verify]**. Plan:
- implement WSWA-FFT first (reuses the FFT path, about twice the cost along r);
- consider dedicated DCT/DST Metal kernels later, only if benchmarks justify them;
- `mod(Ny, 2)` constraints and the position of the axis must match k-Wave exactly (Romain's script uses an even grid size).

## 6. Absorption

### 6.1 Stokes absorption (Phase 3; the only model of `kspaceFirstOrderAS`)

Viscous (Stokes) absorption, α = α0 ω², is the y = 2 case of the power law below: tan(π y/2) = 0 removes the dispersive term and the operator (−∇²)^{y/2−1} becomes the identity. The equation of state is local, with no k-space operator:

  p = c0² ( ρ + τ ρ0 ∇·u ),  τ = −2 α0 c0,  α0 in Np·(rad/s)⁻²·m⁻¹,

with ∇·u = Σ_ξ ∂u_ξ/∂ξ the divergence already computed for the mass equation (read in `kspaceFirstOrder2D.m` and `kspaceFirstOrder_createAbsorptionVariables.m`, k-Wave 1.4.1). In 2D it is selected with `medium.alpha_mode = 'stokes'`; `kspaceFirstOrderAS` always uses it and forces `alpha_power = 2`. Unit conversion: α0 [dB/(MHz² cm)] → Np/((rad/s)² m). Validation: plane-wave attenuation vs analytical, and vs k-Wave (C5s). Heterogeneous `alpha_coeff` maps are allowed.

### 6.2 Power-law absorption (Phase 7)

Power-law absorption α = α0 ω^y through fractional Laplacian operators (Treeby & Cox, JASA 2010):

  L = τ ∂/∂t (−∇²)^{y/2 − 1} + η (−∇²)^{(y+1)/2 − 1},
  τ = −2 α0 c0^{y−1},  η = 2 α0 c0^{y} tan(π y / 2),

applied in k-space as k^{y−2} and k^{y−1} multipliers, with the time derivative of ρ replaced by −ρ0 ∇·u. Not defined for y = 1 (tan(π/2)); k-Wave raises an error or uses a special treatment **[verify]**. Unit conversion: α0 [dB/(MHz^y cm)] → [Np/((rad/s)^y m)].
