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

where c_ref is a reference sound speed (k-Wave default: c_ref = max(c0) **[verify]**).

Time stepping (pressure at integer steps n, velocity at half steps n ± 1/2):

1. ∂p/∂ξ |ⁿ = F⁻¹{ i k_ξ κ e^{+i k_ξ Δξ/2} F{pⁿ} }   (shift to the staggered position)
2. u_ξ^{n+1/2} = u_ξ^{n−1/2} − (Δt/ρ0^{(ξ)}) ∂p/∂ξ |ⁿ    (ρ0^{(ξ)}: density interpolated on the staggered grid along ξ)
3. ∂u_ξ/∂ξ |^{n+1/2} = F⁻¹{ i k_ξ κ e^{−i k_ξ Δξ/2} F{u_ξ^{n+1/2}} }
4. ρ_ξ^{n+1} = ρ_ξⁿ − Δt ρ0 ∂u_ξ/∂ξ |^{n+1/2}
5. p^{n+1} = c0² Σ_ξ ρ_ξ^{n+1}   (+ absorption and nonlinear terms in Phase 3)

Implementation notes:
- Precompute the complex operators `ddx_k_shift_pos = i k_x κ e^{+i k_x dx/2}` and `ddx_k_shift_neg = i k_x κ e^{−i k_x dx/2}` (and the same along y). Choose the convention (fftshift or not) once and test it.
- 1D FFTs along one axis vs N-D FFT with a 1D multiplier: compare the cost on MLX.
- Nyquist component for even N: check its treatment against k-Wave **[verify]**.

## 3. Perfectly matched layer (split-field, multiplicative form)

For each direction ξ, an absorption profile α_ξ(ξ) is non-zero only inside the PML:

  α_ξ = α_max (Δ/N_pml)^4 (Δ = depth into the PML in grid points); α_max expressed from `PMLAlpha` (k-Wave default 2 Np per grid point, **[verify]** the exact scaling with c_ref/Δξ), `PMLSize` default 20 points, `PMLInside` default true.

Update with PML (velocity):

  u_ξ^{n+1/2} = e^{−α_ξΔt/2} [ e^{−α_ξΔt/2} u_ξ^{n−1/2} − (Δt/ρ0) ∂p/∂ξ |ⁿ ]

Same form for ρ_ξ. Note the α profile for u_ξ is evaluated on the staggered grid **[verify]**.

`PMLInside=false` (Romain's current axisymmetric script): the PML is added outside the user grid, which is enlarged accordingly. Reproduce both options.

## 4. Sources and sensors

- **Initial pressure p0:** k-Wave smooths p0 by default (`Smooth` option, window filter in k-space **[verify]**). At t = 0: p = p0, ρ_ξ = p0 / (N c0²), and the velocity is initialised at t = −Δt/2 so that the initial particle velocity is zero by symmetry **[verify]** sign and factor.
- **Time-varying pressure source, additive mode:** injected as a mass source into each ρ_ξ, scaled so that the amplitude is consistent with a pressure source (scaling ∝ 2Δt/(N c0 Δξ) **[verify]**), with a k-space source correction (filter ∝ cos(c_ref k Δt/2) **[verify]**). Also implement `additive-no-correction` and `dirichlet`.
- **Velocity source:** same logic on u_ξ (later).
- **Sensors:** binary mask → linear indices; recording of p (and later u, p_max, p_rms, intensity). Ordering of points = MATLAB column-major order (k-Wave convention); document it and test it.

## 5. Axisymmetric case (Phase 5)

Coordinates: x = axial, y = r ≥ 0 (radial). The divergence of the velocity contains the extra term u_r / r:

  ∂ρ_r/∂t = −ρ0 (∂u_r/∂r + u_r/r)   **[verify]** split of this term between components.

Spectral treatment along r: on the half-domain r ≥ 0, p is even in r and u_r is odd in r. k-Wave represents this with whole-sample-symmetric / whole-sample-antisymmetric (WSWA) discrete trigonometric transforms; its default `RadialSymmetry='WSWA-FFT'` computes them **with FFTs on a mirrored grid** (domain doubled along r) **[verify]**. Plan:
- implement WSWA-FFT first (reuses the FFT path, about twice the cost along r);
- consider dedicated DCT/DST Metal kernels later, only if benchmarks justify them;
- `mod(Ny, 2)` constraints and the position of the axis must match k-Wave exactly (Romain's script uses an even grid size).

## 6. Absorption (Phase 3)

Power-law absorption α = α0 ω^y through fractional Laplacian operators (Treeby & Cox, JASA 2010):

  L = τ ∂/∂t (−∇²)^{y/2 − 1} + η (−∇²)^{(y+1)/2 − 1},
  τ = −2 α0 c0^{y−1},  η = 2 α0 c0^{y} tan(π y / 2),

applied in k-space as k^{y−2} and k^{y−1} multipliers, with the time derivative of ρ replaced by −ρ0 ∇·u. Not defined for y = 1 (tan(π/2)); k-Wave raises an error or uses a special treatment **[verify]**. Unit conversion: α0 [dB/(MHz^y cm)] → [Np/((rad/s)^y m)].
