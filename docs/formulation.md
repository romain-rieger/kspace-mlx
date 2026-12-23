# Numerical formulation (working notes)

Status: draft written from the published k-Wave papers. Every item marked **[verify]** must be checked against the papers / k-Wave manual and settled by a validation test before it is relied upon.

## 1. Governing equations (first-order, lossy, nonlinear form)

Coupled first-order equations solved by k-Wave (Treeby et al., JASA 2012):

- Momentum: ∂u/∂t = −(1/ρ0) ∇p
- Mass (split into Cartesian components ρ_ξ, ξ ∈ {x, y}): ∂ρ_ξ/∂t = −ρ0 ∂u_ξ/∂ξ  (linear form: no convective term u·∇ρ0 in the linear solver of k-Wave; settled by C4, e_inf ≤ 2.1e-13 vs k-Wave double)
- Equation of state: p = c0² ( ρ + d·∇ρ0 + (B/2A) ρ²/ρ0 − L ρ ),  with ρ = Σ_ξ ρ_ξ

Without `BonA` the equations are linear: p = c0² Σ_ξ ρ_ξ, plus the absorption terms of §6 (Stokes or power law); the nonlinear terms are in §7.

**Heterogeneous media** (settled, Phase 3, validations C4, C4b, C4c vs k-Wave 1.4.1):
- c0, ρ0 and `alpha_coeff` may be maps on the grid. The k-space operator uses c_ref = max(c0) unless `sound_speed_ref` is given; the PML also uses c_ref.
- ρ0 is needed on the staggered grids for the momentum equation: ρ0,sgx(x + Δx/2) = ½(ρ0(x) + ρ0(x + Δx)), the linear interpolation of k-Wave (`interpn`), with the last row (last column for y) left at ρ0. The mass equation uses ρ0 on the regular grid.
- Sources are scaled with c0 at each source point; with a single signal row, c0 at the first mask point (column-major order) is used for every point (C4_pmlout).
- With the PML outside the user grid, the medium maps are extended by replicating the edge values; p0 and masks are padded with zeros.
- A sharp interface between two homogeneous layers gives a reflection coefficient biased by O((kΔx)²): R = −0.1718 instead of −0.1621 for water / PDMS-like at 15 points per wavelength (A4), the same as k-Wave. The density contrast does not limit stability up to ρ2/ρ1 = 100 over 5000 steps at CFL 0.3 (C4b).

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
5. p^{n+1} = c0² Σ_ξ ρ_ξ^{n+1}   (+ absorption terms, §6, and nonlinear terms, §7)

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
- **Time-varying pressure source** (settled, Phase 2, validation C3a–d, e_inf ≤ 4.6e-14 vs k-Wave double). Scaling of the signal s (N = 2): `additive` and `additive-no-correction` × 2Δt/(N c0 Δx), with Δx (the x spacing) used for both directions, also when Δx ≠ Δy; `dirichlet` × 1/(N c0²). The scaled value is a mass source added to each split density ρ_x, ρ_y (or written into both, for `dirichlet`). `additive`: the masked values are placed in a zero field, filtered by the k-space source correction cos(c_ref |k| Δt/2) and added everywhere; `additive-no-correction`: added at the masked points only. Plane-wave check (A1): a full-width line source radiates p = s on both sides (jump condition: mass source of surface rate Q = 2s/c0, [u] = Q/ρ0), monopole; measured amplitude error ≤ 3.4e-3.
- **Velocity source** (settled, Phase 2, C3e–g): `ux` × 2 c0 Δt/Δx, `uy` × 2 c0 Δt/Δy for the additive modes, unscaled for `dirichlet`; applied to u_x, u_y on their staggered grids (x + Δx/2, y + Δy/2), right after the velocity update. A full-width line source radiates p = ±ρ0 c0 u0 forward/backward (force source, [p] = 2 ρ0 c0 u0): a **dipole** (A1). A strip source in free field (`additive`) has the far-field directivity of the pressure-release-baffle model |cos θ · sinc(ka sin θ)|, not that of the rigid-baffle piston |sinc(ka sin θ)| (A2: e_2 0.062 vs 0.096 at ka = 6.5). `dirichlet` behaves as a moving rigid strip without baffle (closer to the rigid-baffle model at mid angles, more radiation near grazing incidence). Consequence for a transducer modelled by a velocity source: the radiated power and the off-axis field differ from those of a baffled piston; W = ½ ρ c u0² A holds for the forward plane wave only.
- **Order within a time step:** u update, velocity source, ρ update, pressure source, equation of state, then (first step only) p0, then recording. A source whose signal has L columns acts at the steps t_index = 1 … L (1-based).
- **Dirichlet pressure source** (settled, Phase 3, used for free surfaces with p = 0): the split densities ρ_ξ are overwritten at the masked points at each step; the velocity on the staggered grid is not constrained. With Stokes absorption, p = c0²(ρ_x + ρ_y + τ ρ0 ∇·u) differs from the imposed value where `alpha_coeff` > 0 on the mask (same in k-Wave; kspace-mlx warns): a free surface needs `alpha_coeff` = 0 on its cells. An "air" half-space with p = 0 reflects with R = −1 to within 8e-4 at 0° and 30° (image method, C4c), and the effective reflecting plane lies 0.15–0.17 Δx before the first masked cell. `source.p0` and `source.p` cannot be used together (as in k-Wave).
- **Source signals** (settled, C3d, C3g): one signal (1 row) for all masked points, or one row per point, in the column-major order of the mask.
- **`u_non_staggered`** (settled, C3): u_x shifted back to the pressure grid by the 1D spectral shift exp(−i k_x Δx/2) along x only, u_y likewise along y. In the axisymmetric case (settled, Phase 4, AS1) k-Wave applies the same periodic half-cell shift along r on the Ny grid, without the WSWA extension; kspace-mlx does the same (AS1 records `u_non_staggered`: e_inf ≤ 1.3e-10 vs double).
- **Sensors** (settled, Phase 2, C3: e_inf ≤ 4.6e-14 vs double): binary mask, points in MATLAB column-major order (`find(mask)`, test T9). Outputs: `p` (n_points, n_rec), `p_max`, `p_min`, `p_rms` (rms over the recorded steps), `p_max_all`, `p_min_all`, `p_final`, `ux`, `uy` (staggered), `ux_non_staggered`, `uy_non_staggered`, `ux_final`, `uy_final`, `Ix`, `Iy` = p · u_non_staggered moved by half a time step with a periodic Fourier interpolation along time (k-Wave `fourierShift`), `Ix_avg`, `Iy_avg` (time means). Fields `*_all`, `*_final` are on the user grid (PML excluded when `pml_inside=False`). `record_start_index` (1-based) keeps the steps record_start_index … Nt.

### 4.1 Precision of the float32 GPU backend (Phase 2, F1–F3)
The float32 scheme error vs the exact solution grows roughly linearly with the number of steps (systematic rounding of the spectral operators and transforms, not a random walk). Its size is set by the FFT: `mx.fft` on the GPU has a relative error of 3.5–5e-7 per 2D transform, about three times that of a float32 FFT with accurate twiddle factors. kspace-mlx therefore uses its own Metal FFT kernel (`kspace_mlx/fft_metal.py`: mixed-radix Stockham, twiddle table computed in float64 and rounded once; 1.1–1.7e-7). Measurements on a periodic 2048 × 1024 grid, 1 MHz packet, 26 000 steps: see `docs/progress/phase-2.md` (F1). Notes: numpy's float32 FFT computes internally in float64 (its error is the output rounding floor, 2.5e-8, for any N), so it is not a float32 reference; MLX's float32 `matmul` on the GPU has an error of about 8e-4 (reduced-precision inputs), which rules out matmul-based FFTs.

## 5. Axisymmetric case (Phase 4)

Settled in Phase 4 (`docs/progress/phase-4.md`). Implementation: `kspace_mlx/radial.py`, `kspace_mlx/solver_as.py`. Conventions read in k-Wave 1.4.1 (`kspaceFirstOrderAS.m`, `getPML.m`), not transcribed; equations from Treeby et al., JASA 148(4) 2020.

**Coordinates.** x is axial (first array axis), y = r ≥ 0 is radial (second axis), with the axis on the first column: r_j = j Δr, j = 0 … Ny−1. The staggered radial velocity u_r lives at r_j + Δr/2.

**Equations.** Those of §1–§2, with the radial divergence in cylindrical form:

  ∂ρ_r/∂t = −ρ0 (∂u_r/∂r + u_r/r),  ∂ρ_x/∂t = −ρ0 ∂u_x/∂x,

so the u_r/r term goes entirely to the radial split density ρ_r (this settles the former **[verify]**). The momentum equation and the equation of state are unchanged.

**WSWA-FFT radial transform** (`RadialSymmetry='WSWA-FFT'`, k-Wave's default; the only option implemented). Each field is extended along r to 4 Ny points, then differentiated with ordinary FFTs on the extended grid:
- p and u_x: even about r = 0 (whole-sample symmetric, the sample at r = 0 is not repeated) and odd about r = Ny Δr: [f, 0, −f reversed (without j = 0), −f, 0, f reversed (without j = 0)];
- u_r (staggered): odd about r = 0 and even about Ny Δr, half-sample: [f, f reversed, −f, −f reversed] with the signs fixed by the staggering;
- u_r/r: the opposite parity of u_r.

The k-space operator κ = sinc(c_ref |k| Δt/2) and the staggering shifts e^{±i k Δ/2} use |k| of the extended grid; the x derivatives are also taken on the extended grid. Only the first Ny columns are kept after each inverse transform. The radial divergence is ∂u_r/∂r + u_r/r = F⁻¹{κ e^{−i k_r Δr/2} (i k_r F{u_r} + F{u_r/r})}, with u_r/r evaluated at the staggered points r_j + Δr/2 (no division at r = 0). Tests: R1 (band-limited gradient), R2 (agreement with a modal expansion, ≤ 6e-15), R3 (symmetries, exact).

**Sources and smoothing.** Additive sources are mirrored with the symmetry of their field (`uy` is u_r). The initial pressure p0 is smoothed on the extended 4 Ny grid, then trimmed (S3: < 1e-14 vs k-Wave).

**PML.** Along x as in 2D. Along r, on the outer side only (r = Ny Δr), none at the axis. With `pml_inside=False` the grid is enlarged by pml_x on both axial sides and pml_y on the outer radial side; the medium maps are extended by edge replication on the same sides; outputs are returned on the user grid.

**Absorption.** Any `alpha_coeff` selects Stokes absorption (§6.1), as in `kspaceFirstOrderAS`.

**Effective piston radius (AS2).** A source disc r_j ≤ N_a Δr represents the annuli [r_j − Δr/2, r_j + Δr/2], hence a piston of radius a_eff = (N_a + ½) Δr. With this radius, the on-axis CW amplitude matches the exact baffled-piston solution to 2.0e-3 of 2P (N_a Δr or (N_a + 1) Δr give 6e-2). To model a piston of radius a, choose N_a = a/Δr − ½.

**Energy near the axis (E1).** For the discrete acoustic energy E = Σ 2πr [p²/(2ρc²) + ρ u^{n−½}·u^{n+½}/2] Δx Δr (each field at its own points), the relative drift over the run is 2.1e-4 for a p0 ring at r = 60 Δr, but a disc on the axis loses 1.5e-2–1.7e-2 of E in the first steps, then E stays constant. The same quantity is conserved to 4e-10 by the 2D Cartesian scheme, and the axisymmetric scheme matches `kspaceFirstOrderAS` to 1e-10 (AS1), so this is a property of the WSWA-FFT scheme near the axis, not of this implementation. Interpretation (not proven): the radial gradient and divergence are not exactly adjoint in the r-weighted inner product. The on-axis amplitude itself is accurate (AS2).

**Validation.** AS1 (p0, piston, focus, heterogeneous) and AS3 (target-like case: piston, Sylgard cylinder, air) vs `kspaceFirstOrderAS`: e_inf ≤ 1.3e-10 (numpy vs double), ≤ 6.8e-5 (mlx vs single).

**Real-to-real implementation (Phase 6a, default).** The extended fields only contain the Ny odd harmonics k_q = (2q + 1) π / (2 Ny Δr), q = 0 … Ny − 1, so the same operators are written on that basis (Martucci, IEEE Trans. Signal Process. 42(5), 1994): p and u_x at the nodes, f(r_j) = Σ_q a_q cos(k_q r_j), a = DCT-III(f) / Ny, f = DCT-II(a) / 2; u_r at the staggered points, Σ_q b_q sin(k_q r_{j+½}), b = DST-IV(f) / Ny; u_r / r there, Σ_q c_q cos(k_q r_{j+½}), c = DCT-IV(f) / Ny (scipy.fft normalisations). The radial derivative from the nodes to the staggered points multiplies a_q by −k_q (cos → sin), from the staggered points to the nodes b_q by +k_q (sin → cos); the shift of u_r / r back to the nodes is the identity on c_q. κ, the source correction and the axial operators are those of the mirrored grid restricted to the odd columns. Each transform is a twiddled DFT of length 2 Ny of the zero-padded field (any Ny), followed by the FFT along x. The two paths are the same linear maps: D3 (`tests/test_radial_dtt.py`) gives 1.6e-14 (numpy) and 9.1e-6 (mlx) over 120 steps; switch `radial.RADIAL_DTT`.

**Not implemented.** Other `RadialSymmetry` options (WSWA, WSWS, WSWS-FFT).

## 6. Absorption

### 6.1 Stokes absorption (Phase 3; the only model of `kspaceFirstOrderAS`)

Viscous (Stokes) absorption, α = α0 ω², is the y = 2 case of the power law below: tan(π y/2) = 0 removes the dispersive term and the operator (−∇²)^{y/2−1} becomes the identity. The equation of state is local, with no k-space operator:

  p = c0² ( ρ + τ ρ0 ∇·u ),  τ = −2 α0 c0,  α0 in Np·(rad/s)⁻²·m⁻¹,

with ∇·u = Σ_ξ ∂u_ξ/∂ξ the divergence already computed for the mass equation (read in `kspaceFirstOrder2D.m` and `kspaceFirstOrder_createAbsorptionVariables.m`, k-Wave 1.4.1). In 2D it is selected with `medium.alpha_mode = 'stokes'`; `kspaceFirstOrderAS` always uses it and forces `alpha_power = 2`. Unit conversion: α0 [dB/(MHz² cm)] → Np/((rad/s)² m): α0 = 100 α (10⁻⁶/2π)² / (20 log10 e). Heterogeneous `alpha_coeff` maps are allowed (C4_absorbing).

**Discrete dispersion relation** (settled, Phase 3, H4). τ multiplies ∇·u evaluated at the half step, so the discrete scheme does not reproduce α0 ω² exactly. For a plane wave e^{i(kx − ωt)} the update gives

  4 sin²(ωΔt/2) = (c0 k κ Δt)² · A,  A = 1 − τ (1 − e^{iωΔt}) / Δt,

i.e. k = (2/(c0 Δt)) arcsin( sin(ωΔt/2) / √A ). Measured attenuation and phase speed match this relation to 2e-5 and 1e-6 (test H4, both backends). The relative deviation of the phase speed from the continuous model is about α c0 Δt/2 (2.3e-4 at 2 dB/(MHz² cm), 1 MHz, CFL 0.2); for the target case it is about 5e-4, i.e. 0.04 rad of phase over 15 mm of sample. k-Wave has the same scheme (C5s, e_inf ≤ 1.6e-13 vs double).

### 6.2 Power-law absorption (Phase 7, 2D only)

Power-law absorption α = α0 ω^y through fractional Laplacian operators (Treeby & Cox, JASA 127(5), 2010), local in time:

  p = c0² ( ρ + τ F⁻¹{k^{y−2} F{ρ0 ∇·u}} − η F⁻¹{k^{y−1} F{ρ}} ),
  τ = −2 α0 c0^{y−1},  η = 2 α0 c0^{y} tan(π y / 2),  k^{(·)} = 0 where infinite (k = 0),

with α0 [dB/(MHz^y cm)] converted to Np/((rad/s)^y m) (conventions read in k-Wave 1.4.1, `kspaceFirstOrder_createAbsorptionVariables.m`). Selected by `alpha_coeff` / `alpha_power` without `alpha_mode = 'stokes'`; 0 ≤ y < 3, scalar; y = 1 only with `alpha_mode = 'no_dispersion'` (η = 0). `no_absorption` sets τ = 0; `alpha_sign` changes the signs of τ, η; `alpha_filter` (centred k-space filter) multiplies both operators.

**Dispersion relation of the model.** For a plane wave e^{i(kx − ωt)}:

  ω² = c0² k² (1 + i ω τ k^{y−2} − η k^{y−1}).

α = Im k follows α0 ω^y, and the phase speed follows the Kramers-Kronig law 1/c = 1/c0 + α0 tan(πy/2) ω^{y−1}, to first order in α0 c0 ω^{y−1} only: at α0 = 2 dB/(MHz^{1.5} cm), c0 = 1500 m/s, α is 2.3 % below α0 ω^y at 2 MHz. Tests A5 compare the solver with this relation.

## 7. Nonlinearity (Phase 7)

Selected by the presence of `medium.BonA` (also `BonA` = 0, which keeps the convective term), as in k-Wave 1.4.1; 2D and axisymmetric (Treeby et al., JASA 131(6), 2012; Treeby et al., JASA 148(4), 2020). With ρ = Σ_ξ ρ_ξ:

- mass: ρ_ξ^{n+1} = pml (pml ρ_ξ^n − Δt (2ρ^n + ρ0) ∂u_ξ/∂ξ);
- equation of state: p = c0² ( ρ + (B/2A) ρ²/ρ0 + absorption terms of §6 ).

The absorption terms keep ρ0 ∇·u. Momentum equation and sources are unchanged. Validation: A6 (Fubini solution before the shock, harmonics 1–3 to 1.2e-4 of the source amplitude), V-C6 and V-C6as vs k-Wave.

