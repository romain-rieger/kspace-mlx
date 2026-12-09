% REF_AS3 Validation case AS3 (docs/progress/phase-4.md, V-AS3): target-like axisymmetric case.
%   Planar piston of diameter 28.575 mm (ux additive disc, one 10-cycle Tukey burst at 1 MHz)
%   in water at 18.5 C (c = 1477.7 m/s, rho = 998.5 kg/m^3); Sylgard 184 cylinder of
%   diameter 30 mm and length 15 mm (c = 1050 m/s, rho = 1030 kg/m^3, Stokes absorption
%   alpha = 2 dB/(MHz^2 cm)) at 157 mm from the piston; air behind it as a Dirichlet
%   pressure source p = 0 (alpha_coeff = 0 there). dx = 0.3 mm, PML outside (20 points).
%   Effective sizes (docs/formulation.md §5, finding AS2: a disc r_j <= N dr acts as a radius
%   (N + 1/2) dr): piston N = round(a/dx) = 48, diameter 29.1 mm; cylinder N = 50, diameter
%   30.3 mm. The k-Wave comparison does not depend on it; for a 28.575 mm piston use
%   N = round(a/dx - 1/2) (/ship review of Phase 4, finding 4).
%   matlab -batch "addpath(genpath(getenv('KWAVE_PATH'))); cd matlab; ref_AS3"
dx = 0.3e-3; Nx = 600; Ny = 100; f0 = 1e6;
c_w = 1477.7; rho_w = 998.5; c_s = 1050; rho_s = 1030; alpha_s = 2;
ix_piston = 8;                                           % piston plane (1-based index)
ix_s1 = ix_piston + round(157e-3 / dx);                  % front face of the cylinder
ix_s2 = ix_s1 + round(15e-3 / dx);                       % back face: air from here on
ir_s = round(15e-3 / dx);                                % cylinder radius (points beyond the axis)
ir_p = round(28.575e-3 / 2 / dx);                        % piston radius
kgrid = kWaveGrid(Nx, dx, Ny, dx);
kgrid.makeTime(c_w, 0.3, 150e-6);
medium = struct();
medium.sound_speed = c_w * ones(Nx, Ny); medium.density = rho_w * ones(Nx, Ny);
medium.alpha_coeff = zeros(Nx, Ny);
medium.sound_speed(ix_s1:ix_s2 - 1, 1:ir_s + 1) = c_s;
medium.density(ix_s1:ix_s2 - 1, 1:ir_s + 1) = rho_s;
medium.alpha_coeff(ix_s1:ix_s2 - 1, 1:ir_s + 1) = alpha_s;
air = false(Nx, Ny); air(ix_s2:end, :) = true;
disc = false(Nx, Ny); disc(ix_piston, 1:ir_p + 1) = true;
source = struct('p_mask', air, 'p', zeros(1, kgrid.Nt), 'p_mode', 'dirichlet', ...
    'u_mask', disc, 'ux', 0.05 * kmx_tone_burst(kgrid.dt, f0, 10), 'u_mode', 'additive');
z = [50 100 140 150 155 160 165 170] * 1e-3;
pts = [ix_piston + round(z' / dx), ones(numel(z), 1);
       ix_piston + round(100e-3 / dx), 1 + round(10e-3 / dx);
       ix_piston + round(165e-3 / dx), 1 + round(16e-3 / dx)];
sensor = struct('mask', false(Nx, Ny), 'record', {{'p', 'p_max_all', 'p_final'}});
sensor.mask(sub2ind([Nx Ny], pts(:, 1), pts(:, 2))) = true;
opts = struct('pml_size', [20 20], 'pml_alpha', [2 2], 'pml_inside', false, 'smooth_p0', true, ...
    'axisymmetric', true);
out = fullfile('..', 'tests', 'reference', 'AS3.h5');
if isfile(out), delete(out); end
kmx_run_case(out, '', kgrid, medium, source, sensor, opts);
here = pwd; cd(fullfile(getenv('KWAVE_PATH'), 'private')); kv = getkWaveVersion; cd(here);
kmx_h5write(out, '/meta', struct('kwave_version', kv, 'matlab_version', version));
d = dir(out); fprintf('written %s (%.2f MB), Nt = %d\n', out, d.bytes / 1e6, kgrid.Nt);
