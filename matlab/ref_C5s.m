% REF_C5S Validation case C5s: Stokes absorption, homogeneous medium (docs/progress/phase-3.md, V5s).
%   c = 1500 m/s, rho = 1000 kg/m^3, alpha_coeff = 2 dB/(MHz^2 cm), alpha_mode = 'stokes',
%   alpha_power = 2; smoothed p0 disc; sensors at increasing distances.
%   matlab -batch "addpath(genpath(getenv('KWAVE_PATH'))); cd matlab; ref_C5s"
Nx = 160; Ny = 128; dx = 1e-4;
kgrid = kWaveGrid(Nx, dx, Ny, dx);
kgrid.makeTime(1500, [], 10e-6);
medium = struct('sound_speed', 1500, 'density', 1000, 'alpha_coeff', 2, 'alpha_power', 2, 'alpha_mode', 'stokes');
[gx, gy] = ndgrid(1:Nx, 1:Ny);
source = struct('p0', 1e5 * double((gx - 50).^2 + (gy - 64).^2 <= 9));
pts = [60 64; 80 64; 100 64; 130 64; 50 100; 90 30];
sensor = struct('mask', false(Nx, Ny)); sensor.mask(sub2ind([Nx Ny], pts(:, 1), pts(:, 2))) = true;
sensor.record = {'p', 'p_final'};
opts = struct('pml_size', [20 20], 'pml_alpha', [2 2], 'pml_inside', true, 'smooth_p0', true);
out = fullfile('..', 'tests', 'reference', 'C5s.h5');
if isfile(out), delete(out); end
kmx_run_case(out, '', kgrid, medium, source, sensor, opts);
here = pwd; cd(fullfile(getenv('KWAVE_PATH'), 'private')); kv = getkWaveVersion; cd(here);
kmx_h5write(out, '/meta', struct('kwave_version', kv, 'matlab_version', version));
d = dir(out); fprintf('written %s (%.2f MB)\n', out, d.bytes / 1e6);
