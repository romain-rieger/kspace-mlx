% REF_C4B Validation case C4b: strong density contrast (docs/progress/phase-3.md, V4b).
%   Same sound speed (1500 m/s) on both sides; density 1000 kg/m^3 for x < x_i and
%   1000 * ratio beyond, ratio = 2, 10, 100. Smoothed p0 disc in layer 1, 5000 time
%   steps (CFL 0.3), PML inside (20 points). Checks the stability of the scheme
%   with large density jumps and the match with k-Wave.
%   matlab -batch "addpath(genpath(getenv('KWAVE_PATH'))); cd matlab; ref_C4b"
Nx = 128; Ny = 128; dx = 1e-4; ix_i = 70;
here = pwd; cd(fullfile(getenv('KWAVE_PATH'), 'private')); kv = getkWaveVersion; cd(here);
for ratio = [2 10 100]
    kgrid = kWaveGrid(Nx, dx, Ny, dx);
    kgrid.makeTime(1500);
    kgrid.setTime(5000, kgrid.dt);
    medium = struct('sound_speed', 1500, 'density', 1000 * ones(Nx, Ny));
    medium.density(ix_i:end, :) = 1000 * ratio;
    [gx, gy] = ndgrid(1:Nx, 1:Ny);
    source = struct('p0', 1e5 * double((gx - 50).^2 + (gy - 64).^2 <= 16));
    pts = [40 64; 60 64; 68 64; 72 64; 90 64; 60 30; 80 100; 64 20];
    sensor = struct('mask', false(Nx, Ny)); sensor.mask(sub2ind([Nx Ny], pts(:, 1), pts(:, 2))) = true;
    sensor.record = {'p'};   % p_final omitted: ~5e-6 of p0 after 5000 steps (float32 floor; Romain, 2026-12-09)
    opts = struct('pml_size', [20 20], 'pml_alpha', [2 2], 'pml_inside', true, 'smooth_p0', true);
    out = fullfile('..', 'tests', 'reference', sprintf('C4b_rho%d.h5', ratio));
    if isfile(out), delete(out); end
    kmx_run_case(out, '', kgrid, medium, source, sensor, opts);
    kmx_h5write(out, '/meta', struct('kwave_version', kv, 'matlab_version', version));
    d = dir(out); fprintf('written %s (%.2f MB)\n', out, d.bytes / 1e6);
end
