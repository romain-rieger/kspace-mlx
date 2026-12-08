% REF_C2B Validation case C2b: PML sweep, broadband source near a corner (docs/progress/phase-2.md).
%   User grid 96 x 96 (dx = 0.1 mm), PML outside the user grid (PMLInside =
%   false), so that the interior is the same for every PML size. Gaussian p0
%   (sigma = 1.2 points, Smooth = false: broadband) 12 points from two edges.
%   Sensors: near the corner, along the two edges (grazing incidence on the
%   PML) and inside.
%     small  96 x 96, PML size 10 / 20 / 40, alpha 1 / 2 / 4 (9 runs);
%     large  400 x 400, same physical source and sensors (offset 152 points),
%            no reflection reaches the sensors within the time window.
%   Each run with DataCast 'off' and 'single'.
%
%   matlab -batch "addpath(genpath(getenv('KWAVE_PATH'))); cd matlab; ref_C2b"

out = fullfile('..', 'tests', 'reference', 'C2b.h5');
if isfile(out), delete(out); end

c0 = 1500; rho0 = 1000; dx = 1e-4;
N_small = 96; N_large = 400; offset = (N_large - N_small) / 2;
t_end = 170 * dx / c0;   % 170 cells of travel; first large-domain echo after ~320 cells
sigma = 1.2;             % [grid points]
src = [13 13];           % 1-based, user grid
sens = [3 3; 3 40; 3 90; 40 3; 90 3; 13 3; 48 48; 90 90];

sizes = [10 20 40]; alphas = [1 2 4];
runs = {};
for s = sizes
    for a = alphas
        runs{end + 1} = struct('name', sprintf('s%d_a%d', s, a), 'N', N_small, 'off', 0, ...
            'pml_size', s, 'pml_alpha', a); %#ok<SAGROW>
    end
end
runs{end + 1} = struct('name', 'large', 'N', N_large, 'off', offset, 'pml_size', 20, 'pml_alpha', 2);

for r = 1:numel(runs)
    R = runs{r}; N = R.N;
    kgrid = kWaveGrid(N, dx, N, dx);
    kgrid.makeTime(c0, [], t_end);
    medium.sound_speed = c0; medium.density = rho0;
    [ix, iy] = ndgrid(1:N, 1:N);
    source.p0 = exp(-((ix - src(1) - R.off).^2 + (iy - src(2) - R.off).^2) / (2 * sigma^2));
    sensor.mask = false(N, N);
    sensor.mask(sub2ind([N N], sens(:, 1) + R.off, sens(:, 2) + R.off)) = true;
    sensor.record = {'p'};
    inputs = struct('Nx', N, 'Ny', N, 'dx', dx, 'dy', dx, 'dt', kgrid.dt, 'Nt', kgrid.Nt, ...
        'sound_speed', c0, 'density', rho0, 'p0', source.p0, 'mask', sensor.mask, ...
        'pml_size', [R.pml_size R.pml_size], 'pml_alpha', [R.pml_alpha R.pml_alpha], ...
        'pml_inside', 0, 'smooth_p0', 0, 'record', 'p');
    kmx_h5write(out, ['/' R.name '/inputs'], inputs);
    for cast = {'off', 'single'}
        sd = kspaceFirstOrder2D(kgrid, medium, source, sensor, 'PMLSize', R.pml_size, ...
            'PMLAlpha', R.pml_alpha, 'PMLInside', false, 'Smooth', false, ...
            'DataCast', cast{1}, 'PlotSim', false);
        label = cast{1}; if strcmp(label, 'off'), label = 'double'; end
        kmx_h5write(out, ['/' R.name '/' label], struct('p', gather(sd.p)));
    end
    clear source sensor medium
end
here = pwd; cd(fullfile(getenv('KWAVE_PATH'), 'private')); kv = getkWaveVersion; cd(here);
kmx_h5write(out, '/meta', struct('kwave_version', kv, 'matlab_version', version));
d = dir(out);
fprintf('written %s (%.2f MB)\n', out, d.bytes / 1e6);
