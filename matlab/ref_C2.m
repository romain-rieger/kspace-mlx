% REF_C2 Validation case C2: PML performance (docs/progress/phase-1.md).
%   Same Gaussian p0 (sigma = 2.5 points, Smooth = false) and the same
%   physical sensor positions on:
%     small  128 x 128 grid, default PML inside (20 points, alpha 2);
%     large  384 x 384 grid, same dx, PML far enough that nothing it reflects
%            reaches the sensors within the time window.
%   Sensors lie 6 points from the inner edge of the small-domain PML
%   (5 interior points between the sensor and the first PML point).
%   Each domain is run with DataCast 'off' and 'single'.
%
%   matlab -batch "addpath(genpath(getenv('KWAVE_PATH'))); cd matlab; ref_C2"

out = fullfile('..', 'tests', 'reference', 'C2.h5');
if isfile(out), delete(out); end

c0 = 1500; rho0 = 1000; dx = 1e-4;
t_end = 12e-6;         % large-domain PML echo reaches the sensors after ~20 us
pml_size = 20; pml_alpha = 2;
sigma = 2.5;           % [grid points]
% sensor offsets from the source point (grid points). Small grid: centre index
% 65, PML on indices 1-20 and 109-128; sensors at 26 and 103, i.e. 6 points
% from the PML inner edge
offsets = [-39 0; 0 -39; 38 0; 0 38; -39 -39; 38 38];

domains = struct('name', {'small', 'large'}, 'N', {128, 384});
for dom = domains
    N = dom.N;
    kgrid = kWaveGrid(N, dx, N, dx);
    kgrid.makeTime(c0, [], t_end);
    medium.sound_speed = c0; medium.density = rho0;
    centre = N/2 + 1;                       % index of x = 0 (even N)
    [ix, iy] = ndgrid(1:N, 1:N);
    source.p0 = exp(-((ix - centre).^2 + (iy - centre).^2) / (2 * sigma^2));
    sensor.mask = false(N, N);
    sensor.mask(sub2ind([N N], centre + offsets(:, 1), centre + offsets(:, 2))) = true;
    sensor.record = {'p'};

    inputs = struct('Nx', N, 'Ny', N, 'dx', dx, 'dy', dx, 'dt', kgrid.dt, 'Nt', kgrid.Nt, ...
        'sound_speed', c0, 'density', rho0, 'p0', source.p0, 'mask', sensor.mask, ...
        'pml_size', [pml_size pml_size], 'pml_alpha', [pml_alpha pml_alpha], ...
        'pml_inside', 1, 'smooth_p0', 0, 'record', strjoin(sensor.record, ','));
    kmx_h5write(out, ['/' dom.name '/inputs'], inputs);
    for cast = {'off', 'single'}
        sd = kspaceFirstOrder2D(kgrid, medium, source, sensor, 'PMLSize', pml_size, ...
            'PMLAlpha', pml_alpha, 'Smooth', false, 'DataCast', cast{1}, 'PlotSim', false);
        name = cast{1}; if strcmp(name, 'off'), name = 'double'; end
        kmx_h5write(out, ['/' dom.name '/' name], struct('p', sd.p));
    end
    clear source sensor medium
end
here = pwd; cd(fullfile(getenv('KWAVE_PATH'), 'private')); kv = getkWaveVersion; cd(here);
kmx_h5write(out, '/meta', struct('kwave_version', kv, 'matlab_version', version));
disp(['written ' out]);
