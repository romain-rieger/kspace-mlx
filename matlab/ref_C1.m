% REF_C1 Validation case C1: homogeneous, lossless medium, initial pressure p0.
%   Three variants (docs/progress/phase-1.md):
%     C1a  128 x 128, dx = dy, default PML (inside, 20 points, alpha 2)
%     C1b  121 x 100, dx ~= dy, PMLSize = [16 12], PMLAlpha = [2 3]
%     C1c  as C1a with PMLInside = false, PMLSize = [10 14]
%   Each variant is run with DataCast 'off' and 'single'. Inputs and outputs
%   are written to tests/reference/C1.h5.
%
%   matlab -batch "addpath(genpath(getenv('KWAVE_PATH'))); cd matlab; ref_C1"

out = fullfile('..', 'tests', 'reference', 'C1.h5');
if isfile(out), delete(out); end

c0 = 1500;      % [m/s]
rho0 = 1000;    % [kg/m^3]

variants = struct( ...
    'name',       {'C1a',          'C1b',          'C1c'}, ...
    'N',          {[128 128],      [121 100],      [128 128]}, ...
    'd',          {[1e-4 1e-4],    [1e-4 8e-5],    [1e-4 1e-4]}, ...
    'pml_size',   {[20 20],        [16 12],        [10 14]}, ...
    'pml_alpha',  {[2 2],          [2 3],          [2 2]}, ...
    'pml_inside', {true,           true,           false});

for v = variants
    kgrid = kWaveGrid(v.N(1), v.d(1), v.N(2), v.d(2));
    kgrid.makeTime(c0);

    medium.sound_speed = c0;
    medium.density = rho0;

    % off-centre disc of radius 5 points, amplitude 1 Pa
    [ix, iy] = ndgrid(1:v.N(1), 1:v.N(2));
    cx = round(0.45 * v.N(1)); cy = round(0.55 * v.N(2));
    source.p0 = double((ix - cx).^2 + (iy - cy).^2 <= 25);

    % six point sensors (1-based indices); the last two lie inside the PML
    % when the PML is inside the grid
    pts = [round(0.5 * v.N(1)),  round(0.5 * v.N(2));
           round(0.65 * v.N(1)), round(0.4 * v.N(2));
           round(0.3 * v.N(1)),  round(0.7 * v.N(2));
           round(0.78 * v.N(1)), round(0.78 * v.N(2));
           8,                    round(0.5 * v.N(2));
           round(0.5 * v.N(1)),  v.N(2) - 5];
    sensor.mask = false(v.N);
    sensor.mask(sub2ind(v.N, pts(:, 1), pts(:, 2))) = true;
    sensor.record = {'p', 'p_final'};

    inputs = struct('Nx', v.N(1), 'Ny', v.N(2), 'dx', v.d(1), 'dy', v.d(2), ...
        'dt', kgrid.dt, 'Nt', kgrid.Nt, 'sound_speed', c0, 'density', rho0, ...
        'p0', source.p0, 'mask', sensor.mask, 'pml_size', v.pml_size, ...
        'pml_alpha', v.pml_alpha, 'pml_inside', double(v.pml_inside), 'smooth_p0', 1, ...
        'record', strjoin(sensor.record, ','));
    kmx_h5write(out, ['/' v.name '/inputs'], inputs);

    for cast = {'off', 'single'}
        sd = kspaceFirstOrder2D(kgrid, medium, source, sensor, ...
            'PMLSize', v.pml_size, 'PMLAlpha', v.pml_alpha, ...
            'PMLInside', v.pml_inside, 'DataCast', cast{1}, 'PlotSim', false);
        res = struct('p', sd.p, 'p_final', sd.p_final);
        name = cast{1}; if strcmp(name, 'off'), name = 'double'; end
        kmx_h5write(out, ['/' v.name '/' name], res);
    end
    clear source sensor medium
end
here = pwd; cd(fullfile(getenv('KWAVE_PATH'), 'private')); kv = getkWaveVersion; cd(here);
kmx_h5write(out, '/meta', struct('kwave_version', kv, 'matlab_version', version));
disp(['written ' out]);
