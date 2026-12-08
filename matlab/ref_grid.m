% REF_GRID Reference values of kWaveGrid and makeTime (Phase 1, T2-T3).
%   matlab -batch "addpath(genpath(getenv('KWAVE_PATH'))); cd matlab; ref_grid"

out = fullfile('..', 'tests', 'reference', 'grid.h5');
if isfile(out), delete(out); end

shapes = {[128 128 1e-4 1e-4], [121 100 1e-4 8e-5], [64 1 1e-4 1e-4]};
for i = 1:numel(shapes)
    a = shapes{i};
    kgrid = kWaveGrid(a(1), a(3), a(2), a(4));
    g = struct('Nx', a(1), 'Ny', a(2), 'dx', a(3), 'dy', a(4), ...
        'kx_vec', kgrid.kx_vec, 'ky_vec', kgrid.ky_vec, 'k', kgrid.k, ...
        'x_vec', kgrid.x_vec, 'y_vec', kgrid.y_vec, 'k_max', kgrid.k_max, ...
        'kx_max', kgrid.kx_max, 'ky_max', kgrid.ky_max);
    kmx_h5write(out, sprintf('/grid%d', i), g);
end

% makeTime cases: {grid index, sound speed, cfl ([] = default), t_end ([] = default)}
cases = {{1, 1500, [], []}, {2, 1500, 0.2, []}, {2, 1480, [], 20e-6}, ...
         {1, [1400 1600; 1500 1450], [], []}, {2, 1540, 0.25, 13.3e-6}};
for i = 1:numel(cases)
    c = cases{i};
    a = shapes{c{1}};
    kgrid = kWaveGrid(a(1), a(3), a(2), a(4));
    if isempty(c{4})
        if isempty(c{3}), kgrid.makeTime(c{2}); else, kgrid.makeTime(c{2}, c{3}); end
        t_end = -1;
    else
        kgrid.makeTime(c{2}, c{3}, c{4});
        t_end = c{4};
    end
    cfl = c{3}; if isempty(cfl), cfl = -1; end
    m = struct('grid', c{1}, 'sound_speed', c{2}, 'cfl', cfl, 't_end', t_end, ...
        'dt', kgrid.dt, 'Nt', kgrid.Nt, 't_array', kgrid.t_array);
    kmx_h5write(out, sprintf('/time%d', i), m);
end
disp(['written ' out]);
