% REF_C3 Validation case C3: time-varying pressure and velocity sources, all sensor outputs.
%   Variants (docs/progress/phase-2.md):
%     C3a  pressure line source, tone burst, p_mode 'additive'
%     C3b  same, 'additive-no-correction'
%     C3c  same, 'dirichlet'
%     C3d  line array, one delayed signal per point (steered beam), 'additive'
%     C3e  velocity line source (ux), u_mode 'additive', record_start_index = 100
%     C3f  ux and uy on two lines, u_mode 'dirichlet'
%     C3g  ux one signal per point, 'additive', plus p0 and PMLInside = false
%   Each variant is run with DataCast 'off' and 'single' and written to
%   tests/reference/C3<x>.h5 (one file per variant, < 5 MB each).
%
%   matlab -batch "addpath(genpath(getenv('KWAVE_PATH'))); cd matlab; ref_C3"

c0 = 1500; rho0 = 1000; f0 = 1e6; n_cycles = 5;
record = {'p', 'p_max', 'p_min', 'p_rms', 'p_max_all', 'p_min_all', 'p_final', ...
          'u', 'u_non_staggered', 'u_final', 'I', 'I_avg'};

here = pwd; cd(fullfile(getenv('KWAVE_PATH'), 'private')); kv = getkWaveVersion; cd(here);

variants = {'C3a', 'C3b', 'C3c', 'C3d', 'C3e', 'C3f', 'C3g'};
for iv = 1:numel(variants)
    name = variants{iv};
    if any(strcmp(name, {'C3a', 'C3b', 'C3c'}))
        Nx = 160; Ny = 128; dx = 1e-4; dy = 1e-4;
    else
        Nx = 141; Ny = 120; dx = 1e-4; dy = 8e-5;
    end
    kgrid = kWaveGrid(Nx, dx, Ny, dy);
    kgrid.makeTime(c0, [], 10e-6);
    medium.sound_speed = c0; medium.density = rho0;

    % tone burst: n_cycles at f0, Tukey window (ratio 0.2), sampled at dt
    nb = round(n_cycles / f0 / kgrid.dt);
    tb = (0:nb - 1) * kgrid.dt;
    w = ones(1, nb); x = (0:nb - 1) / (nb - 1); a = 0.2;
    w(x < a/2) = 0.5 * (1 + cos(2*pi/a * (x(x < a/2) - a/2)));
    w(x > 1 - a/2) = 0.5 * (1 + cos(2*pi/a * (x(x > 1 - a/2) - 1 + a/2)));
    burst = sin(2*pi*f0*tb) .* w;

    % line along y at x index ix0, from iy1 to iy2 (1-based)
    ix0 = round(Nx / 4); iy1 = round(0.35 * Ny); iy2 = round(0.65 * Ny);
    line = false(Nx, Ny); line(ix0, iy1:iy2) = true;

    source = struct();
    pml_size = [20 20]; pml_alpha = [2 2]; pml_inside = true; start_index = 1;
    switch name
        case {'C3a', 'C3b', 'C3c'}
            modes = struct('C3a', 'additive', 'C3b', 'additive-no-correction', 'C3c', 'dirichlet');
            source.p_mask = line; source.p = 1e5 * burst; source.p_mode = modes.(name);
        case 'C3d'
            source.p_mask = line;
            ys = ((iy1:iy2) - (iy1 + iy2)/2) * dy;              % element positions along y
            delays = ys * sind(20) / c0; delays = delays - min(delays);
            nd = round(max(delays) / kgrid.dt);
            sig = zeros(numel(ys), nb + nd);
            for k = 1:numel(ys)
                s = round(delays(k) / kgrid.dt);
                sig(k, s + 1:s + nb) = 1e5 * burst;             % rows in column-major order of p_mask
            end
            source.p = sig; source.p_mode = 'additive';
        case 'C3e'
            source.u_mask = line; source.ux = 0.05 * burst; source.u_mode = 'additive';
            start_index = 100;
        case 'C3f'
            mask2 = line; mask2(round(0.6 * Nx), round(0.2 * Ny):round(0.3 * Ny)) = true;
            source.u_mask = mask2; source.ux = 0.05 * burst; source.uy = 0.03 * burst;
            source.u_mode = 'dirichlet';
        case 'C3g'
            source.u_mask = line;
            np_ = nnz(line);
            source.ux = 0.05 * ((1:np_).' / np_) * burst;        % amplitude varies along the line
            source.u_mode = 'additive';
            [gx, gy] = ndgrid(1:Nx, 1:Ny);
            source.p0 = 2e4 * double((gx - round(0.7 * Nx)).^2 + (gy - round(0.5 * Ny)).^2 <= 16);
            pml_inside = false; pml_size = [10 12];
    end

    % sensors: points on the beam axis, off axis, near the source, in the PML
    pts = [round(0.35*Nx) round(0.5*Ny); round(0.5*Nx) round(0.5*Ny); round(0.75*Nx) round(0.5*Ny);
           round(0.5*Nx) round(0.3*Ny); round(0.6*Nx) round(0.75*Ny); ix0 + 2, round(0.5*Ny);
           round(0.9*Nx) round(0.6*Ny); round(0.4*Nx) 6];
    sensor.mask = false(Nx, Ny);
    sensor.mask(sub2ind([Nx Ny], pts(:, 1), pts(:, 2))) = true;
    sensor.record = record;
    sensor.record_start_index = start_index;

    inputs = struct('Nx', Nx, 'Ny', Ny, 'dx', dx, 'dy', dy, 'dt', kgrid.dt, 'Nt', kgrid.Nt, ...
        'sound_speed', c0, 'density', rho0, 'mask', sensor.mask, 'record', strjoin(record, ','), ...
        'record_start_index', start_index, 'pml_size', pml_size, 'pml_alpha', pml_alpha, ...
        'pml_inside', double(pml_inside), 'smooth_p0', 1);
    f = fieldnames(source);
    for k = 1:numel(f)
        inputs.(f{k}) = source.(f{k});
    end
    out = fullfile('..', 'tests', 'reference', [name '.h5']);
    if isfile(out), delete(out); end
    kmx_h5write(out, '/inputs', inputs);

    for cast = {'off', 'single'}
        sd = kspaceFirstOrder2D(kgrid, medium, source, sensor, 'PMLSize', pml_size, ...
            'PMLAlpha', pml_alpha, 'PMLInside', pml_inside, 'DataCast', cast{1}, ...
            'DataRecast', false, 'PlotSim', false);
        res = struct();
        g = fieldnames(sd);
        for k = 1:numel(g)
            v = gather(sd.(g{k}));
            if strcmp(cast{1}, 'single'), v = single(v); end
            res.(g{k}) = v;
        end
        label = cast{1}; if strcmp(label, 'off'), label = 'double'; end
        kmx_h5write(out, ['/' label], res);
    end
    kmx_h5write(out, '/meta', struct('kwave_version', kv, 'matlab_version', version));
    d = dir(out);
    fprintf('written %s (%.2f MB)\n', out, d.bytes / 1e6);
    clear source sensor medium
end
