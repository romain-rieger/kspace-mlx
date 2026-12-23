% REF_C6 Validation cases C6: nonlinearity (docs/progress/phase-7.md, V-C6, V-C6as).
%   2D: lossless; power law; stokes; bona0 (BonA = 0); hetero (BonA, c, rho maps, tone burst,
%   PML outside). Axisymmetric: as_piston (ux disc) and as_stokes (with absorption).
%   matlab -batch "addpath(genpath(getenv('KWAVE_PATH'))); cd matlab; ref_C6"
Nx = 128; Ny = 96; dx = 1e-4;
here = pwd; cd(fullfile(getenv('KWAVE_PATH'), 'private')); kv = getkWaveVersion; cd(here);
for name = {'lossless', 'powerlaw', 'stokes', 'bona0', 'hetero', 'as_piston', 'as_stokes'}
    kgrid = kWaveGrid(Nx, dx, Ny, dx);
    kgrid.makeTime(1800, [], 4e-6);
    medium = struct('sound_speed', 1500, 'density', 1000, 'BonA', 6);
    [gx, gy] = ndgrid(1:Nx, 1:Ny);
    source = struct('p0', 2e7 * double((gx - 40).^2 + (gy - 48).^2 <= 25));
    opts = struct('pml_size', [20 20], 'pml_alpha', [2 2], 'pml_inside', true, 'smooth_p0', true);
    pts = [40 48; 70 48; 100 48; 60 70; 40 30];
    record = {'p', 'p_final', 'u_final'};
    t = (0:kgrid.Nt - 1) * kgrid.dt;
    switch name{1}
        case 'powerlaw', medium.alpha_coeff = 5; medium.alpha_power = 1.5;
        case 'stokes', medium.alpha_coeff = 5; medium.alpha_power = 2; medium.alpha_mode = 'stokes';
        case 'bona0', medium.BonA = 0;
        case 'hetero'
            medium.sound_speed = 1500 + 300 * double(gx > 64);
            medium.density = 1000 + 200 * double(gx > 64);
            medium.BonA = 4 + 6 * double(gx > 64);
            p_mask = false(Nx, Ny); p_mask(25, 30:66) = true;
            source = struct('p_mask', p_mask, 'p', 1e7 * sin(2 * pi * 2e6 * t) .* exp(-((t - 1e-6) / 4e-7).^2));
            opts.pml_inside = false;
        case {'as_piston', 'as_stokes'}
            u_mask = false(Nx, Ny); u_mask(25, 1:30) = true;
            source = struct('u_mask', u_mask, 'ux', 5 * sin(2 * pi * 2e6 * t) .* min(1, t * 2e6));
            opts.axisymmetric = true; opts.pml_inside = false;
            pts = [30 1; 60 1; 90 1; 60 20; 45 40];
            if strcmp(name{1}, 'as_stokes'), medium.alpha_coeff = 5; medium.alpha_power = 2; end
    end
    sensor = struct('mask', false(Nx, Ny)); sensor.mask(sub2ind([Nx Ny], pts(:, 1), pts(:, 2))) = true;
    sensor.record = record;
    out = fullfile('..', 'tests', 'reference', ['C6_' name{1} '.h5']);
    if isfile(out), delete(out); end
    kmx_run_case(out, '', kgrid, medium, source, sensor, opts);
    kmx_h5write(out, '/meta', struct('kwave_version', kv, 'matlab_version', version));
    d = dir(out); fprintf('written %s (%.2f MB)\n', out, d.bytes / 1e6);
end
