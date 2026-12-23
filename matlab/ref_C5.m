% REF_C5 Validation cases C5: power-law absorption, 2D (docs/progress/phase-7.md, V-C5).
%   y15: y = 1.5; y105: y = 1.05; y1: y = 1 with no_dispersion; noabs: no_absorption;
%   hetero: two layers, alpha_coeff map, tone burst, PML outside; signfilter: alpha_sign and
%   alpha_filter, PML outside (filter padded with zeros by k-Wave).
%   matlab -batch "addpath(genpath(getenv('KWAVE_PATH'))); cd matlab; ref_C5"
Nx = 128; Ny = 96; dx = 1e-4;
pts = [40 48; 70 48; 100 48; 60 70; 40 30];
here = pwd; cd(fullfile(getenv('KWAVE_PATH'), 'private')); kv = getkWaveVersion; cd(here);
for name = {'y15', 'y105', 'y1', 'noabs', 'hetero', 'signfilter'}
    kgrid = kWaveGrid(Nx, dx, Ny, dx);
    kgrid.makeTime(1800, [], 4e-6);
    medium = struct('sound_speed', 1500, 'density', 1000, 'alpha_coeff', 5, 'alpha_power', 1.5);
    [gx, gy] = ndgrid(1:Nx, 1:Ny);
    source = struct('p0', 1e5 * double((gx - 40).^2 + (gy - 48).^2 <= 9));
    opts = struct('pml_size', [20 20], 'pml_alpha', [2 2], 'pml_inside', true, 'smooth_p0', true);
    switch name{1}
        case 'y105', medium.alpha_power = 1.05;
        case 'y1', medium.alpha_power = 1; medium.alpha_mode = 'no_dispersion';
        case 'noabs', medium.alpha_mode = 'no_absorption';
        case 'hetero'
            medium.sound_speed = 1500 + 300 * double(gx > 64);
            medium.density = 1000 + 200 * double(gx > 64);
            medium.alpha_coeff = 1 + 7 * double(gx > 64);
            t = (0:kgrid.Nt - 1) * kgrid.dt;
            p_mask = false(Nx, Ny); p_mask(25, 30:66) = true;
            source = struct('p_mask', p_mask, 'p', 1e5 * sin(2 * pi * 2e6 * t) .* exp(-((t - 1e-6) / 4e-7).^2));
            opts.pml_inside = false;
        case 'signfilter'
            medium.alpha_sign = [1 -1];
            [ix, iy] = ndgrid((-Nx/2:Nx/2 - 1) / (Nx/2), (-Ny/2:Ny/2 - 1) / (Ny/2));
            medium.alpha_filter = exp(-(ix.^2 + iy.^2) / 0.25);
            opts.pml_inside = false;
    end
    sensor = struct('mask', false(Nx, Ny)); sensor.mask(sub2ind([Nx Ny], pts(:, 1), pts(:, 2))) = true;
    sensor.record = {'p', 'p_final'};
    out = fullfile('..', 'tests', 'reference', ['C5_' name{1} '.h5']);
    if isfile(out), delete(out); end
    kmx_run_case(out, '', kgrid, medium, source, sensor, opts);
    kmx_h5write(out, '/meta', struct('kwave_version', kv, 'matlab_version', version));
    d = dir(out); fprintf('written %s (%.2f MB)\n', out, d.bytes / 1e6);
end
