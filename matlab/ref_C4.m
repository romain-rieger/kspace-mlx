% REF_C4 Validation case C4: two-layer medium, water / PDMS-like (docs/progress/phase-3.md, V4).
%   Layer 1 (x < x_i): c = 1500 m/s, rho = 1000 kg/m^3; layer 2: c = 1030 m/s,
%   rho = 1050 kg/m^3 (PDMS-like, literature order of magnitude). Variants:
%     C4_normal     smoothed p0 disc near the interface (p0 in a heterogeneous medium)
%     C4_oblique    line array steered at 30 deg (one delayed signal per point), p additive
%     C4_absorbing  layer 2 with Stokes absorption (alpha_coeff map), ux additive line source
%     C4_pmlout     PML outside (10 / 12 points), pressure line source crossing the
%                   interface with a single signal (scaled with c0 at the first mask point)
%   matlab -batch "addpath(genpath(getenv('KWAVE_PATH'))); cd matlab; ref_C4"

c1 = 1500; rho1 = 1000; c2 = 1030; rho2 = 1050; f0 = 1e6; dx = 1e-4;
Nx = 192; Ny = 160; ix_i = 100;                      % first index of layer 2
variants = {'C4_normal', 'C4_oblique', 'C4_absorbing', 'C4_pmlout'};
here = pwd; cd(fullfile(getenv('KWAVE_PATH'), 'private')); kv = getkWaveVersion; cd(here);
for iv = 1:numel(variants)
    name = variants{iv};
    kgrid = kWaveGrid(Nx, dx, Ny, dx);
    kgrid.makeTime(c1, [], 14e-6);
    medium = struct();
    medium.sound_speed = c1 * ones(Nx, Ny); medium.sound_speed(ix_i:end, :) = c2;
    medium.density = rho1 * ones(Nx, Ny); medium.density(ix_i:end, :) = rho2;
    source = struct();
    opts = struct('pml_size', [20 20], 'pml_alpha', [2 2], 'pml_inside', true, 'smooth_p0', true);
    burst = kmx_tone_burst(kgrid.dt, f0, 3);
    [gx, gy] = ndgrid(1:Nx, 1:Ny);
    switch name
        case 'C4_normal'
            source.p0 = 1e5 * double((gx - 80).^2 + (gy - 80).^2 <= 25);
        case 'C4_oblique'
            iy = 40:120; line = false(Nx, Ny); line(40, iy) = true;
            delays = (iy - iy(1)) * dx * sind(30) / c1;
            nd = round(max(delays) / kgrid.dt);
            sig = zeros(numel(iy), numel(burst) + nd);
            for k = 1:numel(iy)
                s = round(delays(k) / kgrid.dt);
                sig(k, s + 1:s + numel(burst)) = 1e5 * burst;
            end
            source.p_mask = line; source.p = sig;
        case 'C4_absorbing'
            medium.alpha_coeff = zeros(Nx, Ny); medium.alpha_coeff(ix_i:end, :) = 3;   % dB/(MHz^2 cm)
            medium.alpha_mode = 'stokes';
            line = false(Nx, Ny); line(50, 50:110) = true;
            source.u_mask = line; source.ux = 0.05 * burst; source.u_mode = 'additive';
        case 'C4_pmlout'
            opts.pml_inside = false; opts.pml_size = [10 12];
            line = false(Nx, Ny); line(80:130, 60) = true;    % crosses the interface (ix_i = 100)
            source.p_mask = line; source.p = 1e5 * burst;
    end
    sensor = struct();
    pts = [70 80; 95 80; 105 80; 130 80; 160 80; 90 30; 120 140; 60 130];
    sensor.mask = false(Nx, Ny); sensor.mask(sub2ind([Nx Ny], pts(:, 1), pts(:, 2))) = true;
    sensor.record = {'p', 'p_final', 'u_non_staggered'};
    out = fullfile('..', 'tests', 'reference', [name '.h5']);
    if isfile(out), delete(out); end
    kmx_run_case(out, '', kgrid, medium, source, sensor, opts);
    kmx_h5write(out, '/meta', struct('kwave_version', kv, 'matlab_version', version));
    d = dir(out); fprintf('written %s (%.2f MB)\n', out, d.bytes / 1e6);
end
