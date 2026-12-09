% REF_AS1 Validation case AS1: kspaceFirstOrderAS, RadialSymmetry 'WSWA-FFT' (docs/progress/phase-4.md, V-AS1).
%   x axial (first index), y radial (axis on the first column). Water c = 1500 m/s,
%   rho = 1000 kg/m^3; dx = dy = 0.1 mm; 128 x 64 points. Variants:
%     AS1_p0      smoothed p0: disc on the axis and ring off the axis, PML inside
%     AS1_piston  ux and uy additive on a disc (piston, one signal each), PML outside
%     AS1_focus   p additive, one delayed signal per point (focusing disc)
%     AS1_hetero  water / PDMS-like layer with a Stokes alpha_coeff map, Dirichlet air
%                 region (p = 0), ux additive disc, PML outside [10 12]
%   matlab -batch "addpath(genpath(getenv('KWAVE_PATH'))); cd matlab; ref_AS1"
Nx = 128; Ny = 64; dx = 1e-4; f0 = 1e6;
here = pwd; cd(fullfile(getenv('KWAVE_PATH'), 'private')); kv = getkWaveVersion; cd(here);
for v = {'AS1_p0', 'AS1_piston', 'AS1_focus', 'AS1_hetero'}
    name = v{1};
    kgrid = kWaveGrid(Nx, dx, Ny, dx);
    t_end = 6e-6;                                        % field still inside the grid: p_final significant
    if strcmp(name, 'AS1_hetero'), t_end = 14e-6; end    % includes the reflection on the air
    kgrid.makeTime(1500, [], t_end);
    medium = struct('sound_speed', 1500, 'density', 1000);
    source = struct();
    opts = struct('pml_size', [20 20], 'pml_alpha', [2 2], 'pml_inside', true, 'smooth_p0', true, ...
        'axisymmetric', true);
    [gx, gy] = ndgrid(1:Nx, 1:Ny);                       % gy = 1 on the axis
    burst = kmx_tone_burst(kgrid.dt, f0, 3);
    record = {'p', 'p_final', 'u_non_staggered', 'p_max_all'};
    switch name
        case 'AS1_p0'
            source.p0 = 1e5 * double((gx - 50).^2 + (gy - 1).^2 <= 16) ...
                + 5e4 * double((gx - 80).^2 + (gy - 25).^2 <= 9);
        case 'AS1_piston'
            disc = false(Nx, Ny); disc(30, 1:16) = true;
            source.u_mask = disc; source.ux = 0.05 * burst; source.uy = 0.015 * burst;
            source.u_mode = 'additive';
            opts.pml_inside = false;
            record = {'p', 'p_final', 'p_max_all', 'u_non_staggered', 'u_final', 'I_avg'};
        case 'AS1_focus'
            disc = false(Nx, Ny); disc(30, 1:21) = true;
            r = (0:20) * dx; F = 6e-3; d = sqrt(F^2 + r.^2);
            delays = round((max(d) - d) / 1500 / kgrid.dt);   % outer points fire first
            sig = zeros(numel(r), max(delays) + numel(burst));
            for k = 1:numel(r), sig(k, delays(k) + 1:delays(k) + numel(burst)) = 1e5 * burst; end
            source.p_mask = disc; source.p = sig;
            record = {'p', 'p_max_all', 'p_rms', 'p_final'};
        case 'AS1_hetero'
            medium.sound_speed = 1500 * ones(Nx, Ny); medium.sound_speed(70:end, :) = 1030;
            medium.density = 1000 * ones(Nx, Ny); medium.density(70:end, :) = 1050;
            medium.alpha_coeff = zeros(Nx, Ny); medium.alpha_coeff(70:109, :) = 3;   % dB/(MHz^2 cm)
            air = false(Nx, Ny); air(110:end, :) = true;
            source.p_mask = air; source.p = zeros(1, kgrid.Nt); source.p_mode = 'dirichlet';
            disc = false(Nx, Ny); disc(30, 1:16) = true;
            source.u_mask = disc; source.ux = 0.05 * burst;
            opts.pml_inside = false; opts.pml_size = [10 12];
            record = {'p', 'p_final', 'u_non_staggered'};
    end
    pts = [40 1; 60 1; 75 1; 100 1; 60 10; 90 30; 50 45; 105 5];
    sensor = struct('mask', false(Nx, Ny), 'record', {record});
    sensor.mask(sub2ind([Nx Ny], pts(:, 1), pts(:, 2))) = true;
    out = fullfile('..', 'tests', 'reference', [name '.h5']);
    if isfile(out), delete(out); end
    kmx_run_case(out, '', kgrid, medium, source, sensor, opts);
    kmx_h5write(out, '/meta', struct('kwave_version', kv, 'matlab_version', version));
    d = dir(out); fprintf('written %s (%.2f MB)\n', out, d.bytes / 1e6);
end
