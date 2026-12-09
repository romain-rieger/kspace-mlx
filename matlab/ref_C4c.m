% REF_C4C Validation case C4c: free surface as a Dirichlet pressure source p = 0 (docs/progress/phase-3.md, V4c).
%   Water (1500 m/s, 1000 kg/m^3); "air" half-space x >= x_s modelled by
%   source.p_mask = half-space, source.p = zeros(1, Nt), p_mode = 'dirichlet'.
%     C4c_normal   line array (x = 50), normal incidence on the surface
%     C4c_oblique  same line array steered at 30 deg (one delayed signal per point)
%   matlab -batch "addpath(genpath(getenv('KWAVE_PATH'))); cd matlab; ref_C4c"
Nx = 192; Ny = 160; dx = 1e-4; ix_s = 130; f0 = 1e6;
here = pwd; cd(fullfile(getenv('KWAVE_PATH'), 'private')); kv = getkWaveVersion; cd(here);
for v = {'C4c_normal', 'C4c_oblique'}
    name = v{1};
    kgrid = kWaveGrid(Nx, dx, Ny, dx);
    kgrid.makeTime(1500, [], 14e-6);
    medium = struct('sound_speed', 1500, 'density', 1000);
    air = false(Nx, Ny); air(ix_s:end, :) = true;
    source = struct();
    % line source and the air half-space share one p_mask (k-Wave does not allow
    % p0 together with source.p): one signal row per mask point
    angle = 0; if strcmp(name, 'C4c_oblique'), angle = 30; end
    iy = 40:120; line = false(Nx, Ny); line(50, iy) = true;
    burst = kmx_tone_burst(kgrid.dt, f0, 3);
    mask = line | air;
    idx = find(mask);                                     % column-major order of the mask
    sig = zeros(numel(idx), kgrid.Nt);
    [lx, ly] = ind2sub([Nx Ny], idx);
    for k = 1:numel(idx)
        if lx(k) == 50
            s = round((ly(k) - iy(1)) * dx * sind(angle) / 1500 / kgrid.dt);
            sig(k, s + 1:s + numel(burst)) = 1e5 * burst;
        end
    end
    source.p_mask = mask; source.p = sig;
    source.p_mode = 'dirichlet';
    pts = [100 80; 120 80; 128 80; 129 80; 100 120; 70 140; 110 30];
    sensor = struct('mask', false(Nx, Ny)); sensor.mask(sub2ind([Nx Ny], pts(:, 1), pts(:, 2))) = true;
    sensor.record = {'p', 'p_final', 'u_non_staggered'};
    opts = struct('pml_size', [20 20], 'pml_alpha', [2 2], 'pml_inside', true, 'smooth_p0', true);
    out = fullfile('..', 'tests', 'reference', [name '.h5']);
    if isfile(out), delete(out); end
    kmx_run_case(out, '', kgrid, medium, source, sensor, opts);
    kmx_h5write(out, '/meta', struct('kwave_version', kv, 'matlab_version', version));
    d = dir(out); fprintf('written %s (%.2f MB)\n', out, d.bytes / 1e6);
end
