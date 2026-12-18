function ref_P6(in, out, casts, binaries_path)
% REF_P6 k-Wave reference of a production case (docs/progress/phase-6.md, V-P1 to V-P4).
%   ref_P6(in, out): in = inputs written by examples/sylgard_absorber (export_inputs), out = .h5
%   reference in tests/reference/. Runs kspaceFirstOrderAS (RadialSymmetry 'WSWA-FFT', PML outside)
%   with DataCast 'off' and 'single' (casts = {'single'} for the production step only).
%   ref_P6(in, out, casts, binaries_path): also runs the k-Wave C++ binary kspaceFirstOrder-OMP of
%   binaries_path (kspaceFirstOrderASC) on the same inputs; prints its time and e_inf against the
%   'single' run (not stored).
%   python3 -m examples.sylgard_absorber.export --case P20_a2_plan --dx 0.3e-3 --out <in>
%   matlab -batch "addpath(genpath(getenv('KWAVE_PATH'))); cd matlab; ref_P6('<in>', '<out>')"
if nargin < 3, casts = {'off', 'single'}; end
rd = @(n) h5read(in, ['/' n]);
has = @(n) any(strcmp({h5info(in).Datasets.Name}, n));
Nx = double(rd('Nx')); Ny = double(rd('Ny')); dx = double(rd('dx'));
kgrid = kWaveGrid(Nx, dx, Ny, dx);
kgrid.setTime(double(rd('Nt')), double(rd('dt')));
medium = struct();
for f = {'sound_speed', 'density', 'alpha_coeff', 'alpha_power'}
    if has(f{1}), medium.(f{1}) = double(rd(f{1})); end
end
source = struct();
for f = {'u_mask', 'ux', 'p_mask', 'p'}
    if has(f{1}), source.(f{1}) = double(rd(f{1})); end
end
for f = {'u_mask', 'p_mask'}
    if isfield(source, f{1}), source.(f{1}) = logical(source.(f{1})); end
end
for f = {'u_mode', 'p_mode'}
    if has(f{1}), source.(f{1}) = char(string(rd(f{1}))); end
end
sensor = struct('mask', logical(rd('sensor_mask')), 'record', {strsplit(char(string(rd('record'))), ',')});
opts = struct('pml_size', double(rd('pml_size')) * [1 1], 'pml_alpha', [2 2], ...
    'pml_inside', logical(rd('pml_inside')), 'smooth_p0', false, 'axisymmetric', true, 'casts', {casts});
if isfile(out), delete(out); end
t0 = tic;
kmx_run_case(out, '', kgrid, medium, source, sensor, opts);
here = pwd; cd(fullfile(getenv('KWAVE_PATH'), 'private')); kv = getkWaveVersion; cd(here);
kmx_h5write(out, '/meta', struct('kwave_version', kv, 'matlab_version', version, 'seconds', toc(t0)));
if nargin > 3
    if isempty(binaries_path) || ~isfile(fullfile(binaries_path, 'kspaceFirstOrder-OMP'))
        error('ref_P6:noBinary', 'kspaceFirstOrder-OMP not found in ''%s'' (is KWAVE_CPP_BIN set?).', binaries_path);
    end
    t1 = tic;
    sd = kspaceFirstOrderASC(kgrid, medium, source, sensor, 'PMLSize', opts.pml_size, 'PMLAlpha', opts.pml_alpha, ...
        'PMLInside', opts.pml_inside, 'BinaryName', 'kspaceFirstOrder-OMP', ...
        'BinaryPath', [strip(binaries_path, 'right', filesep) filesep]);
    t_cpp = toc(t1);
    for f = fieldnames(sd).'
        a = double(h5read(out, ['/single/' f{1}])); b = double(sd.(f{1}));
        if ~isequal(numel(a), numel(b)), fprintf('C++ %s: sizes differ\n', f{1}); continue; end
        fprintf('C++ vs k-Wave single, %s: e_inf = %.3e\n', f{1}, max(abs(b(:) - a(:))) / max(abs(a(:))));
    end
    fprintf('C++ run: %.0f s\n', t_cpp);
end
d = dir(out); fprintf('written %s (%.2f MB), Nt = %d, %.0f s\n', out, d.bytes / 1e6, kgrid.Nt, toc(t0));
end
