function bench_as(file, steps, out, binaries_path)
% BENCH_AS Time kspaceFirstOrderAS / kspaceFirstOrder2D on a case exported by benchmarks/run.py.
%   bench_as(file, steps, out): file = HDF5 inputs (python3 benchmarks/run.py --case <name>
%   --export <file> --steps max(steps)); steps = vector of step counts; out = CSV file.
%   For each DataCast ('single', 'off') and each step count, the wall-clock time of the
%   k-Wave call is measured; the time per step is the slope between the step counts,
%   which removes the precomputation time.
%   bench_as(file, steps, out, binaries_path): also times the C++ code (kspaceFirstOrderASC /
%   kspaceFirstOrder2DC, option 'BinaryPath' (the k-Wave help says 'BinariesPath', the code reads
%   'BinaryPath'), binary kspaceFirstOrder-OMP in the folder binaries_path, single
%   precision), and prints e_inf of its sensor data against the MATLAB single run at max(steps).
%   matlab -batch "addpath(genpath(getenv('KWAVE_PATH'))); cd matlab; bench_as('<file>', [100 300], '<csv>')"
if nargin > 3 && (isempty(binaries_path) || ~isfile(fullfile(binaries_path, 'kspaceFirstOrder-OMP')))
    error('bench_as:noBinary', 'kspaceFirstOrder-OMP not found in ''%s'' (is KWAVE_CPP_BIN set?).', binaries_path);
end
rd = @(n) h5read(file, ['/' n]);
has = @(n) any(strcmp({h5info(file).Datasets.Name}, n));
Nx = double(rd('Nx')); Ny = double(rd('Ny')); dx = double(rd('dx')); dt = double(rd('dt'));
solver = char(string(rd('solver')));
kgrid = kWaveGrid(Nx, dx, Ny, dx);
medium = struct();
for f = {'sound_speed', 'density', 'alpha_coeff'}
    if has(f{1}), v = rd(f{1}); if ~isscalar(v), v = v.'; end, medium.(f{1}) = v; end
end
if isfield(medium, 'alpha_coeff'), medium.alpha_power = 2; end
src0 = struct();
for f = {'u_mask', 'ux', 'p_mask', 'p', 'p0'}
    if has(f{1}), src0.(f{1}) = rd(f{1}).'; end
end
for f = {'u_mode', 'p_mode'}
    if has(f{1}), src0.(f{1}) = char(string(rd(f{1}))); end
end
for f = {'u_mask', 'p_mask'}
    if isfield(src0, f{1}), src0.(f{1}) = logical(src0.(f{1})); end
end
sensor = struct('mask', logical(rd('sensor_mask').'), 'record', {strsplit(char(string(rd('record'))), ',')});
pml = double(rd('pml_size')); inside = logical(rd('pml_inside'));
fid = fopen(out, 'w');
close_csv = onCleanup(@() fclose(fid));  % also on error
fprintf(fid, 'solver,cast,Nx,Ny,steps,seconds\n');
casts = {'single', 'off'};
if nargin > 3, casts = [casts {'cpp'}]; end
ref = []; cpp = [];
for cast = casts
    for n = steps
        kgrid.setTime(n, dt);
        source = src0;
        for f = {'ux', 'p'}
            if isfield(source, f{1}), source.(f{1}) = source.(f{1})(:, 1:n); end
        end
        t0 = tic;
        if strcmp(cast{1}, 'cpp')
            args = {'PMLSize', pml, 'PMLInside', inside, 'BinaryName', 'kspaceFirstOrder-OMP', ...
                'BinaryPath', [strip(binaries_path, 'right', filesep) filesep]};
            if strcmp(solver, 'as')
                sd = kspaceFirstOrderASC(kgrid, medium, source, sensor, args{:});
            else
                sd = kspaceFirstOrder2DC(kgrid, medium, source, sensor, args{:});
            end
        else
            args = {'PMLSize', pml, 'PMLInside', inside, 'DataCast', cast{1}, 'PlotSim', false};
            if strcmp(solver, 'as')
                sd = kspaceFirstOrderAS(kgrid, medium, source, sensor, args{:}, 'RadialSymmetry', 'WSWA-FFT');
            else
                sd = kspaceFirstOrder2D(kgrid, medium, source, sensor, args{:});
            end
        end
        t = toc(t0);
        if n == max(steps) && strcmp(cast{1}, 'single'), ref = gather(sd); end
        if n == max(steps) && strcmp(cast{1}, 'cpp'), cpp = sd; end
        fprintf(fid, '%s,%s,%d,%d,%d,%.4f\n', solver, cast{1}, Nx, Ny, n, t);
        fprintf('%s %s %d steps: %.2f s\n', solver, cast{1}, n, t);
    end
end
clear close_csv
if ~isempty(cpp)
    for f = fieldnames(ref).'
        a = double(ref.(f{1})); b = double(cpp.(f{1}));
        if ~isequal(size(a), size(b))
            fprintf('C++ vs MATLAB single, %s: sizes differ (%s vs %s), not compared\n', f{1}, mat2str(size(b)), mat2str(size(a)));
        elseif max(abs(a(:))) == 0
            fprintf('C++ vs MATLAB single, %s: MATLAB field is zero, max|C++| = %.3e\n', f{1}, max(abs(b(:))));
        else
            fprintf('C++ vs MATLAB single, %s: e_inf = %.3e\n', f{1}, max(abs(b(:) - a(:))) / max(abs(a(:))));
        end
    end
end
end
