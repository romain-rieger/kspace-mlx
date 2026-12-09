% REF_AS_SMOOTH Reference for test S3 (docs/progress/phase-4.md): k-Wave's smooth applied to
%   an axisymmetric p0 mirrored to 4*Ny points along r (even about r = 0, odd about r = R),
%   then trimmed to the user grid, as kspaceFirstOrderAS does for 'Smooth' with WSWA-FFT.
%   matlab -batch "addpath(genpath(getenv('KWAVE_PATH'))); cd matlab; ref_as_smooth"
Nx = 40; Ny = 23;
[gx, gy] = ndgrid(1:Nx, 1:Ny);
p0 = double((gx - 20).^2 + (gy - 1).^2 <= 36) + 0.5 * double((gx - 12).^2 + (gy - 15).^2 <= 9);
p0_exp = zeros(Nx, 4 * Ny);
p0_exp(:, 1:Ny) = p0;                                   % r_j, j = 0 .. Ny-1
p0_exp(:, Ny + 2:2 * Ny) = -p0(:, Ny:-1:2);             % odd about r = R (zero at R)
p0_exp(:, 2 * Ny + 1:3 * Ny) = -p0;
p0_exp(:, 3 * Ny + 2:4 * Ny) = p0(:, Ny:-1:2);          % even about r = 0 (period 4R)
s = smooth(p0_exp, true);
out = fullfile('..', 'tests', 'reference', 'as_smooth.h5');
if isfile(out), delete(out); end
kmx_h5write(out, '', struct('p0', p0, 'p0_smooth', s(:, 1:Ny)));
here = pwd; cd(fullfile(getenv('KWAVE_PATH'), 'private')); kv = getkWaveVersion; cd(here);
kmx_h5write(out, '/meta', struct('kwave_version', kv, 'matlab_version', version));
fprintf('written %s\n', out);
