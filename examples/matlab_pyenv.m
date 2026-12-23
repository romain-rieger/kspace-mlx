% MATLAB_PYENV Run kspace-mlx from MATLAB (initial pressure disc, 2D).
%   After "pip install ." in the .venv of the repository:
%       run examples/matlab_pyenv.m
%   Python runs in a separate process (OutOfProcess), which avoids library conflicts
%   with MATLAB. pyenv can only be changed before Python is loaded in the session.
if pyenv().Status == "NotLoaded"
    repo = fileparts(fileparts(mfilename('fullpath')));
    pyenv(Version = fullfile(repo, '.venv', 'bin', 'python'), ExecutionMode = "OutOfProcess");
end
np = py.importlib.import_module('numpy');
grid_module = py.importlib.import_module('kspace_mlx.grid');
solver = py.importlib.import_module('kspace_mlx.solver2d');

Nx = 128; Ny = 128; dx = 1e-4;
kgrid = grid_module.KGrid(int32(Nx), dx, int32(Ny), dx);
kgrid.make_time(1500);
[x, y] = ndgrid(1:Nx, 1:Ny);
p0 = 1e5 * double((x - 64).^2 + (y - 64).^2 <= 16);
mask = false(Nx, Ny); mask(100, 64) = true;

medium = py.dict(pyargs('sound_speed', 1500, 'density', 1000));
source = py.dict(pyargs('p0', np.array(p0)));
sensor = py.dict(pyargs('mask', np.array(mask)));
out = solver.kspace_first_order_2d(kgrid, medium, source, sensor, pyargs('backend', 'mlx'));
p = double(out{'p'});          % (sensor points, time steps)
t = double(kgrid.t_array);
fprintf('kspace-mlx from MATLAB: %d time steps, max |p| = %.4g Pa\n', numel(t), max(abs(p(:))));
plot(t * 1e6, p / 1e3), xlabel('t [\mus]'), ylabel('p [kPa]'), title('Sensor pressure')
