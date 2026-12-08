% REF_MEDIUM Medium conventions of k-Wave 1.4.1 (Phase 3, tests M2-M4).
%   rho0 on the staggered grids (the interpn call of kspaceFirstOrder2D),
%   extension of a medium map under an external PML (expandMatrix with edge
%   replication) and db2neper(alpha, 2).
%   matlab -batch "addpath(genpath(getenv('KWAVE_PATH'))); cd matlab; ref_medium"

out = fullfile('..', 'tests', 'reference', 'medium.h5');
if isfile(out), delete(out); end
rng(3);
cases = {[64 51 1e-4 8e-5], [40 40 1e-4 1e-4]};
for i = 1:numel(cases)
    c = cases{i}; Nx = c(1); Ny = c(2);
    kgrid = kWaveGrid(Nx, c(3), Ny, c(4));
    [ix, iy] = ndgrid(1:Nx, 1:Ny);
    rho0 = 1000 + 50 * rand(Nx, Ny);
    rho0(ix > Nx / 2 & iy > Ny / 3) = 3000;                     % sharp inclusion
    rho0_sgx = interpn(kgrid.x, kgrid.y, rho0, kgrid.x + kgrid.dx/2, kgrid.y, '*linear');
    rho0_sgy = interpn(kgrid.x, kgrid.y, rho0, kgrid.x, kgrid.y + kgrid.dy/2, '*linear');
    rho0_sgx(isnan(rho0_sgx)) = rho0(isnan(rho0_sgx));
    rho0_sgy(isnan(rho0_sgy)) = rho0(isnan(rho0_sgy));
    s = struct('dx', c(3), 'dy', c(4), 'rho0', rho0, 'rho0_sgx', rho0_sgx, 'rho0_sgy', rho0_sgy, ...
        'expand_size', [10 12], 'rho0_expanded', expandMatrix(rho0, [10 12]));
    kmx_h5write(out, sprintf('/case%d', i), s);
end
alpha_db = [0 0.1 0.5 2.17 10];
kmx_h5write(out, '/db2neper', struct('alpha_db', alpha_db, 'alpha_np_y2', db2neper(alpha_db, 2)));
disp(['written ' out]);
