function kmx_run_case(out, group, kgrid, medium, source, sensor, opts)
% KMX_RUN_CASE Save the inputs of one k-Wave 2D or axisymmetric case and its outputs with DataCast 'off' and 'single'.
%   out: .h5 file; group: '' or '/name'; opts: struct with pml_size, pml_alpha,
%   pml_inside, smooth_p0 (k-Wave optional inputs PMLSize, PMLAlpha, PMLInside, Smooth);
%   optional opts.axisymmetric = true: kspaceFirstOrderAS with RadialSymmetry 'WSWA-FFT'.
%   optional opts.casts: DataCast values to run (default {'off', 'single'}).
inputs = struct('Nx', kgrid.Nx, 'Ny', kgrid.Ny, 'dx', kgrid.dx, 'dy', kgrid.dy, ...
    'dt', kgrid.dt, 'Nt', kgrid.Nt, 'mask', sensor.mask, 'record', strjoin(sensor.record, ','), ...
    'pml_size', opts.pml_size, 'pml_alpha', opts.pml_alpha, ...
    'pml_inside', double(opts.pml_inside), 'smooth_p0', double(opts.smooth_p0));
axisym = isfield(opts, 'axisymmetric') && opts.axisymmetric;
inputs.axisymmetric = double(axisym);
f = fieldnames(medium);
for k = 1:numel(f), inputs.(f{k}) = medium.(f{k}); end
f = fieldnames(source);
for k = 1:numel(f), inputs.(f{k}) = source.(f{k}); end
kmx_h5write(out, [group '/inputs'], inputs);
casts = {'off', 'single'};
if isfield(opts, 'casts'), casts = opts.casts; end
for cast = casts
    args = {'PMLSize', opts.pml_size, 'PMLAlpha', opts.pml_alpha, 'PMLInside', opts.pml_inside, ...
        'Smooth', [logical(opts.smooth_p0) false false], 'DataCast', cast{1}, 'DataRecast', false, 'PlotSim', false};
    if axisym
        sd = kspaceFirstOrderAS(kgrid, medium, source, sensor, args{:}, 'RadialSymmetry', 'WSWA-FFT');
    else
        sd = kspaceFirstOrder2D(kgrid, medium, source, sensor, args{:});
    end
    res = struct();
    g = fieldnames(sd);
    for k = 1:numel(g)
        v = gather(sd.(g{k}));
        if strcmp(cast{1}, 'single'), v = single(v); end
        res.(g{k}) = v;
    end
    label = cast{1}; if strcmp(label, 'off'), label = 'double'; end
    kmx_h5write(out, [group '/' label], res);
end
end
