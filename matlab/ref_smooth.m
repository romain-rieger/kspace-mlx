% REF_SMOOTH Reference output of k-Wave's smooth(p0, true) (Phase 1, T8).
%   matlab -batch "addpath(genpath(getenv('KWAVE_PATH'))); cd matlab; ref_smooth"

out = fullfile('..', 'tests', 'reference', 'smooth.h5');
if isfile(out), delete(out); end

shapes = {[128 128], [121 100], [64 51]};
rng(1);
for i = 1:numel(shapes)
    sz = shapes{i};
    % disc of radius 6 points plus a random field: sharp edges and broadband content
    [ix, iy] = ndgrid(1:sz(1), 1:sz(2));
    p0 = double((ix - sz(1)/3).^2 + (iy - sz(2)/2).^2 <= 36) + 0.1 * rand(sz);
    s = struct('p0', p0, 'p0_smooth', smooth(p0, true));
    kmx_h5write(out, sprintf('/case%d', i), s);
end
disp(['written ' out]);
