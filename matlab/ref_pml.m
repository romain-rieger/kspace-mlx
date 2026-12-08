% REF_PML Reference PML profiles from k-Wave's private getPML (Phase 1, T7).
%   matlab -batch "addpath(genpath(getenv('KWAVE_PATH'))); cd matlab; ref_pml"

out = fullfile(pwd, '..', 'tests', 'reference', 'pml.h5');
if isfile(out), delete(out); end

% {N, d, dt, c, pml_size, pml_alpha}
cases = {{128, 1e-4, 2e-8, 1500, 20, 2}, {121, 8e-5, 1.6e-8, 1500, 10, 3}, ...
         {100, 1e-4, 2e-8, 1480, 12, 2}};
here = pwd;
profiles = cell(numel(cases), 2);
cd(fullfile(getenv('KWAVE_PATH'), 'private'));   % getPML is a private function
for i = 1:numel(cases)
    c = cases{i};
    profiles{i, 1} = getPML(c{1}, c{2}, c{3}, c{4}, c{5}, c{6}, false, 1);
    profiles{i, 2} = getPML(c{1}, c{2}, c{3}, c{4}, c{5}, c{6}, true, 1);
end
cd(here);
for i = 1:numel(cases)
    c = cases{i};
    s = struct('N', c{1}, 'd', c{2}, 'dt', c{3}, 'c', c{4}, 'pml_size', c{5}, 'pml_alpha', c{6}, ...
        'regular', profiles{i, 1}, 'staggered', profiles{i, 2});
    kmx_h5write(out, sprintf('/case%d', i), s);
end
disp(['written ' out]);
