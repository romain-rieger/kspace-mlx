% REF_IO Reference file for the HDF5 reader test (Phase 1, T1).
%   Writes known arrays to tests/reference/io.h5. Run from the matlab/ folder:
%   matlab -batch "cd matlab; ref_io"

out = fullfile('..', 'tests', 'reference', 'io.h5');
if isfile(out), delete(out); end

s.matrix = reshape(1:12, 3, 4);            % 3 x 4, column-major content 1..12
s.single_matrix = single(reshape(1:6, 2, 3));
s.mask = false(4, 5); s.mask(2, 3) = true; s.mask(4, 1) = true;
s.scalar = 2.5;
s.column = (1:4).';                        % 4 x 1
s.label = 'hello';
s.sub.value = pi;
kmx_h5write(out, '/data', s);
disp(['written ' out]);
