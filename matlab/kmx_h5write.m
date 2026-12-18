function kmx_h5write(filename, group, s)
%KMX_H5WRITE Write the fields of a struct to an HDF5 file, recursively.
%
%   kmx_h5write(filename, group, s) writes every field of the struct s
%   under the HDF5 group `group` (e.g. '/inputs') of `filename`:
%     - numeric arrays -> datasets (double or single kept as is);
%     - logical arrays -> uint8 datasets with attribute MATLAB_class = 'logical';
%     - char arrays    -> string attributes of the group;
%     - structs        -> sub-groups.
%   The file is created if it does not exist. MATLAB stores arrays in
%   column-major order, so a reader in row-major order (h5py) sees the
%   dimensions reversed; kspace_mlx.io_kwave.read_h5 undoes this.
%
%   Part of kspace-mlx (MIT licence).

names = fieldnames(s);
for i = 1:numel(names)
    name = names{i};
    value = s.(name);
    path = [group '/' name];
    if isstruct(value)
        kmx_h5write(filename, path, value);
    elseif ischar(value) || isstring(value)
        ensureGroup(filename, group);
        h5writeatt(filename, group, name, char(value));
    elseif islogical(value) || isnumeric(value)
        cls = class(value);
        if islogical(value)
            value = uint8(value);
        end
        if numel(value) > 1e4
            % large arrays (e.g. per-point source signals, mostly zeros): gzip chunks
            chunk = min(size(value), [4096 256]);
            h5create(filename, path, size(value), 'Datatype', class(value), ...
                'ChunkSize', chunk, 'Deflate', 6);
        else
            h5create(filename, path, size(value), 'Datatype', class(value));
        end
        h5write(filename, path, value);
        h5writeatt(filename, path, 'MATLAB_class', cls);
    else
        error('kmx_h5write:type', 'Unsupported type for field %s: %s', name, class(value));
    end
end
end

function ensureGroup(filename, group)
% Create the file and the group if needed (h5writeatt needs an existing object).
if ~isfile(filename)
    fid = H5F.create(filename, 'H5F_ACC_TRUNC', 'H5P_DEFAULT', 'H5P_DEFAULT');
    H5F.close(fid);
end
fid = H5F.open(filename, 'H5F_ACC_RDWR', 'H5P_DEFAULT');
parts = strsplit(group, '/');
current = '';
for i = 1:numel(parts)
    if isempty(parts{i})
        continue
    end
    current = [current '/' parts{i}]; %#ok<AGROW>
    if ~H5L.exists(fid, current, 'H5P_DEFAULT')
        gid = H5G.create(fid, current, 'H5P_DEFAULT', 'H5P_DEFAULT', 'H5P_DEFAULT');
        H5G.close(gid);
    end
end
H5F.close(fid);
end
