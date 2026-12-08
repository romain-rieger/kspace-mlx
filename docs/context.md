# Context: software layers of k-Wave and kspace-mlx

## k-Wave on a Mac

k-Wave is a MATLAB toolbox. A simulation script calls one of its solvers (`kspaceFirstOrder2D`, `kspaceFirstOrderAS`…), which runs in MATLAB on the CPU. Two other routes exist, and neither uses the GPU of an Apple Silicon Mac:

- `DataCast = 'gpuArray-single'` runs the MATLAB solver on a GPU through the Parallel Computing Toolbox, which only supports NVIDIA (CUDA) GPUs;
- `kspaceFirstOrder2DC`, `kspaceFirstOrderASC` (C++ / OpenMP, CPU) and `kspaceFirstOrder2DG` (C++ / CUDA, NVIDIA GPU) write the inputs to an HDF5 file and call separately compiled binaries (`kspaceFirstOrder-OMP`, `kspaceFirstOrder-CUDA`).

```mermaid
flowchart LR
    S["MATLAB script<br/>(kgrid, medium, source, sensor)"] --> K["k-Wave toolbox<br/>(MATLAB)"]
    K --> CPU["CPU<br/>float64 or float32"]
    K -.->|"gpuArray (NVIDIA only)"| NV["NVIDIA GPU"]
    K -.->|"C++ binaries via HDF5 file"| BIN["kspaceFirstOrder-OMP (CPU)<br/>kspaceFirstOrder-CUDA (NVIDIA GPU)"]
```

## kspace-mlx

kspace-mlx re-implements the k-Wave formulation in Python. The array library is chosen at run time (`backend=`):

- `numpy`: float64 on the CPU. Reference for numerical correctness, validated against k-Wave in double precision;
- `mlx`: float32 on the GPU. Apple's MLX library runs the operations (FFTs, element-wise products) as Metal kernels on the GPU of the Apple Silicon chip. The Apple GPU and the Metal shading language have no float64 type: GPU runs are float32 and are validated against k-Wave with `DataCast = 'single'`.

Python only drives the time loop: each step launches about ten array operations, which run in compiled code (numpy) or on the GPU (MLX).

```mermaid
flowchart LR
    M["MATLAB script<br/>(optional, planned)"] -.->|"pyenv, py.kspace_mlx"| P
    P["Python script<br/>(kgrid, medium, source, sensor)"] --> KM["kspace_mlx<br/>(Python package)"]
    KM -->|"backend = numpy"| NP["numpy<br/>CPU, float64"]
    KM -->|"backend = mlx"| MLX["MLX"] --> METAL["Metal kernels<br/>Apple GPU, float32"]
```

The same algorithm runs on both backends (`kspace_mlx/backend.py`), so a difference between them can only come from the precision.

## Correspondence of the two chains

| Step | k-Wave | kspace-mlx |
|---|---|---|
| Simulation script | MATLAB | Python (or MATLAB calling Python, planned) |
| Solver | `kspaceFirstOrder2D` (MATLAB) | `kspace_first_order_2d` (Python) |
| Array library | MATLAB arrays, FFTW | numpy (CPU) or MLX (GPU) |
| Hardware | CPU; NVIDIA GPU | CPU; Apple GPU (Metal) |
| Precision | double or single (`DataCast`) | float64 (numpy) or float32 (mlx) |

User-facing objects keep k-Wave's names (`kgrid`, `medium.sound_speed`, `source.p0`, `sensor.mask`…), so that a k-Wave script can be ported line by line.

## Calling kspace-mlx from MATLAB

MATLAB can load a Python environment (`pyenv`) and call a Python package (`py.kspace_mlx…`). A MATLAB script could then keep building the grid, the medium and the transducer, and hand the time loop to kspace-mlx. This route is not implemented nor tested yet; it is planned for the release phase (Phase 7). Converting arrays between MATLAB and Python happens once before and once after the simulation, not at every time step.
