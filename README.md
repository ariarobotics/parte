<h1 align="center">
  <img src="assets/PARTE.svg" alt="PARTE" width="320"><br>
</h1>

<h3 align="center">
  Plane-Assisted Robust Transformation Estimation
</h3>

<p align="center">
  <a href="https://ariarobotics.github.io/parte/">[Website]</a>
  &nbsp;&middot;&nbsp;
  <a href="https://pub-c634e388f4154ed6a42ed6fb800cf184.r2.dev/media/parte_video.mp4">[Video]</a>
  &nbsp;&middot;&nbsp;
  <a href="https://arxiv.org/abs/2609.25375">[ArXiv]</a>
</p>

<hr>

<p align="center">
  Abolfazl Babanazari<sup>1</sup>, Carson Cramer<sup>1</sup>, Tyler Summers<sup>2</sup>, Carlos Nieto<sup>3</sup>, Kaveh Fathian<sup>1</sup>
</p>

<p align="center">
  <sup>1</sup> Department of Computer Science, Colorado School of Mines<br>
  <sup>2</sup> Department of Mechanical Engineering, University of Texas at Dallas<br>
  <sup>3</sup> U.S. Army Combat Capabilities Development Command, Army Research Laboratory
</p>

C++ implementation and Python bindings for Plane-Assisted Robust Transformation Estimation (PARTE).

<p align="center">
  <img src="assets/PARTE-showcase.gif" alt="PARTE point-cloud registration">
</p>



**NOTE**: This implementation of PARTE uses [CLIPPER+](https://github.com/ariarobotics/clipperp) for graph-based outlier rejection. Positive integer node weights are represented by duplicating vertices before running the solver. CLIPPER+ is an approximate maximum-clique solver, so the returned clique is not guaranteed to be globally optimal.


## Build

#### Requirements
- CMake 3.21 or newer
- A C++20 compiler with OpenMP support
- Eigen 5.0.0 (automatically downloaded)
- Open3D 0.19.0 (automatically downloaded)

#### PARTE
Initialize and clone the submodules:
```sh
git submodule update --init --recursive
```

Run this command to download Eigen and Open3D requirements and configure the project:
```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

You can also use the following command to use your system's Open3D and Eigen:
```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DUSE_SYSTEM_OPEN3D=ON -DUSE_SYSTEM_EIGEN=ON
cmake --build build
```


To build the python bindings, install nanobind using `pip install nanobind` and run the following command:
```sh
cmake -S . -B build -DBUILD_PYTHON_MODULE=ON
cmake --build build
```


Run the algorithm on two point clouds:
```sh
build/parte assets/source.ply assets/target.ply 0.05 # voxel-size of 5cm
```
or using the python demo (requires numpy and open3d installed)
```sh
python python/demo.py
```

Note that PARTE assumes that the input point clouds are already downsampled, pass `--raw` if using the original point clouds.

## Run the benchmarks
Download and extract the benchmark datasets from the [GitHub release](https://github.com/ariarobotics/parte/releases/tag/datasets-2026-10-13).
The layout of the benchmark datasets is as follows:
```text
datasets/
  indoor.txt
  outdoor.txt
  additional.txt
  scans/
    3DMatch/
      7-scenes-redkitchen/
        cloud_bin_0.ply
        cloud_bin_1.ply
        ...
        voxel_size
  benchmarks/
    3DMatch/
      7-scenes-redkitchen/gt.log
```

Run indoor benchmarks:
```sh
build/parte-benchmark datasets/indoor.txt results/indoor
```

Run outdoor benchmarks:
```sh
build/parte-benchmark datasets/outdoor.txt results/outdoor
```

Run ETH and RESSO benchmarks:
```sh
build/parte-benchmark datasets/additional.txt results/additional
```


The `results/` directory will contain the estimated transformation of each pair in `parte.log` alongside a summary under `summary.txt`.

## License

PARTE is licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE).

## Citation

If you use this work, please cite the paper:

```bibtex
@misc{parte2026,
  title         = {{PARTE}: Plane-Assisted Robust Transformation Estimation for Point Cloud Registration},
  author        = {Abolfazl Babanazari and Carson Cramer and Tyler Summers and Carlos Nieto and Kaveh Fathian},
  year          = {2026},
  eprint        = {2609.25375},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2609.25375}
}
```
