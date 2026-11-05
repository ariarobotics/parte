# PARTE website

From the PARTE repository root, build the exporter once:

```sh
git submodule update --init --recursive
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_EXECUTABLES=OFF -DBUILD_CACHE_EXPORTER=ON -DUSE_SYSTEM_EIGEN=ON
cmake --build build --target parte-cache -j 4
```
Then generate data and run the site:

```sh
cd website
pnpm install --frozen-lockfile
pnpm cache:build --datasets-root /path/to/processed_datasets
pnpm dev
```

The generated data lives in `website/cache/viewer/`.
Recompile the exporter after C++ changes, then use `pnpm cache:build --datasets-root /path/to/processed_datasets --rebuild` to regenerate.

Open http://localhost:4321.

`pnpm build` builds the production assets to `dist/`, including the viewer data.
