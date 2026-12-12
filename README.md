# Terrain Forge

Experimental geospatial terrain synthesis and evaluation toolkit. Builds deterministic 16 km terrain variants from elevation raster inputs, exports heightfields and masks, and studies detail reconstruction from measured terrain.

## Setup and usage
Python 3.10+. Run from the repository root.
```sh
python -m pip install numpy rasterio opencv-python-headless pillow scipy matplotlib
python -m unittest test_terrain_forge
python terrain_forge.py --help
python terrain_forge.py --check --inputs Inputs
python terrain_forge.py --generate B --inputs Inputs --resolution 4033 --out runs/B_001
```
Supply appropriately licensed elevation rasters in Inputs and map source names in world_recipes.json to filenames. Some recipes additionally require a reference coastline (--reference). R16 and tiled exports are not certified Unreal imports.

## Research
The vnext folder explores coarse-consistent interpolation, residual and geology-conditioned detail. Configure vnext/experiment_config.json. Prior experiments did not establish reliable improvement over fair interpolation. Harbor slopes remain unresolved.

## Status
Six fixture tests passed. Full source-dependent generation and vnext benchmarks were not rerun. Source rasters, proprietary assets, generated runs and binaries are excluded. No open-source license selected yet.
