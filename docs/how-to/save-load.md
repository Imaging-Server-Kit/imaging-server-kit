# Save and load stacks

A [stack](../concepts/layers-and-stacks.md) of results can be saved to a folder with a single call. Each layer becomes a file named after the layer, in a common format that other tools (Fiji, napari, pandas, spreadsheets) can open.

## Saving a stack

`sk.save()` writes the layers of a stack to a folder, which is created if needed:

```python
import imaging_server_kit as sk
import numpy as np

stack = sk.Stack(
    [
        sk.Image(np.random.random((64, 64)), name="raw"),
        sk.Mask(np.zeros((64, 64), dtype=np.uint16), name="nuclei"),
        sk.Points(np.array([[10.0, 12.0], [40.0, 33.0]]), name="cells", features={"area": [52, 61]}),
        sk.Float(0.42, name="threshold"),
    ]
)

sk.save(stack, "results/")
```

The folder then contains:

```
results/
  raw.tif
  nuclei.tif
  cells.csv
  stack.json
```

By default, `sk.save()` raises a `FileExistsError` rather than replacing existing files. Pass `overwrite=True` to replace them. Other files in the folder are left untouched.

## File formats

| Layer | File | Content |
|---|---|---|
| `sk.Image`, `sk.Mask` | `<name>.tif` | The array, with its data type. Mask features go in `<name>_features.csv`. |
| `sk.Points` | `<name>.csv` | Columns `y, x` (`z, y, x` in 3D) |
| `sk.Tracks` | `<name>.csv` | Columns `track_id, t, (z), y, x` |
| `sk.Vectors` | `<name>.csv` | Columns `y, x, dy, dx` (position and direction) |
| `sk.Boxes` | `<name>.csv` | Columns `box_id, vertex, y, x`, one row per corner |
| `sk.Paths` | `<name>.csv` | Columns `path_id, vertex, y, x`, one row per vertex |
| `sk.Float`, `sk.Integer`, `sk.Bool`, `sk.String`, `sk.Choice` | none | The value, in `stack.json` |

Object features (for example `area`) are added as extra columns of the CSV file. Coordinates are saved relative to the layer's position, as in `layer.data`.

The `stack.json` file records the order, type and metadata (position, display properties) of the layers. Notifications and progress layers are not saved.

## Loading a stack

`sk.load()` rebuilds the stack from the folder:

```python
stack = sk.load("results/")

print(stack)
```

Without a `stack.json` file, for example in a folder of files from another tool, TIF files are loaded as `sk.Image` layers and CSV files as `sk.Points` layers, named after the files. Point coordinates are read from the `z`, `y`, `x` (or `axis-0`, `axis-1`, ...) columns, and the other columns become features.

To look at a loaded stack in Napari, use `sk.convert(stack, to="napari")` (see [Usage with Napari](napari.md)).
