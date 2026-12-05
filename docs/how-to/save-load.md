# Save and load stacks

A [stack](../concepts/layers-and-stacks.md) of results can be saved to a folder with `sk.save`:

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

sk.save(stack, "results/")  # Save the stack into results/.
```

The folder then contains:

```
results/
  raw.tif
  nuclei.tif
  cells.csv
  stack.json  // Manifest file
```

File formats:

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

The stack can be **reloaded** with `sk.load()`:

```python
stack = sk.load("results/")

print(stack)
```

Without a `stack.json` file, for example in a folder of files from another tool, TIF files are loaded as `sk.Image` layers and CSV files as `sk.Points` layers. Point coordinates are read from the `z`, `y`, `x` (or `axis-0`, `axis-1`, ...) columns. The other columns become features.
