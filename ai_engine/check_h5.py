from pathlib import Path

import h5py

# Resolve next to this script so it works from any working directory.
path = Path(__file__).resolve().parent / 'recommender_weights.weights.h5'

with h5py.File(path, 'r') as f:
    print('=== H5 STRUCTURE ===')

    def show(name, obj):
        print(name)

    f.visititems(show)
