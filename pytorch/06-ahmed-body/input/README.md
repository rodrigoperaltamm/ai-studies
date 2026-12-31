# Input data

Three files of the AhmedML dataset, copied with no changes. [`train_ahmed.py`](../train_ahmed.py) downloads them again and replaces them at each run, always from the same version of the dataset (the constant `REVISION`).

| File | Content |
| --- | --- |
| `geo_parameters_all.csv` | Dimensions of each car: lengths in mm, angle in degrees. Run 500 is missing in the original |
| `force_mom_varref_all.csv` | Drag and lift coefficients of each car, with its own frontal area |
| `manifest.json` | Official splits: which cars are for training, validation and test |

**Source:** Neil Ashton, Danielle C. Maddix, Samuel Gundry and Parisa M. Shabestari, [AhmedML](https://huggingface.co/datasets/neashton/ahmedml), [10.57967/hf/5002](https://doi.org/10.57967/hf/5002), described in [arXiv 2407.20801](https://arxiv.org/abs/2407.20801).

**Licence:** [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The MIT licence of this repository does not apply to these files.
