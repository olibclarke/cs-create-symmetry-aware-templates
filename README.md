# cs-create-symmetry-aware-templates

Create CryoSPARC picking templates from a 3D map by sampling viewing directions modulo its point-group symmetry. Two directions related by a proper symmetry rotation produce the same view up to in-plane rotation, so the sampler treats them as one. It supports Cn, Dn, T, O, I, I1 and I2 in CryoSPARC conventions.

## Run in CryoSPARC

Use Python 3.10 or newer. Install the CryoSPARC Tools version that matches your server's minor release. For CryoSPARC 5.1, use the commands below. The script reads connection settings from `~/instance_info.json` or a path supplied via `--instance-info`. [CryoSPARC Tools documentation](https://tools.cryosparc.com/intro.html)

```bash
python -m pip install 'cryosparc-tools~=5.1.0' numpy scipy mrcfile matplotlib
python create_symmetry_aware_templates.py P1 W1 j42 \
  --num-templates 24 --output-size 256
```

A single compatible volume is selected automatically. If the job has several, the terminal prompts you to choose by number or output name. Use `J42:volume` to select the `volume` output directly in an automated run.

The script reads the point group from supported refinement and reconstruction jobs. Pass `--symmetry C4` to override it or supply missing metadata. The map must be centered with its symmetry axes in the CryoSPARC convention. `--dry-run` reports the selected group and view count.

The External job publishes a `templates` output for Template Picker and records all projections in the job log. `template_views.tsv` records the viewing direction of each stack row. For cubic maps, `--output-size` resamples the pixel grid while preserving the field of view. `--lowpass` gives the Gaussian half-amplitude resolution in Å and defaults to 20 Å.

The same sampler spreads views across the asymmetric unit for every point group. It chooses each new direction to fill the largest remaining angular gap, measuring distance to all symmetry copies of the views already selected.

## Run on a local map

```bash
python -m pip install numpy scipy mrcfile
python create_symmetry_aware_templates.py --map vault.mrc --symmetry D39 \
  --num-templates 20 --output-size 256 --output vault_templates.mrcs
```

## Matched Create Templates comparisons

Each comparison uses the same reconstruction and template count. Native Create Templates ran with its default 2× zero-padding. The native stacks were Fourier-resampled to the same 256 × 256 grid and field of view, then low-pass filtered to match the 20 Å Gaussian applied by this tool. For every pair, we maximized normalized cross-correlation (NCC) over in-plane rotation inside a soft circular mask. The highlighted pairs are shown again after alignment.

| Example | Templates per stack | Pairs with NCC ≥ 0.98, native → symmetry-aware | Highest NCC, native → symmetry-aware |
| --- | ---: | ---: | ---: |
| D39 vault | 20 | 13 → 10 | 1.000 → 0.998 |
| C4 RyR | 24 | 6 → 1 | 0.988 → 0.984 |

### D39 vault

The native stack repeats the end-on view at positions 1 and 20. It has ten reverse-order pairs with NCC ≥ 0.995, and the symmetry-aware stack has one pair at that threshold. The D39 asymmetric unit spans only 9.23° in azimuth over one hemisphere. This run naturally spans end-on to side-on, with the closest directions 4.45° apart under D39. The symmetry-aware panel is displayed in polar-angle order with the original stack indices.

![Native and symmetry-aware stacks of 20 D39 vault templates](examples/vault-d39.png)

### C4 ryanodine receptor

C4 sampling retains both axial directions and covers the symmetry-unique azimuths. At a looser NCC cutoff of 0.95, the number of similar pairs increased from 29 to 42, even though the highest-similarity pairs became less frequent.

![Native and symmetry-aware stacks of 24 C4 RyR templates](examples/ryr-c4.png)
