# Decoding tutorials

Use `tutorials/basics/decoding_abiss.yaml` for external ABISS decoding and
`tutorials/waterz_decoding.yaml` for waterz agglomeration of saved affinities.
The ABISS setup is documented in `tutorials/basics/README.md`.

```bash
python scripts/main.py --config tutorials/waterz_decoding.yaml --mode test
```

Replace the prediction path in the config and install the optional decoder
package described in `INSTALLATION.md` before running.

## References

- Lu R, Zlateski A, Seung HS. *Large-scale image segmentation based on distributed clustering algorithms.* 2021. [arXiv:2106.10795](https://arxiv.org/abs/2106.10795) (ABISS)
- Funke J, et al. *Large Scale Image Segmentation with Structured Loss Based Deep Learning for Connectome Reconstruction.* IEEE TPAMI 41(7), 2019. [doi:10.1109/TPAMI.2018.2835450](https://doi.org/10.1109/TPAMI.2018.2835450) (waterz)
