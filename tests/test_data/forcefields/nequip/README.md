`sr_ti_o3.nequip.zip` is a small NequIP model for SrTiO3. It is only for the tests and has no physical
meaning. It was trained on 40 distorted cells of SrTiO3 with springs between neighbors, with nequip
0.19.3 and torch 2.16.0. A compiled NequIP model only works on the type of machine that compiled it.
So the tests compile this package, see `compile_nequip` in `tests/conftest.py`.

To make it again, run in this folder:

    python make_data.py
    nequip-train -cp $PWD -cn sr_ti_o3 hydra.run.dir=.
    nequip-package build best.ckpt sr_ti_o3.nequip.zip
