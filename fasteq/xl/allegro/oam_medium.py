"""Load the official Allegro-OAM-M 0.2 eager weights without importing archive code.

The storage numbers below are specific to the SHA-256 pinned Zenodo release.
See https://zenodo.org/records/23472045 and the matching OAM-M pretrain config.
"""
import hashlib
from pathlib import Path
import zipfile
import yaml
import torch
from allegro.model import AllegroModel

NAME = "Allegro-OAM-M-0.2.nequip.zip"
SHA256 = "1e4a94a75ead37625eadca53efbbc5e82396deb145c44203bdb9e91aaf0646e4"


def load(path=NAME):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != SHA256:
        raise ValueError("Expected the exact official Allegro-OAM-M 0.2 package")
    with zipfile.ZipFile(path) as z:
        prefix = z.namelist()[0].split("/")[0] + "/"
        meta = yaml.safe_load(z.read(prefix + "model/package_metadata.txt"))
        types = [meta["atom_types"][i] for i in range(89)]
        model = AllegroModel(
            seed=1,
            model_dtype="float32",
            r_max=6.0,
            num_scalar_features=256,
            num_tensor_features=64,
            tp_path_channel_coupling=True,
            allegro_mlp_hidden_layers_depth=1,
            allegro_mlp_hidden_layers_width=1024,
            readout_mlp_hidden_layers_depth=1,
            readout_mlp_hidden_layers_width=128,
            type_names=types,
            num_layers=5,
            l_max=2,
            parity=False,
            radial_chemical_embed=dict(
                _target_="allegro.nn.TwoBodyBesselScalarEmbed",
                num_bessels=12,
                bessel_trainable=True,
                polynomial_cutoff_p=8,
            ),
            radial_chemical_embed_dim=512,
            scalar_embed_mlp_hidden_layers_width=512,
            per_type_energy_shifts=dict.fromkeys(types, 0.0),
            per_type_energy_shifts_trainable=False,
            per_type_energy_scales=dict.fromkeys(types, 1.0),
            per_type_energy_scales_trainable=False,
            avg_num_neighbors=3843.08638017165,
            pair_potential=dict(
                _target_="nequip.nn.pair_potential.ZBL", units="metal", chemical_species=types
            ),
        )
        fields = {
            13: "edge_norm._rmax_recip",
            14: "radial_chemical_embed.bessel_encode.bessel_weights",
            15: "radial_chemical_embed.type_embed.center_embed.weight",
            16: "radial_chemical_embed.type_embed.neighbor_embed.weight",
            17: "radial_chemical_embed.type_embed.basis_linear.mlp.0.weight",
            19: "scalar_embed_mlp.mlp_module.mlp.0.weight",
            21: "scalar_embed_mlp.mlp_module.mlp.2.weight",
            24: "tensor_embed.env_embed_linear.mlp.0.weight",
            27: "allegro.first_layer_env_embed_projection.mlp.0.weight",
            59: "edge_readout.mlp_module.mlp.0.weight",
            61: "edge_readout.mlp_module.mlp.2.weight",
            63: "per_type_energy_scale_shift.scales",
            64: "per_type_energy_scale_shift.shifts",
            65: "pair_potential.atomic_numbers",
            66: "pair_potential._qqr2exesquare",
        }
        for i in range(5):
            for j in (0, 2):
                fields[29 + 4 * i + j] = f"allegro.latents.{i}.mlp.{j}.weight"
            fields[49 + 2 * i] = f"allegro.tps.{i}.weights"
            fields[50 + 2 * i] = f"allegro.tps.{i}.w3j"
        ref = model.state_dict()
        state = {"model._empty": ref["model._empty"]}
        assert state["model._empty"].numel() == 0
        for idx, field in fields.items():
            name = "model.func." + field
            blob = bytearray(z.read(prefix + f".data/{idx}.storage"))
            state[name] = torch.frombuffer(blob, dtype=ref[name].dtype).reshape(ref[name].shape)
            if idx in (13, 65, 66) or field.endswith(".w3j"):
                torch.testing.assert_close(state[name], ref[name])
        model.load_state_dict(state, strict=True)
        if not all(
            abs(t.scatter_factor - 0.01613094932764624) < 1e-12
            for t in model.model.func.allegro.tps
        ):
            raise ValueError("unexpected normalization")
        if abs(model.model.func.edge_eng_sum._factor - 0.011406303656555235) > 1e-12:
            raise ValueError("unexpected energy normalization")
    return model.eval().requires_grad_(False), types
