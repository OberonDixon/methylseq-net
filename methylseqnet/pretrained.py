import gin
import torch
from torch import nn

# A HuggingFace repo id on its own resolves to whatever `main` points at on the day of the install, so
# two environments built from the same pinned package versions can still load different weights. These
# are the commits the manuscript's models were trained against; pinning them makes the weights as fixed
# as the code. Basenji2 needs no entry: basenji2-pytorch fetches it from an immutable Zenodo record and
# verifies an md5, so its weights cannot change without the download failing.
PRETRAINED_REVISIONS = {
    "johahi/borzoi-replicate-0": "521db103372769581b8d1d616e6a3b496da490c5",
    "johahi/borzoi-replicate-1": "ad05f7a1c7d5b033149e4bd68620c4b54c557b2d",
    "johahi/borzoi-replicate-2": "871a31b59e976b17a11d1f221b0907b0c593a57a",
    "johahi/borzoi-replicate-3": "da3b900237f3914cf36859ff455cd63f5a7ecc9c",
    "gtca/alphagenome_pytorch": "b01c0ffa73e07c053491f3b5ea8bcf67d93b9920",
}


def pinned_revision(repo_id):
    """The commit to load `repo_id` at, or 'main' for a repo this project does not pin (a local path,
    or weights someone passes in themselves)."""
    return PRETRAINED_REVISIONS.get(str(repo_id), "main")

@gin.configurable
@gin.register
def basenji2_pytorch(
    pretrained_seq_model_weights,
    remove_crop=False,
    reinitialize=False,
    rewrite_conv_dna_channels_to=None,
    ):
    if rewrite_conv_dna_channels_to is not None and not reinitialize:
        raise ValueError("rewrite_conv_dna_channels_to can only be used when reinitialize is True, as it requires modifying the architecture and reinitializing the weights.")
    import json
    import torch
    from basenji2_pytorch import Basenji2, basenji2_params, basenji2_weights
    model_params = basenji2_params['model']
    model_params.pop("head_human", None)

    basenji2 = Basenji2(model_params)
    if reinitialize:
        # Code copied from https://github.com/d-laub/basenji2-pytorch/blob/d581fb6d607217c32e6f27b6ff3ebb46fde62268/basenji2_pytorch/model.py#L199
        # The getattr call was modified to explicitly handle non-existed, rather than implicitly relying on default=False
        @torch.no_grad()
        def init_weights(m):
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.kaiming_normal_(
                    m.weight, nonlinearity="relu"
                )  # matches Keras, gain of sqrt(2) regardless of activation function
                if getattr(m, "bias", None) is not None:
                    m.bias.fill_(0)
        if rewrite_conv_dna_channels_to is not None:
            old = basenji2.model.trunk[0].block[1]
            basenji2.model.trunk[0].block[1] = nn.Conv1d(
                in_channels=rewrite_conv_dna_channels_to,
                out_channels=old.out_channels,
                kernel_size=old.kernel_size,
                padding="same",
                bias=False,  # bias=False because it's always followed by BatchNorm
            )
        basenji2.apply(init_weights)
    else:
        if pretrained_seq_model_weights is None:
            basenji2.load_state_dict(torch.load(basenji2_weights()), strict=False)
        else:
            basenji2.load_state_dict(torch.load(pretrained_seq_model_weights), strict=False)
    if remove_crop:
        for name, module in basenji2.named_modules():
            if 'Cropping1d' in module.__class__.__name__:
                # Split the name to navigate to parent
                parts = name.split('.')
                parent = basenji2
                for part in parts[:-1]:
                    parent = getattr(parent, part)
                # Replace the module
                setattr(parent, parts[-1], nn.Identity())

    return basenji2

@gin.configurable
@gin.register
def borzoi_pytorch(
    pretrained_seq_model_weights,
    remove_crop=False,
    reinitialize=False,
    rewrite_conv_dna_channels_to=None,
    ):
    if rewrite_conv_dna_channels_to is not None and not reinitialize:
        raise ValueError("rewrite_conv_dna_channels_to can only be used when reinitialize is True, as it requires modifying the architecture and reinitializing the weights.")
    from borzoi_pytorch import Borzoi
    class BorzoiEmbedder(Borzoi):
        def __init__(self, pretrained_model, remove_crop=False, reinitialize=False):
            super().__init__(pretrained_model.config)
            if reinitialize:
                if rewrite_conv_dna_channels_to is not None:
                    self.conv_dna.conv_layer = nn.Conv1d(
                        in_channels=rewrite_conv_dna_channels_to,
                        out_channels=self.conv_dna.conv_layer.out_channels,
                        kernel_size=self.conv_dna.conv_layer.kernel_size,
                        stride=self.conv_dna.conv_layer.stride,
                        padding="same",
                        bias=self.conv_dna.conv_layer.bias is not None
                    )
                self.apply(self._init_weights)
            else:
                self.load_state_dict(pretrained_model.state_dict(), strict=False)
            if remove_crop:
                self.crop = nn.Identity()
        def forward(self, x, is_human=True, data_parallel_training=False):
            # Run through all layers until final embeddings
            x = self.get_embs_after_crop(x)
            x = self.final_joined_convs(x)
            return x
    borzoi = Borzoi.from_pretrained(pretrained_seq_model_weights,
                                    revision=pinned_revision(pretrained_seq_model_weights))
    borzoi_embedder = BorzoiEmbedder(borzoi, remove_crop=remove_crop, reinitialize=reinitialize)

    return borzoi_embedder

@gin.configurable
@gin.register
def alphagenome_pytorch(
    pretrained_seq_model_weights,
    reinitialize=False,
    remove_crop=False,  # no-op: AlphaGenome has no explicit crop layer; kept for API symmetry
    resolution=128,
    ):
    import os
    from alphagenome_pytorch import AlphaGenome
    from huggingface_hub import hf_hub_download

    if resolution not in (1, 128):
        raise ValueError("alphagenome-pytorch only supports embedding resolutions of 1 or 128.")

    class AlphaGenomeEmbedder(nn.Module):
        def __init__(self, model, reinitialize=False, resolution=128):
            super().__init__()
            self.model = model
            self.resolution = resolution
            if reinitialize:
                @torch.no_grad()
                def init_weights(m):
                    if isinstance(m, (nn.Conv1d, nn.Linear)):
                        nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                        if getattr(m, "bias", None) is not None:
                            m.bias.fill_(0)
                self.model.apply(init_weights)

        def forward(self, x):
            # x: (N, 4, L) NCL from MethylSeqNet — AlphaGenome expects NLC
            x = x.permute(0, 2, 1)
            embeddings = self.model.encode(
                x,
                # human. A tensor rather than 0: alphagenome-pytorch indexes an embedding with this,
                # so an int raises TypeError. One index per sample, and bitwise identical to passing 0
                # on the versions that accept an int.
                organism_index=torch.zeros(x.shape[0], dtype=torch.long, device=x.device),
                resolutions=(self.resolution,),
                channels_last=False, # return NCL: (N, 3072, L//128)
            )
            return embeddings[f'embeddings_{self.resolution}bp']

    if os.path.isfile(pretrained_seq_model_weights):
        local_path = pretrained_seq_model_weights
    else:
        local_path = hf_hub_download(
            repo_id="gtca/alphagenome_pytorch",
            filename=pretrained_seq_model_weights,
            revision=pinned_revision("gtca/alphagenome_pytorch"),
        )

    model = AlphaGenome.from_pretrained(local_path)
    return AlphaGenomeEmbedder(model, reinitialize=reinitialize, resolution=resolution)