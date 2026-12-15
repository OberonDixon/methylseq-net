import argparse
import json
from pathlib import Path
import gin
from collections import defaultdict
import re
import os
from io import StringIO
import ast
import re
from multiprocessing import Pool
import warnings
from typing import Type, Set
from functools import partial
import logging
import sys
from datetime import datetime, timedelta, timezone

import torch
from torch import nn
from tqdm.auto import tqdm
import numpy as np
import pandas as pd
import h5py
from captum.attr import Attribution, IntegratedGradients
from lightning import Trainer
from lightning.pytorch.strategies import DDPStrategy

from methylseqnet.model import ConditionedSeqNN, resolve_local_checkpoint
from methylseqnet.encoding import one_hot_encode_dna
from methylseqnet.dataset import MultiMethylDataset,BaseHDF5Dataset
from methylseqnet.writers import HDF5PredictionWriter
from methylseqnet.readers import load_track, load_total_counts
from methylseqnet.datamodule import MethylSeqDataModule
from methylseqnet.builders import SingleFastaHandler, MultiFileCpGHandler
from methylseqnet.transforms import InsertSyntheticCpG
from methylseqnet.hub import release_checkpoint_path, DEFAULT_REPO, DEFAULT_BASE, DEFAULT_VERSION
from methylseqnet.attribution import AttributionConfig, describe_transform, compute_batch_attributions, locus_attributions, find_peaks, build_attribution_baselines

# With several ranks, all but rank 0 wait at a barrier while rank 0 merges the ranks' prediction shards, so the process group's timeout
# has to be far longer than any merge (the default is 30 minutes).
MULTI_RANK_TIMEOUT = timedelta(hours=24)

# The supplemental outputs saved next to the predictions unless the caller picks others: the default of both the Python API (Predictor) and the command line
# (--supplemental-outputs), so a run gives the same fields either way. Pass an empty set / list for none.
DEFAULT_SUPPLEMENTAL_OUTPUTS = (
    "conditional_seq_rep",
    "unconditional_seq_rep",
    "true_conditioning_state_rep",
    "imputed_conditioning_state_rep",
    "cpg_density",
)


class Predictor:
    def __init__(
        self,
        model: str | Path | nn.Module | None = None,
        true_conditioning_state_weight: float | None = None,
        device: str = 'auto',
        supplemental_outputs: set | None = None,    # None: DEFAULT_SUPPLEMENTAL_OUTPUTS, as on the command line; set() for none
        remove_crop_for_variable_input_length: bool = False,
        crop_off_output: int | None = None,
        crop_off_conditioning_input: int | None = None,
    ):
        for name, value in (("crop_off_output", crop_off_output), ("crop_off_conditioning_input", crop_off_conditioning_input)):
            if value is not None and value < 0:
                raise ValueError(f"{name} must be >= 0, got {value}")
        if remove_crop_for_variable_input_length and (crop_off_output is not None or crop_off_conditioning_input is not None):
            raise ValueError("crop_off_output / crop_off_conditioning_input cannot be combined with remove_crop_for_variable_input_length")
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        if model is None:
            model = release_checkpoint_path()  # the default release, as a path so that outputs can record which file was used
        # recorded with outputs that say how they were made, such as attributions; the file's size and time are those at loading
        self.model_checkpoint = "model object passed directly" if isinstance(model, nn.Module) else str(model)
        self.model_checkpoint_details = {}
        if not isinstance(model, nn.Module) and os.path.isfile(model):
            stat = os.stat(model)
            self.model_checkpoint_details = {
                "model_checkpoint_bytes": stat.st_size,
                "model_checkpoint_modified": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
            }
        self.variable_input_length = remove_crop_for_variable_input_length and not isinstance(model, nn.Module)
        if isinstance(model, nn.Module):
            # Pre-loaded model
            self.model = model
            if remove_crop_for_variable_input_length:
                warnings.warn("Model provided directly as nn.Module; it may be unsafe to change crop settings so this will be skipped.")
        else:
            # Load from checkpoint
            self.model = ConditionedSeqNN.load_from_checkpoint(model, map_location = self.device)
            if remove_crop_for_variable_input_length:
                self.model.crop_off_output = 0
                self.model.crop_off_conditioning_input = 0
                for module in self.model.sequence_encoder.modules():
                    if hasattr(module, 'crop'):
                        module.crop = nn.Identity()
                    if hasattr(module, 'cropping'):
                        module.cropping = nn.Identity()
        if crop_off_output is not None:
            self.model.crop_off_output = crop_off_output
        if crop_off_conditioning_input is not None:
            self.model.crop_off_conditioning_input = crop_off_conditioning_input
        self.model.eval()
        self.supplemental_predict_outputs_at_load_time = self.model.supplemental_predict_outputs
        self.true_conditioning_state_weight_at_load_time = self.model.true_conditioning_state_weight
        self.model.supplemental_predict_outputs = set(DEFAULT_SUPPLEMENTAL_OUTPUTS if supplemental_outputs is None else supplemental_outputs)
        if true_conditioning_state_weight is not None:
            self.model.true_conditioning_state_weight = true_conditioning_state_weight
        self.model.to(self.device)

    @classmethod
    def from_release(cls, base=DEFAULT_BASE, version=DEFAULT_VERSION, *,
                     repo_id=DEFAULT_REPO, filename=None, **predictor_kwargs):
        path = release_checkpoint_path(base=base, version=version,
                                       repo_id=repo_id, filename=filename)
        return cls(model=path, **predictor_kwargs)

    @classmethod
    def from_local(cls, run_id, *, checkpoints_dir, checkpoint_type: str = "best", **predictor_kwargs):
        ckpt = resolve_local_checkpoint(checkpoints_dir, run_id, checkpoint_type)
        return cls(model=ckpt, **predictor_kwargs)

    def to(self, device):
        self.device = torch.device(device)
        self.model.to(self.device)
        return self

    def cuda(self, device=None):
        self.device = torch.device('cuda' if device is None else device)
        return self.to(self.device)

    def cpu(self):
        self.device = torch.device('cpu')
        return self.to(self.device)
    
    def predict_dataset(
        self,
        dataset_path: str | Path | dict[str,str | Path],
        output_path: str | Path,
        gpus: int = 1,
        num_nodes: int = 1,
        num_workers: int = 4,
        no_targets: bool = False,
        restrict_to_dataset_tasks: bool = False,
        attribution: AttributionConfig | None = None,
        transforms: tuple = (),
        **kwargs,
    ):
        """
        attribution (default None, none): an AttributionConfig makes the run also compute attributions of the predictions to the conditioning
        state and save them in predictions.h5, one dataset per target group (see methylseqnet/attribution.py). It costs about
        n_steps forward and backward passes per target group and sample, and needs substantially more GPU memory than prediction alone.
        Multi-GPU prediction (gpus * num_nodes > 1) is not supported from a notebook, as for other multi-GPU Lightning use in this
        package: run methylseqnet-predict instead.
        restrict_to_dataset_tasks (default False, all tasks of the dataset key as always): predict and save only the tasks
        that each dataset file describes in its own io_mappings, matched to those of its dataset key by (state_name,
        data_type), in the order of the file's tracks. Meant for files with a subset of a dataset key's tasks, e.g. one cell
        line; the predictions then line up with the file's targets. See ConditionedSeqNN.add_dataset_view.
        """
        if restrict_to_dataset_tasks:
            if not isinstance(dataset_path, dict):
                raise ValueError("restrict_to_dataset_tasks needs dataset_path as {dataset_key: file}, to know which tasks to take the file's from.")
            views = {}
            for base_key, dataset_file in dataset_path.items():
                dataset_file = Path(dataset_file)
                view_key = f"{base_key}:{dataset_file.parent.name}/{dataset_file.stem}"
                if view_key not in self.model.dataset_keys:
                    with h5py.File(dataset_file, 'r') as f:
                        dataset_io_mappings_df = pd.read_csv(StringIO(f.attrs['io_mappings']), sep='\t')
                    self.model.add_dataset_view(view_key, base_key, dataset_io_mappings_df)
                views[view_key] = dataset_file
            dataset_path = views
        if attribution is not None:
            attribution.validate()
            attribution.check_model(self.model)
            if not isinstance(dataset_path, dict) or len(dataset_path) != 1 or "all" in dataset_path:
                raise ValueError("Attribution needs dataset_path as {dataset_key: file} with one dataset key of the model other than 'all'.")
        data_module = MethylSeqDataModule(
            predict_dataset_file = dataset_path,
            batch_size = 1,
            transforms = transforms,
            **kwargs,
        )
        data_module.setup(stage="predict")

        dataset_options = None
        if attribution is not None:
            (dataset_key, dataset_file), = dataset_path.items()
            files = dataset_file if isinstance(dataset_file, (list, tuple)) else [dataset_file]
            run_details = {
                **self.model_checkpoint_details,
                "variable_input_length": self.variable_input_length,
                "dataset_key": dataset_key,
                "dataset_files": [os.path.abspath(file) for file in files],
                "restrict_to_dataset_tasks": restrict_to_dataset_tasks,
                "loader_transforms": [describe_transform(t) for dataset in data_module.predict_dataset.datasets for t in getattr(dataset, "transforms", [])],
            }
            dataset_options = attribution.dataset_options(attribution.provenance(self.model, self.model_checkpoint, run_details))
        pred_writer = HDF5PredictionWriter(
            output_dir=output_path, write_interval="batch", no_targets=no_targets, dataset_options=dataset_options,
        )

        strategy = "auto"
        if gpus * num_nodes != 1:
            interactive = hasattr(sys, "ps1") or "ipykernel" in sys.modules  # notebooks cannot start the ranks as new processes
            strategy = DDPStrategy(timeout=MULTI_RANK_TIMEOUT, **({"start_method": "fork"} if interactive else {}))

        train = Trainer(
            accelerator="auto",
            devices=gpus,
            num_nodes=num_nodes,
            strategy=strategy,
            callbacks=[pred_writer],
            logger=False,
            inference_mode=attribution is None,  # attributions need gradients, which inference mode does not allow
        )

        self.model.predict_extra_outputs = None if attribution is None else partial(compute_batch_attributions, config=attribution)
        try:
            train.predict(
                model=self.model,
                dataloaders=data_module,
                return_predictions=False,
            )
        finally:
            self.model.predict_extra_outputs = None

    def predict_locus(
        self,
        chromosome,
        start,
        end,
        sequence_path,
        methylation_paths,
        target_paths: tuple[tuple[str | Path] | str | Path,...] | None = None, # match with channel subset
        normalize_counts_per = None, # if not None, normalize target counts by the total counts loaded from target paths divided by this number
        channel_subset: tuple[int] or None = None, # match with target_paths
        methylation_load_kwargs = {
            'extend_cpg_sites':False,
            'cpg_values_rescale':1.0,
        },
        **kwargs
    ) -> dict[str,torch.Tensor]:
        if target_paths is not None and channel_subset is not None:
            if len(target_paths) != len(channel_subset):
                warnings.warn(f"If target_paths and channel_subset are both provided, you may want them both to have the same length. Got {len(target_paths)} target paths and channel subset {channel_subset} of length {len(channel_subset)}.")
        cpg_handler = MultiFileCpGHandler(
            cpg_files=methylation_paths if isinstance(methylation_paths,list) else [methylation_paths],
            **methylation_load_kwargs,
        )
        fasta_handler = SingleFastaHandler(
            ref_genome=sequence_path,
        )
        sequence = fasta_handler.load_sequences(source=chromosome,start=start,end=end)
        cpg_ratio, cpg_valid = cpg_handler.load_cpg(source=chromosome,start=start,end=end,sequence=sequence)
        prediction_dict = self.predict_from_sequence(
            sequence = sequence,
            methylation = cpg_ratio,
            valid_cpgs = cpg_valid,
            channel_subset = channel_subset,
            **kwargs,
        )
        if target_paths is not None:
            targets = self.load_targets(
                chromosome=chromosome,
                start=start,
                end=end,
                target_paths=target_paths,
                normalize_counts_per=normalize_counts_per,
            )
            prediction_dict["targets"] = targets
        prediction_dict["specifier"] = f"{chromosome}:{start}-{end}|{channel_subset}"
        prediction_dict["output_coordinates"] = self.model.crop_targets(
            torch.arange(start, end, step=self.model.total_stride, device='cpu')
        ) + self.model.total_stride // 2  # coordinates of the center of each output bin
        INPUT_SHAPED = {"sequence", "conditioning_state", "sequence_attributions", "conditioning_state_attributions"}
        if any(key in prediction_dict for key in INPUT_SHAPED):
            prediction_dict["input_coordinates"] = torch.arange(start, end, device='cpu')


        return prediction_dict

    def predict_tiled_locus(
        self,
        chromosome,
        start,
        end,
        step,
        chunk_length,
        sequence_path,
        methylation_paths,
        target_paths = None,
        channel_subset = None,
        methylation_load_kwargs = {
            'extend_cpg_sites':False,
            'cpg_values_rescale':1.0,
        },        
    ) -> dict[str,torch.Tensor]:
        if (end - start - chunk_length) % step != 0:
            raise ValueError(
                f"Step size {step} with chunk length {chunk_length} does not evenly divide the locus length {end - start}."
                +f"Remainder (end - start - chunk_length) % step = {(end - start - chunk_length) % step} != 0.")
        predictions_dict_list = []    
        for chunk_start in tqdm(range(start, end - chunk_length + 1, step), leave=False, desc=f"Predicting {chromosome}:{start}-{end} in tiles"):
            chunk_end = chunk_start + chunk_length
            prediction_chunk_dict = self.predict_locus(
                chromosome=chromosome,
                start=chunk_start,
                end=chunk_end,
                sequence_path=sequence_path,
                methylation_paths=methylation_paths,
                target_paths=target_paths,
                channel_subset=channel_subset,
                methylation_load_kwargs=methylation_load_kwargs,
            )
            predictions_dict_list.append(prediction_chunk_dict)
        prediction_dict = {
            key: torch.cat([d[key] for d in predictions_dict_list], dim=-1) for key in predictions_dict_list[0].keys() if key != "specifier"
        }
        prediction_dict["specifier"] = f"{chromosome}:{start}-{end}|{channel_subset}"

        return prediction_dict

    def predict_from_sequence(
        self,
        sequence: str,
        methylation: np.ndarray,
        valid_cpgs: np.ndarray,
        channel_subset = None,
        **kwargs,
    ) -> dict[str,torch.Tensor]:
        x_methylseq = torch.permute(
            torch.tensor(
                one_hot_encode_dna(
                    dna_strand=sequence, 
                    cpg_methylation=methylation, 
                    valid_cpgs=valid_cpgs,
                ),
                dtype=torch.float32,
                device=self.device,
            ).unsqueeze(0),
            (0,2,1),
        )
        sequence = x_methylseq[:, :4, :]
        methylation = x_methylseq[:, 4:, :]
        return self.predict_from_tensors(
            sequence_tensor=sequence,
            methylation_tensor=methylation,
            channel_subset=channel_subset,
            **kwargs,
        )

    def predict_from_tensors(
        self,
        sequence_tensor,
        methylation_tensor,
        channel_subset = None,
        capture_attributions: bool = False,
        attribution_class: Type[Attribution] = IntegratedGradients,
        attribution_peak_kwargs={"peak_threshold": 10},
        attribution_constructor_kwargs: dict = {},
        attribution_baseline_kwargs: dict = {"attribution_baselines_per_sample": 5},
        attribution_kwargs: dict = {},
    ) -> dict[str,torch.Tensor]:
        if methylation_tensor.ndim == 3:
            methylation_tensor = methylation_tensor.unsqueeze(1)
        with torch.no_grad():
            output = self.model(sequence_tensor.to(self.device), methylation_tensor.to(self.device))
            if channel_subset is not None:
                output = output[:,channel_subset,:]
        prediction_dict = {
            "predictions": output.cpu(),
            **{key: value.cpu() for key, value in self.model.hooked_supplemental_outputs.items()},
        }
        self.model.hooked_supplemental_outputs.clear()
        if capture_attributions:
            peak_positions, peak_weights = find_peaks(
                predictions=output,
                **attribution_peak_kwargs,
            )
            sequence_baselines, conditioning_baselines = build_attribution_baselines(
                sequence=sequence_tensor,
                conditioning_state=methylation_tensor,
                **attribution_baseline_kwargs,
            )
            attribution_dict = self.compute_attributions(
                sequence=sequence_tensor.to(self.device),
                conditioning_state=methylation_tensor.to(self.device),
                sequence_baselines=[sequence_baseline.to(self.device) for sequence_baseline in sequence_baselines],
                conditioning_baselines=[conditioning_baseline.to(self.device) for conditioning_baseline in conditioning_baselines],
                channel_subset=channel_subset,
                positions=peak_positions.to(self.device),
                weights=peak_weights.to(self.device),
                attribution_class=attribution_class,
                attribution_constructor_kwargs=attribution_constructor_kwargs,
                attribution_kwargs=attribution_kwargs,
            )
            prediction_dict.update(attribution_dict)
        return prediction_dict

    def load_targets(
        self,
        chromosome,
        start,
        end,
        target_paths,
        normalize_counts_per=None,
        softclip_threshold=None,
        **kwargs,
    ):
        # TODO: builders::MultiFileLabelHandler should exist and be used here
        targets_list_by_channel = []
        for target_idx, target_path_for_channel in enumerate(target_paths):
            if softclip_threshold is not None:
                softclip_for_channel = softclip_threshold[target_idx] if isinstance(softclip_threshold,list) else softclip_threshold
            else:
                softclip_for_channel = np.inf
            targets_list = [
                load_track(
                    file_path=target_path,
                    contig=chromosome,
                    start=start,
                    end=end,
                    nan_to_zero=True,
                    bin_size=self.model.total_stride,
                    **kwargs
                ) for target_path in (target_path_for_channel if isinstance(target_path_for_channel,list) else [target_path_for_channel])]
            if normalize_counts_per is not None:
                counts_normalization = np.mean(
                    [load_total_counts(target_path)
                    for target_path in (
                        target_path_for_channel if isinstance(target_path_for_channel,list)
                        else [target_path_for_channel]
                        )
                    ]
                ) / normalize_counts_per
            else:
                counts_normalization = 1.0
            target_for_channel = self.model.crop_targets(
                torch.tensor(
                    np.stack(targets_list, axis=0), dtype=torch.float32
                ).mean(dim=0, keepdim=True)
            ).unsqueeze(1) / counts_normalization  # (1, 1, L)
            target_for_channel = torch.where(
                target_for_channel > softclip_for_channel,
                softclip_for_channel + torch.sqrt(target_for_channel - softclip_for_channel),
                target_for_channel,
            )
            targets_list_by_channel.append(
                target_for_channel
            )
        targets = torch.cat(
            targets_list_by_channel,
            dim=1,
        ) # (1, n_targets, L)
        return targets

    def compute_attributions(
        self,
        sequence: torch.Tensor,
        conditioning_state: torch.Tensor,
        sequence_baselines: list[torch.Tensor],
        conditioning_baselines: list[torch.Tensor],
        channel_subset: Set[int] | list[int] | None,
        positions: torch.Tensor | None = None,
        weights: torch.Tensor | None = None,
        attribution_class: Type[Attribution] = IntegratedGradients,
        attribution_constructor_kwargs: dict = {},
        attribution_kwargs: dict = {},
    ) -> dict[str, torch.Tensor]:
        """Attributions of this predictor's model: see methylseqnet.attribution.locus_attributions."""
        return locus_attributions(
            self.model, sequence, conditioning_state, sequence_baselines, conditioning_baselines, channel_subset,
            positions=positions, weights=weights, attribution_class=attribution_class,
            attribution_constructor_kwargs=attribution_constructor_kwargs, attribution_kwargs=attribution_kwargs,
        )

    def _restore_model_state(self):
        self.model.predict_extra_outputs = None
        self.model.supplemental_predict_outputs = self.supplemental_predict_outputs_at_load_time
        self.model.true_conditioning_state_weight = self.true_conditioning_state_weight_at_load_time

    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self._restore_model_state()
        return False

    def __del__(self):
        try:
            self._restore_model_state()
        except (TypeError, AttributeError):
            pass

def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Run predictions with a specified model.")
    parser.add_argument("--dataset-keys", nargs='+', required=True, help="Dataset keys (e.g., atlas, longread) corresponding to the datasets being predicted on (must match length of --dataset-files)")
    parser.add_argument("--dataset-files", nargs='+', required=True, help="Paths to dataset H5 files (must match length of --dataset-keys)")
    parser.add_argument("--model-source", choices=["local", "huggingface"], default="huggingface", help="Source from which to load model checkpoint.")
    parser.add_argument("--model-identifier", default=None, help="e.g. slurm24807693task2; will reference checkpoints dir")
    parser.add_argument('--checkpoints-dir', type=str, required=False, default='', help='Directory to load trained checkpoints.')
    parser.add_argument("--checkpoint-type", choices=["best", "temp"], default="best", help="[local] Which checkpoint to load: 'best' (default, best validation loss) or 'temp' (most recent epoch checkpoint).")
    parser.add_argument("--hf-base", default=DEFAULT_BASE, help="[hf] model base, e.g. borzoi-rep0")
    parser.add_argument("--hf-version", default=DEFAULT_VERSION, help="[hf] release tag, e.g. v1.0")
    parser.add_argument("--hf-repo", default=DEFAULT_REPO, help="[hf] repo id")
    parser.add_argument("--true-conditioning-state-weight", type=float, default=None, help="If set, override the model's true_conditioning_state_weight with this value for prediction.")
    parser.add_argument("--no-targets", action='store_true', help="If set, do not include target tracks in the output H5 files.")
    parser.add_argument("--restrict-to-dataset-tasks", action='store_true', help="If set, predict and save only the tasks that each dataset file describes in its own io_mappings (matched to the tasks of its --dataset-keys entry by state_name and data_type), in the order of the file's tracks, instead of all tasks of the dataset key. For files with a subset of the tasks, such as one cell line.")
    parser.add_argument("--supplemental-outputs", nargs="*", required=False, default=list(DEFAULT_SUPPLEMENTAL_OUTPUTS), help=f"Supplemental outputs to include in predictions. Default: {list(DEFAULT_SUPPLEMENTAL_OUTPUTS)}")
    parser.add_argument("--synthetic-cpg", action='store_true', help="If set, add synthetic CpG data.")
    parser.add_argument("--variable-input-length", action='store_true', help="If set, sequence length can be any integer multiple of 128 that is >=16384. Use one input length per process (see README).")
    parser.add_argument("--crop-off-output", type=int, default=None, help="If set, override the model's crop_off_output for prediction: output bins removed from each side. Cannot be combined with --variable-input-length.")
    parser.add_argument("--crop-off-conditioning-input", type=int, default=None, help="If set, override the model's crop_off_conditioning_input for prediction: bp removed from each side of the conditioning input. Cannot be combined with --variable-input-length.")
    parser.add_argument("--center-methyl-frac", type=float, default=0.05, help="Fraction of CpGs methylated in the center window.")
    parser.add_argument("--input-attribution", choices=["conditioning_state", "sequence"], default=None, help="Also compute attributions of the predictions to this input and save them in predictions.h5. Only conditioning_state is supported; sequence is rejected until it has been implemented and tested. Needs a large GPU and about --attribution-n-steps forward+backward passes per data type per sample.")
    parser.add_argument("--attribution-targets", choices=["data_type", "all"], default=None, help="With --input-attribution, what to attribute: one group per data type (default), or one group of all the tasks.")
    parser.add_argument("--attribution-n-steps", type=int, default=None, help="With --input-attribution, integrated gradients steps (default 10).")
    parser.add_argument("--gpus", type=int, default=1, help="Number of GPUs to use per node")
    parser.add_argument("--num-nodes", type=int, default=1, help="Number of nodes (launch under srun with one task per GPU when >1)")
    parser.add_argument("--num-workers", type=int, default=8, help="Number of data loader workers")
    
    args = parser.parse_args()   

    if len(args.dataset_keys) != len(args.dataset_files):
        parser.error(f"--dataset-keys ({len(args.dataset_keys)}) and --dataset-files ({len(args.dataset_files)}) must have the same number of arguments")

    attribution = None
    if args.input_attribution is None:
        if args.attribution_targets is not None or args.attribution_n_steps is not None:
            parser.error("--attribution-targets and --attribution-n-steps need --input-attribution")
    else:
        settings = {} if args.attribution_targets is None else {"targets": args.attribution_targets}
        if args.attribution_n_steps is not None:
            settings["attribution_kwargs"] = {"n_steps": args.attribution_n_steps}
        try:
            attribution = AttributionConfig(inputs=args.input_attribution, **settings)
        except (NotImplementedError, ValueError) as e:
            parser.error(str(e))

    if args.variable_input_length and (args.crop_off_output is not None or args.crop_off_conditioning_input is not None):
        parser.error("--crop-off-output / --crop-off-conditioning-input cannot be combined with --variable-input-length")
    if (args.crop_off_output is not None and args.crop_off_output < 0) or (args.crop_off_conditioning_input is not None and args.crop_off_conditioning_input < 0):
        parser.error("--crop-off-output and --crop-off-conditioning-input must be >= 0")

    common = dict(
        true_conditioning_state_weight=args.true_conditioning_state_weight,
        supplemental_outputs=set(args.supplemental_outputs),
        remove_crop_for_variable_input_length=args.variable_input_length,
        crop_off_output=args.crop_off_output,
        crop_off_conditioning_input=args.crop_off_conditioning_input,
    ) 
    if args.model_source == "huggingface":
        if args.model_identifier is not None:
            parser.error("--model-identifier cannot be used when --model-source is 'huggingface'")
        if args.checkpoint_type != "best":
            parser.error("--checkpoint-type only applies when --model-source is 'local'")
        predictor = Predictor.from_release(
            base=args.hf_base, version=args.hf_version, repo_id=args.hf_repo, **common)
        output_label = f"{args.hf_base}-{args.hf_version}"
    elif args.model_source == "local":
        if not args.model_identifier:
            parser.error("--model-identifier is required when --model-source is 'local'")
        if args.checkpoints_dir == "":
            try:
                from methylseqnet_repro.paths import model_checkpoints
            except Exception as e:
                print(f"Failed to import model_checkpoints path: {e}. Using hardcoded dir.")
                model_checkpoints = "/clusterfs/nilah/oberon/lightning/"
            args.checkpoints_dir = model_checkpoints
        predictor = Predictor.from_local(
            args.model_identifier, checkpoints_dir=args.checkpoints_dir,
            checkpoint_type=args.checkpoint_type, **common)
        output_label = args.model_identifier
    else:
        parser.error(f"Unsupported model source: {args.model_source}")

    dataset_paths = [
        {dataset_key:dataset_file} for dataset_key, dataset_file in zip(args.dataset_keys, args.dataset_files)
    ]

    if args.synthetic_cpg:
        transforms = (
            partial(
                InsertSyntheticCpG,
                # modify parameters if needed
                center_window_size = 500,
                flank_width = 1000,
                center_cpg_frac = args.center_methyl_frac,
                flanking_cpg_frac = (args.center_methyl_frac + 0.95)/2,
                background_cpg_frac = 0.95,
                offset = 0,
            ),
        )
    else:
        transforms = ()

    for dataset_path in dataset_paths:
        dataset_name = Path(list(dataset_path.values())[0]).stem
        dataset_dir = Path(list(dataset_path.values())[0]).parent
        print(f"Running through {dataset_name}.")
        if args.synthetic_cpg:
            output_path = dataset_dir / output_label / f"{dataset_name}_synthetic_{args.center_methyl_frac}"
        elif args.true_conditioning_state_weight is not None:
            output_path = dataset_dir / output_label / f"{dataset_name}_truecondweight_{args.true_conditioning_state_weight}"
        else:
            output_path = dataset_dir / output_label / dataset_name

        predictor.predict_dataset(
            dataset_path=dataset_path,
            output_path=output_path,
            gpus = args.gpus,
            num_nodes = args.num_nodes,
            num_workers = args.num_workers,
            no_targets = args.no_targets,
            restrict_to_dataset_tasks = args.restrict_to_dataset_tasks,
            attribution = attribution,
            transforms = transforms,
        )

if __name__ == "__main__":
    main()