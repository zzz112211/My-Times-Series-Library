#!/usr/bin/env python3
"""
Analog-aware entrypoint for running TSLib models on aihwkit 1.0.0 RRAM presets.

This script mirrors the CLI of `run.py` and layers additional options that
convert any forecasting model in `models/` to analog modules without touching
the original library code. Use this when you need to benchmark inference,
standard analog training, or hardware-aware training flows on resistive memory
tiles.
"""

import argparse
import importlib
import os
import random
import sys
from dataclasses import dataclass
from types import MethodType
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.backends

from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from exp.exp_imputation import Exp_Imputation
from exp.exp_short_term_forecasting import Exp_Short_Term_Forecast
from exp.exp_anomaly_detection import Exp_Anomaly_Detection
from exp.exp_classification import Exp_Classification
from utils.print_args import print_args


# --------------------------------------------------------------------------- #
# Argument handling
# --------------------------------------------------------------------------- #

def build_parser() -> argparse.ArgumentParser:
    """Create an argument parser that mimics `run.py` plus analog flags."""

    parser = argparse.ArgumentParser(description="TSLib + aihwkit RRAM runner")

    # basic config
    parser.add_argument(
        "--task_name",
        type=str,
        required=True,
        default="long_term_forecast",
        help="task name, options:[long_term_forecast, short_term_forecast, imputation, classification, anomaly_detection]",
    )
    parser.add_argument("--is_training", type=int, required=True, default=1, help="status")
    parser.add_argument("--model_id", type=str, required=True, default="test", help="model id")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        default="Autoformer",
        help="model name, options: [Autoformer, Transformer, TimesNet, ...]",
    )

    # data loader
    parser.add_argument("--data", type=str, required=True, default="ETTh1", help="dataset type")
    parser.add_argument("--root_path", type=str, default="./data/ETT/", help="root path of the data file")
    parser.add_argument("--data_path", type=str, default="ETTh1.csv", help="data file")
    parser.add_argument(
        "--features",
        type=str,
        default="M",
        help="forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate",
    )
    parser.add_argument("--target", type=str, default="OT", help="target feature in S or MS task")
    parser.add_argument(
        "--freq",
        type=str,
        default="h",
        help="freq for time features encoding, options:[s, t, h, d, b, w, m], also accepts values like 15min or 3h",
    )
    parser.add_argument("--checkpoints", type=str, default="./checkpoints/", help="location of model checkpoints")

    # forecasting task
    parser.add_argument("--seq_len", type=int, default=96, help="input sequence length")
    parser.add_argument("--label_len", type=int, default=48, help="start token length")
    parser.add_argument("--pred_len", type=int, default=96, help="prediction sequence length")
    parser.add_argument("--seasonal_patterns", type=str, default="Monthly", help="subset for M4")
    parser.add_argument("--inverse", action="store_true", help="inverse output data", default=False)

    # imputation task
    parser.add_argument("--mask_rate", type=float, default=0.25, help="mask ratio")

    # anomaly detection task
    parser.add_argument("--anomaly_ratio", type=float, default=0.25, help="prior anomaly ratio (%%)")

    # model define
    parser.add_argument("--expand", type=int, default=2, help="expansion factor for Mamba")
    parser.add_argument("--d_conv", type=int, default=4, help="conv kernel size for Mamba")
    parser.add_argument("--top_k", type=int, default=5, help="for TimesBlock")
    parser.add_argument("--num_kernels", type=int, default=6, help="for Inception")
    parser.add_argument("--enc_in", type=int, default=7, help="encoder input size")
    parser.add_argument("--dec_in", type=int, default=7, help="decoder input size")
    parser.add_argument("--c_out", type=int, default=7, help="output size")
    parser.add_argument("--d_model", type=int, default=512, help="dimension of model")
    parser.add_argument("--n_heads", type=int, default=8, help="num of heads")
    parser.add_argument("--e_layers", type=int, default=2, help="num of encoder layers")
    parser.add_argument("--d_layers", type=int, default=1, help="num of decoder layers")
    parser.add_argument("--d_ff", type=int, default=2048, help="dimension of fcn")
    parser.add_argument("--moving_avg", type=int, default=25, help="window size of moving average")
    parser.add_argument("--factor", type=int, default=1, help="attn factor")
    parser.add_argument(
        "--distil",
        action="store_false",
        help="whether to use distilling in encoder, using this argument means not using distilling",
        default=True,
    )
    parser.add_argument("--dropout", type=float, default=0.1, help="dropout")
    parser.add_argument(
        "--embed",
        type=str,
        default="timeF",
        help="time features encoding, options:[timeF, fixed, learned]",
    )
    parser.add_argument("--activation", type=str, default="gelu", help="activation")
    parser.add_argument(
        "--channel_independence",
        type=int,
        default=1,
        help="0: channel dependence 1: channel independence for FreTS model",
    )
    parser.add_argument(
        "--decomp_method",
        type=str,
        default="moving_avg",
        help="method of series decomposition, only support moving_avg or dft_decomp",
    )
    parser.add_argument("--use_norm", type=int, default=1, help="normalize inputs; True 1 False 0")
    parser.add_argument("--down_sampling_layers", type=int, default=0, help="num of down sampling layers")
    parser.add_argument("--down_sampling_window", type=int, default=1, help="down sampling window size")
    parser.add_argument(
        "--down_sampling_method",
        type=str,
        default=None,
        help="down sampling method, only support avg, max, conv",
    )
    parser.add_argument("--seg_len", type=int, default=96, help="segment length for SegRNN")

    # optimization
    parser.add_argument("--num_workers", type=int, default=10, help="data loader num workers")
    parser.add_argument("--itr", type=int, default=1, help="experiment repetitions")
    parser.add_argument("--train_epochs", type=int, default=10, help="train epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="batch size")
    parser.add_argument("--patience", type=int, default=3, help="early stopping patience")
    parser.add_argument("--learning_rate", type=float, default=0.0001, help="optimizer learning rate")
    parser.add_argument("--des", type=str, default="test", help="exp description")
    parser.add_argument("--loss", type=str, default="MSE", help="loss function")
    parser.add_argument("--lradj", type=str, default="type1", help="adjust learning rate")
    parser.add_argument(
        "--use_amp",
        action="store_true",
        help="use automatic mixed precision training",
        default=False,
    )

    # GPU settings
    parser.add_argument("--use_gpu", type=bool, default=True, help="use gpu")
    parser.add_argument("--gpu", type=int, default=0, help="gpu id")
    parser.add_argument("--gpu_type", type=str, default="cuda", help="gpu type (cuda or mps)")
    parser.add_argument("--use_multi_gpu", action="store_true", help="use multiple gpus", default=False)
    parser.add_argument("--devices", type=str, default="0,1,2,3", help="device ids for multi gpus")

    # de-stationary projector params
    parser.add_argument(
        "--p_hidden_dims",
        type=int,
        nargs="+",
        default=[128, 128],
        help="hidden dims of projector (list)",
    )
    parser.add_argument("--p_hidden_layers", type=int, default=2, help="num hidden layers in projector")

    # metrics (dtw)
    parser.add_argument(
        "--use_dtw",
        type=bool,
        default=False,
        help="controller for dtw metric (dtw is time consuming, not suggested unless necessary)",
    )

    # augmentation
    parser.add_argument("--augmentation_ratio", type=int, default=0, help="Augmentation multiplier")
    parser.add_argument("--seed", type=int, default=2, help="Randomization seed")
    parser.add_argument("--jitter", default=False, action="store_true", help="Jitter preset augmentation")
    parser.add_argument("--scaling", default=False, action="store_true", help="Scaling preset augmentation")
    parser.add_argument(
        "--permutation",
        default=False,
        action="store_true",
        help="Equal Length Permutation preset augmentation",
    )
    parser.add_argument(
        "--randompermutation",
        default=False,
        action="store_true",
        help="Random Length Permutation preset augmentation",
    )
    parser.add_argument("--magwarp", default=False, action="store_true", help="Magnitude warp preset augmentation")
    parser.add_argument("--timewarp", default=False, action="store_true", help="Time warp preset augmentation")
    parser.add_argument("--windowslice", default=False, action="store_true", help="Window slice preset augmentation")
    parser.add_argument("--windowwarp", default=False, action="store_true", help="Window warp preset augmentation")
    parser.add_argument("--rotation", default=False, action="store_true", help="Rotation preset augmentation")
    parser.add_argument("--spawner", default=False, action="store_true", help="SPAWNER preset augmentation")
    parser.add_argument("--dtwwarp", default=False, action="store_true", help="DTW warp preset augmentation")
    parser.add_argument("--shapedtwwarp", default=False, action="store_true", help="Shape DTW warp preset augmentation")
    parser.add_argument("--wdba", default=False, action="store_true", help="Weighted DBA preset augmentation")
    parser.add_argument("--discdtw", default=False, action="store_true", help="Discriminative DTW warp preset")
    parser.add_argument("--discsdtw", default=False, action="store_true", help="Discriminative shapeDTW warp preset")
    parser.add_argument("--extra_tag", type=str, default="", help="Anything extra")

    # TimeXer
    parser.add_argument("--patch_len", type=int, default=16, help="patch length")

    # GCN
    parser.add_argument("--node_dim", type=int, default=10, help="node embed dim")
    parser.add_argument("--gcn_depth", type=int, default=2, help="graph depth")
    parser.add_argument("--gcn_dropout", type=float, default=0.3, help="dropout")
    parser.add_argument("--propalpha", type=float, default=0.3, help="propalpha")
    parser.add_argument("--conv_channel", type=int, default=32, help="conv channels")
    parser.add_argument("--skip_channel", type=int, default=32, help="skip channels")

    parser.add_argument(
        "--individual",
        action="store_true",
        default=False,
        help="DLinear: a linear layer for each variate individually",
    )

    # TimeFilter
    parser.add_argument("--alpha", type=float, default=0.1, help="KNN for Graph Construction")
    parser.add_argument("--top_p", type=float, default=0.5, help="Dynamic Routing in MoE")
    parser.add_argument(
        "--pos",
        type=int,
        choices=[0, 1],
        default=1,
        help="Positional Embedding flag. Set pos to 0 or 1",
    )

    # analog-only options
    parser.add_argument(
        "--analog_mode",
        type=str,
        default="digital",
        choices=["digital", "analog_inference", "analog_training", "hardware_aware_training"],
        help="Select analog workflow. digital = baseline; analog_inference = convert for eval only; analog_training = train/test with analog tiles; hardware_aware_training = analog training with analog optimizers and eval hooks.",
    )
    parser.add_argument(
        "--analog_preset",
        type=str,
        default="floating",
        choices=["floating", "standard_hw", "reram_es", "reram_sb", "pcm"],
        help="RPU preset for analog tiles. See aihwkit.simulator.presets for details.",
    )
    parser.add_argument(
        "--analog_config_class",
        type=str,
        default="",
        help="Optional dotted path to a custom RPU config class (overrides preset). Example: aihwkit.simulator.presets.configs.ReRamESPreset",
    )
    parser.add_argument(
        "--analog_use_mapping",
        action="store_true",
        default=False,
        help="Use tile mapping (convert_to_analog_mapped) to split large tensors across multiple arrays.",
    )
    parser.add_argument(
        "--analog_exclude",
        type=str,
        nargs="*",
        default=[],
        help="List of module name patterns (exact dotted names) to skip during conversion.",
    )
    parser.add_argument(
        "--analog_tile_module",
        type=str,
        default="",
        help="Optional dotted path to a custom TileModule class.",
    )
    parser.add_argument(
        "--analog_optimizer",
        type=str,
        default="adam",
        choices=["adam", "sgd"],
        help="Analog-aware optimizer when analog training is enabled.",
    )
    parser.add_argument(
        "--analog_program_weights",
        action="store_true",
        default=False,
        help="Program analog weights before evaluation/Test (calls program_analog_weights).",
    )
    parser.add_argument(
        "--analog_drift_time",
        type=float,
        default=0.0,
        help="Seconds used for drift_analog_weights before evaluation. Ignored if <= 0.",
    )
    parser.add_argument(
        "--analog_verbose",
        action="store_true",
        default=False,
        help="Print conversion summary per layer during analog wrapping.",
    )

    return parser


# --------------------------------------------------------------------------- #
# aihwkit integration helpers
# --------------------------------------------------------------------------- #


def _maybe_add_aihwkit_path() -> None:
    """Ensure the local aihwkit sources are importable without pip install."""

    candidate_paths = [
        os.environ.get("AIHWKIT_SRC", ""),
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "aihwkit", "src")),
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "aihwkit", "src")),
        "/root/aihwkit/src",
    ]
    for path in candidate_paths:
        if not path:
            continue
        if os.path.isdir(path) and path not in sys.path:
            sys.path.insert(0, path)


def _resolve_dotted_class(path: str) -> Callable:
    module_name, class_name = path.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, class_name)


def _flatten_excludes(raw_entries: Sequence[str]) -> List[str]:
    cleaned: List[str] = []
    for entry in raw_entries:
        if not entry:
            continue
        parts = [p.strip() for p in entry.split(",") if p.strip()]
        cleaned.extend(parts)
    return cleaned


@dataclass
class AnalogSummary:
    total_layers: int
    analog_layers: int
    rpu_config_name: str


class AnalogRRAMHandler:
    """Encapsulate all aihwkit-specific wiring for conversion + execution."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.enabled = args.analog_mode != "digital"
        self.rpu_config = None
        self.convert_fn: Optional[Callable] = None
        self.tile_class = None
        self.exclude_modules: List[str] = []
        self.AnalogLayerBase = None
        self.AnalogSGD = None
        self.AnalogAdam = None

        if self.enabled:
            _maybe_add_aihwkit_path()
            self._import_aihwkit_modules()
            self._prepare_conversion()

    def _import_aihwkit_modules(self) -> None:
        try:
            import aihwkit  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "aihwkit is required for analog execution. Install it or set AIHWKIT_SRC to the cloned repo."
            ) from exc

        from aihwkit.nn.conversion import convert_to_analog, convert_to_analog_mapped
        from aihwkit.nn.modules.base import AnalogLayerBase
        from aihwkit.optim import AnalogAdam, AnalogSGD
        from aihwkit.simulator.presets.configs import PCMPreset, ReRamESPreset, ReRamSBPreset
        from aihwkit.simulator.presets.inference import FloatingPointPreset, StandardHWATrainingPreset

        self.convert_impl = convert_to_analog
        self.convert_mapped_impl = convert_to_analog_mapped
        self.AnalogLayerBase = AnalogLayerBase
        self.AnalogAdam = AnalogAdam
        self.AnalogSGD = AnalogSGD

        self.preset_factory = {
            "floating": FloatingPointPreset,
            "standard_hw": StandardHWATrainingPreset,
            "reram_es": ReRamESPreset,
            "reram_sb": ReRamSBPreset,
            "pcm": PCMPreset,
        }

    def _prepare_conversion(self) -> None:
        args = self.args
        if args.analog_config_class:
            config_cls = _resolve_dotted_class(args.analog_config_class)
            self.rpu_config = config_cls()
        else:
            factory = self.preset_factory.get(args.analog_preset)
            if factory is None:
                raise ValueError(f"Unsupported analog preset: {args.analog_preset}")
            self.rpu_config = factory()

        self.convert_fn = self.convert_mapped_impl if args.analog_use_mapping else self.convert_impl
        self.tile_class = _resolve_dotted_class(args.analog_tile_module) if args.analog_tile_module else None
        self.exclude_modules = _flatten_excludes(args.analog_exclude)

    def attach(self, exp_obj) -> None:
        """Wire analog utilities into the experiment."""

        if not self.enabled or not self.convert_fn:
            return

        self._patch_test(exp_obj)

        if self.args.analog_mode == "analog_inference":
            # Keep digital weights for training; convert lazily before evaluation.
            return

        self._convert_inplace(exp_obj)
        self._patch_optimizer(exp_obj)

    def _convert_inplace(self, exp_obj) -> None:
        converted = self.convert_fn(
            exp_obj.model,
            self.rpu_config,
            tile_module_class=self.tile_class,
            exclude_modules=self.exclude_modules,
            inplace=True,
            verbose=self.args.analog_verbose,
        )
        exp_obj.model = converted.to(exp_obj.device)
        self._report_conversion(exp_obj.model)

    def _summarize(self, model) -> AnalogSummary:
        analog_layers = sum(1 for module in model.modules() if isinstance(module, self.AnalogLayerBase))
        total_layers = sum(1 for _ in model.modules())
        return AnalogSummary(
            total_layers=total_layers,
            analog_layers=analog_layers,
            rpu_config_name=self.rpu_config.__class__.__name__,
        )

    def _report_conversion(self, model) -> None:
        summary = self._summarize(model)
        print(
            f"[AnalogRRAM] Converted {summary.analog_layers}/{summary.total_layers} layers using {summary.rpu_config_name}."
        )
        if summary.analog_layers == 0:
            print("[AnalogRRAM] Warning: No layers were converted. Check your exclude list or model definition.")

    def _patch_optimizer(self, exp_obj) -> None:
        if self.args.analog_mode not in {"analog_training", "hardware_aware_training"}:
            return

        analog_opt_cls = self.AnalogAdam if self.args.analog_optimizer == "adam" else self.AnalogSGD

        def analog_optimizer(_self) -> torch.optim.Optimizer:
            optimizer = analog_opt_cls(_self.model.parameters(), lr=self.args.learning_rate)
            if hasattr(optimizer, "regroup_param_groups"):
                optimizer.regroup_param_groups()
            return optimizer

        exp_obj._select_optimizer = MethodType(analog_optimizer, exp_obj)  # type: ignore[attr-defined]

    def _patch_test(self, exp_obj) -> None:
        if self.args.analog_mode not in {"analog_inference", "analog_training", "hardware_aware_training"}:
            return

        original_test = exp_obj.test

        def wrapped_test(self_obj, setting: str, test: int = 0):
            self._prepare_for_evaluation(self_obj)
            return original_test(setting, test)

        exp_obj.test = MethodType(wrapped_test, exp_obj)

    def _prepare_for_evaluation(self, exp_obj) -> None:
        model = exp_obj.model

        if self.args.analog_mode == "analog_inference" and not isinstance(model, self.AnalogLayerBase):
            self._convert_inplace(exp_obj)
            model = exp_obj.model

        if not isinstance(model, self.AnalogLayerBase) and not any(
            isinstance(mod, self.AnalogLayerBase) for mod in model.modules()
        ):
            return

        model.eval()
        if self.args.analog_program_weights:
            model.program_analog_weights()
        if self.args.analog_drift_time > 0:
            model.drift_analog_weights(self.args.analog_drift_time)


# --------------------------------------------------------------------------- #
# Experiment execution
# --------------------------------------------------------------------------- #


def acquire_device(args: argparse.Namespace) -> torch.device:
    if args.use_gpu and args.gpu_type == "cuda":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu) if not args.use_multi_gpu else args.devices
        device = torch.device(f"cuda:{args.gpu}")
        print(f"Using GPU: cuda:{args.gpu}")
    elif args.use_gpu and args.gpu_type == "mps":
        device = torch.device("mps")
        print("Using GPU: mps")
    else:
        device = torch.device("cpu")
        print("Using CPU")
    return device


def select_exp_class(task_name: str):
    if task_name == "long_term_forecast":
        return Exp_Long_Term_Forecast
    if task_name == "short_term_forecast":
        return Exp_Short_Term_Forecast
    if task_name == "imputation":
        return Exp_Imputation
    if task_name == "anomaly_detection":
        return Exp_Anomaly_Detection
    if task_name == "classification":
        return Exp_Classification
    return Exp_Long_Term_Forecast


def format_setting(args: argparse.Namespace, itr_idx: int) -> str:
    return "{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_expand{}_dc{}_fc{}_eb{}_dt{}_{}_{}".format(
        args.task_name,
        args.model_id,
        args.model,
        args.data,
        args.features,
        args.seq_len,
        args.label_len,
        args.pred_len,
        args.d_model,
        args.n_heads,
        args.e_layers,
        args.d_layers,
        args.d_ff,
        args.expand,
        args.d_conv,
        args.factor,
        args.embed,
        args.distil,
        args.des,
        itr_idx,
    )


def maybe_clear_cache(args: argparse.Namespace) -> None:
    if args.gpu_type == "mps":
        torch.backends.mps.empty_cache()
    elif args.gpu_type == "cuda":
        torch.cuda.empty_cache()


def main():
    parser = build_parser()
    args = parser.parse_args()

    fix_seed = 2021
    random.seed(fix_seed)
    torch.manual_seed(fix_seed)
    np.random.seed(fix_seed)

    args.device = acquire_device(args)

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(" ", "")
        args.device_ids = [int(id_) for id_ in args.devices.split(",")]
        args.gpu = args.device_ids[0]

    print("Args in experiment:")
    print_args(args)

    analog_handler = AnalogRRAMHandler(args)
    ExpClass = select_exp_class(args.task_name)

    if args.is_training:
        for ii in range(args.itr):
            exp = ExpClass(args)
            analog_handler.attach(exp)
            setting = format_setting(args, ii)
            print(f">>>>>>>start training : {setting}>>>>>>>>>>>>>>>>>>>>>>>>>>")
            exp.train(setting)

            print(f">>>>>>>testing : {setting}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
            exp.test(setting)
            maybe_clear_cache(args)
    else:
        exp = ExpClass(args)
        analog_handler.attach(exp)
        ii = 0
        setting = format_setting(args, ii)
        print(f">>>>>>>testing : {setting}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
        exp.test(setting, test=1)
        maybe_clear_cache(args)


if __name__ == "__main__":
    main()

