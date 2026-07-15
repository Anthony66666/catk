# Not a contribution
# Changes made by NVIDIA CORPORATION & AFFILIATES enabling <CAT-K> or otherwise documented as
# NVIDIA-proprietary are not a contribution and subject to the following terms and conditions:
# SPDX-FileCopyrightText: Copyright (c) <year> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

import math
import time
from pathlib import Path

import hydra
import torch
from lightning import LightningModule
from torch.optim.lr_scheduler import LambdaLR

from src.smart.metrics import (
    CrossEntropy,
    TokenCls,
    WOSACMetrics,
    WOSACSubmission,
    minADE,
)
from src.smart.modules.smart_decoder import SMARTDecoder
from src.smart.tokens.token_processor import TokenProcessor
from src.smart.utils.finetune import set_model_for_finetuning
from src.utils.vis_waymo import VisWaymo
from src.utils.wosac_utils import get_scenario_id_int_tensor, get_scenario_rollouts


class SMART(LightningModule):

    def __init__(self, model_config) -> None:
        super(SMART, self).__init__()
        self.save_hyperparameters()
        self.lr = model_config.lr
        self.lr_warmup_steps = model_config.lr_warmup_steps
        self.lr_total_steps = model_config.lr_total_steps
        self.lr_min_ratio = model_config.lr_min_ratio
        self.num_historical_steps = model_config.decoder.num_historical_steps
        self.log_epoch = -1
        self.val_open_loop = model_config.val_open_loop
        self.val_closed_loop = model_config.val_closed_loop
        self.token_processor = TokenProcessor(**model_config.token_processor)

        self.encoder = SMARTDecoder(
            **model_config.decoder, n_token_agent=self.token_processor.n_token_agent
        )
        set_model_for_finetuning(self.encoder, model_config.finetune)
        self.scene_copula_adapter_only = self.encoder.scene_copula_adapter_only
        self.encoder.configure_scene_copula_training()

        self.minADE = minADE()
        self.TokenCls = TokenCls(max_guesses=5)
        self.wosac_metrics = WOSACMetrics("val_closed")
        self.wosac_submission = WOSACSubmission(**model_config.wosac_submission)
        self.training_loss = CrossEntropy(**model_config.training_loss)

        self.n_rollout_closed_val = model_config.n_rollout_closed_val
        self.n_vis_batch = model_config.n_vis_batch
        self.n_vis_scenario = model_config.n_vis_scenario
        self.n_vis_rollout = model_config.n_vis_rollout
        self.n_batch_wosac_metric = model_config.n_batch_wosac_metric

        self.video_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
        self.video_dir = Path(self.video_dir) / "videos"

        self.training_rollout_sampling = model_config.training_rollout_sampling
        self.validation_rollout_sampling = model_config.validation_rollout_sampling
        self.scene_copula_enabled = self.encoder.agent_encoder.scene_copula is not None
        self._initialize_scene_copula_validation_buffers()
        backbone_checkpoint_path = model_config.get("backbone_checkpoint_path")
        self._initialize_scene_copula_backbone(backbone_checkpoint_path)

    def _initialize_scene_copula_validation_buffers(self) -> None:
        self.register_buffer(
            "_scene_copula_val_open_sum",
            torch.zeros(7, dtype=torch.float64),
            persistent=False,
        )
        self.register_buffer(
            "_scene_copula_val_open_max",
            torch.zeros((), dtype=torch.float64),
            persistent=False,
        )
        self.register_buffer(
            "_scene_copula_val_closed_sum",
            torch.zeros(6, dtype=torch.float64),
            persistent=False,
        )
        self.register_buffer(
            "_scene_copula_val_closed_max",
            torch.zeros((), dtype=torch.float64),
            persistent=False,
        )

    def _accumulate_scene_copula_open(self, pred) -> None:
        pair_count = pred["scene_copula_pair_count"]
        values = torch.stack(
            (
                pred["scene_copula_loss_sum"].detach(),
                pred["scene_copula_independent_nll_sum"].detach(),
                pair_count.detach(),
                pred["scene_copula_topk_label_count"].detach(),
                pred["scene_copula_valid_label_count"].detach(),
                pred["scene_copula_fallback_count"].detach(),
                pair_count.detach(),
            )
        ).to(self._scene_copula_val_open_sum)
        self._scene_copula_val_open_sum.add_(values)
        self._scene_copula_val_open_max.copy_(
            torch.maximum(
                self._scene_copula_val_open_max,
                pred["scene_copula_max_marginal_error"]
                .detach()
                .to(self._scene_copula_val_open_max),
            )
        )

    def _accumulate_scene_copula_closed(self, pred, latency_ms: float) -> None:
        values = torch.stack(
            (
                pred["scene_copula_tail_sample_count"].detach(),
                pred["scene_copula_valid_sample_count"].detach(),
                pred["scene_copula_fallback_count"].detach(),
                pred["scene_copula_edge_count"].detach(),
                self._scene_copula_val_closed_sum.new_tensor(latency_ms),
                self._scene_copula_val_closed_sum.new_ones(()),
            )
        ).to(self._scene_copula_val_closed_sum)
        self._scene_copula_val_closed_sum.add_(values)
        self._scene_copula_val_closed_max.copy_(
            torch.maximum(
                self._scene_copula_val_closed_max,
                pred["scene_copula_max_marginal_error"]
                .detach()
                .to(self._scene_copula_val_closed_max),
            )
        )

    @staticmethod
    def _run_timed_rollout(rollout, device):
        if device.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            result = rollout()
            end.record()
            end.synchronize()
            return result, start.elapsed_time(end)
        start = time.perf_counter()
        result = rollout()
        return result, (time.perf_counter() - start) * 1000.0

    def _scene_copula_rollout_enabled(self) -> bool:
        return self.scene_copula_enabled and (
            self.validation_rollout_sampling.criterium == "scene_copula"
        )

    @staticmethod
    def _distributed_validation_reduce(value, op):
        reduced = value.detach().clone()
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(reduced, op=op)
        return reduced

    def _finalize_scene_copula_validation_metrics(self):
        open_sum = self._distributed_validation_reduce(
            self._scene_copula_val_open_sum, torch.distributed.ReduceOp.SUM
        )
        open_max = self._distributed_validation_reduce(
            self._scene_copula_val_open_max, torch.distributed.ReduceOp.MAX
        )
        closed_sum = self._distributed_validation_reduce(
            self._scene_copula_val_closed_sum, torch.distributed.ReduceOp.SUM
        )
        closed_max = self._distributed_validation_reduce(
            self._scene_copula_val_closed_max, torch.distributed.ReduceOp.MAX
        )
        self._scene_copula_val_open_sum.zero_()
        self._scene_copula_val_open_max.zero_()
        self._scene_copula_val_closed_sum.zero_()
        self._scene_copula_val_closed_max.zero_()

        copula_sum, independent_sum, pair_count = open_sum[:3]
        topk_count, valid_label_count, open_fallback_count, open_edge_count = (
            open_sum[3:]
        )
        pair_denominator = pair_count.clamp_min(1.0)
        label_denominator = valid_label_count.clamp_min(1.0)
        open_edge_denominator = open_edge_count.clamp_min(1.0)
        copula_pair_nll = copula_sum / pair_denominator
        independent_pair_nll = independent_sum / pair_denominator

        tail_sample_count, valid_sample_count, closed_fallback_count = closed_sum[:3]
        closed_edge_count, latency_sum, rollout_count = closed_sum[3:]
        valid_sample_denominator = valid_sample_count.clamp_min(1.0)
        closed_edge_denominator = closed_edge_count.clamp_min(1.0)
        rollout_denominator = rollout_count.clamp_min(1.0)
        return {
            "val_open/scene_copula_pair_nll": copula_pair_nll,
            "val_open/scene_copula_independent_pair_nll": independent_pair_nll,
            "val_open/scene_copula_pair_nll_gain": independent_pair_nll
            - copula_pair_nll,
            "val_open/scene_copula_pair_count": pair_count,
            "val_open/scene_copula_topk_coverage": topk_count
            / label_denominator,
            "val_open/scene_copula_tail_label_rate": (
                valid_label_count - topk_count
            )
            / label_denominator,
            "val_open/scene_copula_fallback_count": open_fallback_count,
            "val_open/scene_copula_fallback_rate": open_fallback_count
            / open_edge_denominator,
            "val_open/scene_copula_edge_count": open_edge_count,
            "val_open/scene_copula_max_marginal_error": open_max,
            "val_closed/scene_copula_tail_sample_count": tail_sample_count,
            "val_closed/scene_copula_valid_sample_count": valid_sample_count,
            "val_closed/scene_copula_tail_sample_rate": tail_sample_count
            / valid_sample_denominator,
            "val_closed/scene_copula_fallback_count": closed_fallback_count,
            "val_closed/scene_copula_fallback_rate": closed_fallback_count
            / closed_edge_denominator,
            "val_closed/scene_copula_edge_count": closed_edge_count,
            "val_closed/scene_copula_max_marginal_error": closed_max,
            "val_closed/rollout_latency_ms": latency_sum / rollout_denominator,
        }

    def _initialize_scene_copula_backbone(self, checkpoint_path) -> None:
        if self.scene_copula_adapter_only:
            if checkpoint_path is None:
                raise ValueError(
                    "adapter-only SceneCopula training requires backbone_checkpoint_path"
                )
            self._load_frozen_backbone(Path(checkpoint_path))
        elif checkpoint_path is not None:
            raise ValueError(
                "backbone_checkpoint_path is only valid for adapter-only SceneCopula training"
            )

    def on_before_batch_transfer(self, data, dataloader_idx):
        if self.scene_copula_enabled:
            agent_ptr = data["agent"].ptr
            max_agents = int((agent_ptr[1:] - agent_ptr[:-1]).max())
            data["agent"]["max_agents_per_scene"] = max_agents
        return data

    def _load_frozen_backbone(self, checkpoint_path: Path) -> None:
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        checkpoint_state = checkpoint.get("state_dict", checkpoint)
        adapter_prefix = "encoder.agent_encoder.scene_copula."
        if any(key.startswith(adapter_prefix) for key in checkpoint_state):
            raise RuntimeError(
                "frozen backbone checkpoint must not contain SceneCopula state"
            )
        incompatible = self.load_state_dict(checkpoint_state, strict=False)
        missing_backbone = [
            key
            for key in incompatible.missing_keys
            if not key.startswith(adapter_prefix)
        ]
        if missing_backbone or incompatible.unexpected_keys:
            raise RuntimeError(
                "frozen backbone checkpoint is incompatible: "
                f"missing={missing_backbone}, unexpected={incompatible.unexpected_keys}"
            )

    def training_step(self, data, batch_idx):
        tokenized_map, tokenized_agent = self.token_processor(data)
        if self.scene_copula_adapter_only:
            pred = self.encoder(tokenized_map, tokenized_agent)
        elif self.training_rollout_sampling.num_k <= 0:
            pred = self.encoder(tokenized_map, tokenized_agent)
        else:
            pred = self.encoder.inference(
                tokenized_map,
                tokenized_agent,
                sampling_scheme=self.training_rollout_sampling,
            )

        if self.scene_copula_adapter_only:
            loss, global_pair_count = self._global_pair_mean(
                pred["scene_copula_loss_sum"], pred["scene_copula_pair_count"]
            )
            self.log(
                "train/scene_copula_pair_count",
                global_pair_count,
                on_step=True,
                batch_size=1,
            )
            self.log(
                "train/scene_copula_topk_coverage",
                pred["scene_copula_topk_coverage"],
                on_step=True,
                batch_size=1,
            )
            self.log(
                "train/scene_copula_fallback_count",
                pred["scene_copula_fallback_count"],
                on_step=True,
                batch_size=1,
            )
        else:
            loss = self.training_loss(
                **pred,
                token_agent_shape=tokenized_agent["token_agent_shape"],  # [n_agent, 2]
                token_traj=tokenized_agent["token_traj"],  # [n_agent, n_token, 4, 2]
                train_mask=data["agent"]["train_mask"],  # [n_agent]
                current_epoch=self.current_epoch,
            )
        self.log("train/loss", loss, on_step=True, batch_size=1)

        return loss

    def _global_pair_mean(self, loss_sum, pair_count):
        global_pair_count = pair_count.detach().clone()
        global_loss_sum = loss_sum.detach().clone()
        world_size = 1
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            world_size = torch.distributed.get_world_size()
            torch.distributed.all_reduce(
                global_pair_count, op=torch.distributed.ReduceOp.SUM
            )
            torch.distributed.all_reduce(
                global_loss_sum, op=torch.distributed.ReduceOp.SUM
            )
        denominator = global_pair_count.clamp_min(1).to(loss_sum.dtype)
        gradient_surrogate = loss_sum * world_size / denominator
        global_mean = global_loss_sum / denominator
        loss = gradient_surrogate + (global_mean - gradient_surrogate.detach())
        return loss, global_pair_count

    def validation_step(self, data, batch_idx):
        tokenized_map, tokenized_agent = self.token_processor(data)

        # ! open-loop vlidation
        if self.val_open_loop:
            pred = self.encoder(tokenized_map, tokenized_agent)
            if "scene_copula_loss_sum" in pred:
                self._accumulate_scene_copula_open(pred)
            loss = self.training_loss(
                **pred,
                token_agent_shape=tokenized_agent["token_agent_shape"],  # [n_agent, 2]
                token_traj=tokenized_agent["token_traj"],  # [n_agent, n_token, 4, 2]
            )

            self.TokenCls.update(
                # action that goes from [(10->15), ..., (85->90)]
                pred=pred["next_token_logits"],  # [n_agent, 16, n_token]
                pred_valid=pred["next_token_valid"],  # [n_agent, 16]
                target=tokenized_agent["gt_idx"][:, 2:],
                target_valid=tokenized_agent["valid_mask"][:, 2:],
            )
            self.log(
                "val_open/acc",
                self.TokenCls,
                on_epoch=True,
                sync_dist=True,
                batch_size=1,
            )
            self.log("val_open/loss", loss, on_epoch=True, sync_dist=True, batch_size=1)

        # ! closed-loop vlidation
        if self.val_closed_loop:
            pred_traj, pred_z, pred_head = [], [], []
            for _ in range(self.n_rollout_closed_val):
                if self._scene_copula_rollout_enabled():
                    pred, rollout_latency_ms = self._run_timed_rollout(
                        lambda: self.encoder.inference(
                            tokenized_map,
                            tokenized_agent,
                            self.validation_rollout_sampling,
                        ),
                        tokenized_agent["batch"].device,
                    )
                    self._accumulate_scene_copula_closed(
                        pred, rollout_latency_ms
                    )
                else:
                    pred = self.encoder.inference(
                        tokenized_map,
                        tokenized_agent,
                        self.validation_rollout_sampling,
                    )
                pred_traj.append(pred["pred_traj_10hz"])
                pred_z.append(pred["pred_z_10hz"])
                pred_head.append(pred["pred_head_10hz"])

            pred_traj = torch.stack(pred_traj, dim=1)  # [n_ag, n_rollout, n_step, 2]
            pred_z = torch.stack(pred_z, dim=1)  # [n_ag, n_rollout, n_step]
            pred_head = torch.stack(pred_head, dim=1)  # [n_ag, n_rollout, n_step]

            # ! WOSAC
            scenario_rollouts = None
            if self.wosac_submission.is_active:  # ! save WOSAC submission
                self.wosac_submission.update(
                    scenario_id=data["scenario_id"],
                    agent_id=data["agent"]["id"],
                    agent_batch=data["agent"]["batch"],
                    pred_traj=pred_traj,
                    pred_z=pred_z,
                    pred_head=pred_head,
                    global_rank=self.global_rank,
                )
                _gpu_dict_sync = self.wosac_submission.compute()
                if self.global_rank == 0:
                    for k in _gpu_dict_sync.keys():  # single gpu fix
                        if type(_gpu_dict_sync[k]) is list:
                            _gpu_dict_sync[k] = _gpu_dict_sync[k][0]
                    scenario_rollouts = get_scenario_rollouts(**_gpu_dict_sync)
                    self.wosac_submission.aggregate_rollouts(scenario_rollouts)
                self.wosac_submission.reset()

            else:  # ! compute metrics, disable if save WOSAC submission
                self.minADE.update(
                    pred=pred_traj,
                    target=data["agent"]["position"][
                        :, self.num_historical_steps :, : pred_traj.shape[-1]
                    ],
                    target_valid=data["agent"]["valid_mask"][
                        :, self.num_historical_steps :
                    ],
                )

                # WOSAC metrics
                if batch_idx < self.n_batch_wosac_metric:
                    device = pred_traj.device
                    scenario_rollouts = get_scenario_rollouts(
                        scenario_id=get_scenario_id_int_tensor(
                            data["scenario_id"], device
                        ),
                        agent_id=data["agent"]["id"],
                        agent_batch=data["agent"]["batch"],
                        pred_traj=pred_traj,
                        pred_z=pred_z,
                        pred_head=pred_head,
                    )
                    self.wosac_metrics.update(data["tfrecord_path"], scenario_rollouts)

            # ! visualization
            if self.global_rank == 0 and batch_idx < self.n_vis_batch:
                if scenario_rollouts is not None:
                    for _i_sc in range(self.n_vis_scenario):
                        _vis = VisWaymo(
                            scenario_path=data["tfrecord_path"][_i_sc],
                            save_dir=self.video_dir
                            / f"batch_{batch_idx:02d}-scenario_{_i_sc:02d}",
                        )
                        _vis.save_video_scenario_rollout(
                            scenario_rollouts[_i_sc], self.n_vis_rollout
                        )
                        for _path in _vis.video_paths:
                            self.logger.log_video(
                                "/".join(_path.split("/")[-3:]), [_path]
                            )

    def on_validation_epoch_end(self):
        if self.scene_copula_enabled:
            scene_copula_metrics = (
                self._finalize_scene_copula_validation_metrics()
            )
            if not self.val_open_loop:
                scene_copula_metrics = {
                    key: value
                    for key, value in scene_copula_metrics.items()
                    if not key.startswith("val_open/")
                }
            if not self.val_closed_loop or not self._scene_copula_rollout_enabled():
                scene_copula_metrics = {
                    key: value
                    for key, value in scene_copula_metrics.items()
                    if not key.startswith("val_closed/")
                }
            self.log_dict(
                scene_copula_metrics,
                on_epoch=True,
                sync_dist=False,
                batch_size=1,
            )
        if self.val_closed_loop:
            if not self.wosac_submission.is_active:
                epoch_wosac_metrics = self.wosac_metrics.compute()
                epoch_wosac_metrics["val_closed/ADE"] = self.minADE.compute()
                if self.global_rank == 0:
                    epoch_wosac_metrics["epoch"] = (
                        self.log_epoch if self.log_epoch >= 0 else self.current_epoch
                    )
                    self.logger.log_metrics(epoch_wosac_metrics)

                self.wosac_metrics.reset()
                self.minADE.reset()

            if self.global_rank == 0:
                if self.wosac_submission.is_active:
                    self.wosac_submission.save_sub_file()

    def configure_optimizers(self):
        optimizer_parameters = self.parameters()
        if self.scene_copula_adapter_only:
            optimizer_parameters = (
                parameter
                for parameter in self.parameters()
                if parameter.requires_grad
            )
        optimizer = torch.optim.AdamW(optimizer_parameters, lr=self.lr)

        def lr_lambda(current_step):
            current_step = self.current_epoch + 1
            if current_step < self.lr_warmup_steps:
                return (
                    self.lr_min_ratio
                    + (1 - self.lr_min_ratio) * current_step / self.lr_warmup_steps
                )
            return self.lr_min_ratio + 0.5 * (1 - self.lr_min_ratio) * (
                1.0
                + math.cos(
                    math.pi
                    * min(
                        1.0,
                        (current_step - self.lr_warmup_steps)
                        / (self.lr_total_steps - self.lr_warmup_steps),
                    )
                )
            )

        lr_scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)
        return [optimizer], [lr_scheduler]

    def on_load_checkpoint(self, checkpoint) -> None:
        if not self.scene_copula_adapter_only:
            return
        prefix = "encoder.agent_encoder.scene_copula."
        checkpoint_state = checkpoint["state_dict"]
        checkpoint_adapter_keys = {
            key for key in checkpoint_state if key.startswith(prefix)
        }
        if checkpoint_adapter_keys:
            return
        raise RuntimeError(
            "adapter-only resume checkpoint contains no SceneCopula state; load the "
            "frozen baseline with model.model_config.backbone_checkpoint_path and "
            "leave ckpt_path=null"
        )

    def test_step(self, data, batch_idx):
        tokenized_map, tokenized_agent = self.token_processor(data)

        # ! only closed-loop vlidation
        pred_traj, pred_z, pred_head = [], [], []
        for _ in range(self.n_rollout_closed_val):
            pred = self.encoder.inference(
                tokenized_map, tokenized_agent, self.validation_rollout_sampling
            )
            pred_traj.append(pred["pred_traj_10hz"])
            pred_z.append(pred["pred_z_10hz"])
            pred_head.append(pred["pred_head_10hz"])

        pred_traj = torch.stack(pred_traj, dim=1)  # [n_ag, n_rollout, n_step, 2]
        pred_z = torch.stack(pred_z, dim=1)  # [n_ag, n_rollout, n_step]
        pred_head = torch.stack(pred_head, dim=1)  # [n_ag, n_rollout, n_step]

        # ! WOSAC submission save
        self.wosac_submission.update(
            scenario_id=data["scenario_id"],
            agent_id=data["agent"]["id"],
            agent_batch=data["agent"]["batch"],
            pred_traj=pred_traj,
            pred_z=pred_z,
            pred_head=pred_head,
            global_rank=self.global_rank,
        )
        _gpu_dict_sync = self.wosac_submission.compute()
        if self.global_rank == 0:
            for k in _gpu_dict_sync.keys():  # single gpu fix
                if type(_gpu_dict_sync[k]) is list:
                    _gpu_dict_sync[k] = _gpu_dict_sync[k][0]
            scenario_rollouts = get_scenario_rollouts(**_gpu_dict_sync)
            self.wosac_submission.aggregate_rollouts(scenario_rollouts)
        self.wosac_submission.reset()

    def on_test_epoch_end(self):
        if self.global_rank == 0:
            self.wosac_submission.save_sub_file()
