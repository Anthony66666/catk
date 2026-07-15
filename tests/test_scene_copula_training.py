import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.multiprocessing as mp
from lightning import LightningModule
from torch.nn.parallel import DistributedDataParallel

from src.smart.model.smart import SMART
from src.smart.modules.agent_decoder import SMARTAgentDecoder
from src.smart.modules.smart_decoder import SMARTDecoder


def _ddp_global_pair_mean_worker(rank, init_method, output_directory):
    torch.distributed.init_process_group(
        "gloo", init_method=init_method, rank=rank, world_size=2
    )
    try:
        linear = nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            linear.weight.fill_(1.0)
        model = DistributedDataParallel(linear)
        inputs = (
            torch.tensor([[1.0]])
            if rank == 0
            else torch.tensor([[3.0], [5.0], [7.0]])
        )
        local_loss_sum = model(inputs).sum()
        local_pair_count = torch.tensor(inputs.shape[0], dtype=torch.long)
        loss, global_pair_count = SMART._global_pair_mean(
            None, local_loss_sum, local_pair_count
        )
        loss.backward()
        torch.save(
            {
                "gradient": model.module.weight.grad.detach(),
                "global_pair_count": global_pair_count,
                "loss": loss.detach(),
            },
            Path(output_directory) / f"rank_{rank}.pt",
        )
    finally:
        torch.distributed.destroy_process_group()


class SceneCopulaTrainingModeTest(unittest.TestCase):
    def _decoder_shell(self):
        decoder = SMARTDecoder.__new__(SMARTDecoder)
        nn.Module.__init__(decoder)
        decoder.scene_copula_adapter_only = True
        decoder.map_encoder = nn.Sequential(nn.Linear(2, 2), nn.Dropout(0.5))
        decoder.agent_encoder = nn.Module()
        decoder.agent_encoder.backbone = nn.Sequential(nn.Linear(2, 2), nn.Dropout(0.5))
        decoder.agent_encoder.scene_copula = nn.Sequential(nn.Linear(2, 2), nn.Dropout(0.5))
        return decoder

    def test_adapter_only_mode_freezes_backbone_and_keeps_it_in_eval(self):
        decoder = self._decoder_shell()

        decoder.configure_scene_copula_training()
        decoder.train()

        adapter = decoder.agent_encoder.scene_copula
        adapter_parameter_ids = {id(parameter) for parameter in adapter.parameters()}
        self.assertTrue(all(parameter.requires_grad for parameter in adapter.parameters()))
        self.assertTrue(
            all(
                not parameter.requires_grad
                for parameter in decoder.parameters()
                if id(parameter) not in adapter_parameter_ids
            )
        )
        self.assertFalse(decoder.map_encoder.training)
        self.assertFalse(decoder.agent_encoder.backbone.training)
        self.assertTrue(adapter.training)

        decoder.eval()
        self.assertFalse(adapter.training)

    def test_optimizer_contains_only_trainable_adapter_parameters(self):
        model = SMART.__new__(SMART)
        LightningModule.__init__(model)
        model.encoder = self._decoder_shell()
        model.scene_copula_adapter_only = True
        model.encoder.configure_scene_copula_training()
        model.lr = 1.0e-3
        model.lr_warmup_steps = 0
        model.lr_total_steps = 10
        model.lr_min_ratio = 0.1

        optimizers, _ = model.configure_optimizers()

        optimized_ids = {
            id(parameter)
            for group in optimizers[0].param_groups
            for parameter in group["params"]
        }
        expected_ids = {
            id(parameter) for parameter in model.parameters() if parameter.requires_grad
        }
        self.assertEqual(optimized_ids, expected_ids)

    def test_legacy_optimizer_keeps_original_full_parameter_group(self):
        model = SMART.__new__(SMART)
        LightningModule.__init__(model)
        model.encoder = self._decoder_shell()
        model.scene_copula_adapter_only = False
        next(model.parameters()).requires_grad = False
        model.lr = 1.0e-3
        model.lr_warmup_steps = 0
        model.lr_total_steps = 10
        model.lr_min_ratio = 0.1

        optimizers, _ = model.configure_optimizers()

        optimized_ids = {
            id(parameter)
            for group in optimizers[0].param_groups
            for parameter in group["params"]
        }
        self.assertEqual(optimized_ids, {id(parameter) for parameter in model.parameters()})

    def test_global_pair_mean_uses_all_rank_pair_count(self):
        model = SMART.__new__(SMART)
        LightningModule.__init__(model)
        local_sum = torch.tensor(4.0, requires_grad=True)
        local_count = torch.tensor(1, dtype=torch.long)
        reduce_calls = 0

        def add_remote_values(value, op=None):
            nonlocal reduce_calls
            value.add_(3 if reduce_calls == 0 else 8.0)
            reduce_calls += 1

        with patch("torch.distributed.is_available", return_value=True), patch(
            "torch.distributed.is_initialized", return_value=True
        ), patch("torch.distributed.get_world_size", return_value=2), patch(
            "torch.distributed.all_reduce", side_effect=add_remote_values
        ):
            loss, global_count = model._global_pair_mean(local_sum, local_count)

        torch.testing.assert_close(loss, torch.tensor(3.0))
        torch.testing.assert_close(global_count, torch.tensor(4))
        loss.backward()
        torch.testing.assert_close(local_sum.grad, torch.tensor(0.5))

    def test_two_process_ddp_gradient_matches_global_pair_mean(self):
        with TemporaryDirectory() as directory:
            init_path = Path(directory) / "distributed_init"
            mp.spawn(
                _ddp_global_pair_mean_worker,
                args=(f"file://{init_path}", directory),
                nprocs=2,
                join=True,
            )
            results = [
                torch.load(
                    Path(directory) / f"rank_{rank}.pt",
                    map_location="cpu",
                    weights_only=True,
                )
                for rank in range(2)
            ]

        for result in results:
            torch.testing.assert_close(result["global_pair_count"], torch.tensor(4))
            torch.testing.assert_close(result["loss"], torch.tensor(4.0))
            torch.testing.assert_close(result["gradient"], torch.tensor([[4.0]]))

    def test_rollout_diagnostics_aggregate_exact_counts(self):
        stats = [
            {
                "tail_sample_count": torch.tensor(2),
                "valid_sample_count": torch.tensor(5),
                "fallback_count": torch.tensor(1),
                "edge_count": torch.tensor(3),
                "max_marginal_error": torch.tensor(1.0e-5),
            },
            {
                "tail_sample_count": torch.tensor(1),
                "valid_sample_count": torch.tensor(7),
                "fallback_count": torch.tensor(2),
                "edge_count": torch.tensor(4),
                "max_marginal_error": torch.tensor(3.0e-5),
            },
        ]

        output = SMARTAgentDecoder._aggregate_scene_copula_stats(stats)

        torch.testing.assert_close(output["scene_copula_tail_sample_count"], torch.tensor(3))
        torch.testing.assert_close(output["scene_copula_valid_sample_count"], torch.tensor(12))
        torch.testing.assert_close(output["scene_copula_fallback_count"], torch.tensor(3))
        torch.testing.assert_close(output["scene_copula_edge_count"], torch.tensor(7))
        torch.testing.assert_close(
            output["scene_copula_max_marginal_error"], torch.tensor(3.0e-5)
        )
        self.assertNotIn("scene_copula_tail_sample_rate", output)
        self.assertNotIn("scene_copula_latency_ms", output)

    def test_validation_accumulators_weight_metrics_and_reset(self):
        model = SMART.__new__(SMART)
        LightningModule.__init__(model)
        model._initialize_scene_copula_validation_buffers()
        model._accumulate_scene_copula_open(
            {
                "scene_copula_loss_sum": torch.tensor(4.0),
                "scene_copula_independent_nll_sum": torch.tensor(6.0),
                "scene_copula_pair_count": torch.tensor(2),
                "scene_copula_topk_label_count": torch.tensor(3),
                "scene_copula_valid_label_count": torch.tensor(4),
                "scene_copula_fallback_count": torch.tensor(1),
                "scene_copula_max_marginal_error": torch.tensor(0.1),
            }
        )
        model._accumulate_scene_copula_open(
            {
                "scene_copula_loss_sum": torch.tensor(9.0),
                "scene_copula_independent_nll_sum": torch.tensor(12.0),
                "scene_copula_pair_count": torch.tensor(3),
                "scene_copula_topk_label_count": torch.tensor(1),
                "scene_copula_valid_label_count": torch.tensor(2),
                "scene_copula_fallback_count": torch.tensor(2),
                "scene_copula_max_marginal_error": torch.tensor(0.2),
            }
        )
        model._accumulate_scene_copula_closed(
            {
                "scene_copula_tail_sample_count": torch.tensor(2),
                "scene_copula_valid_sample_count": torch.tensor(10),
                "scene_copula_fallback_count": torch.tensor(1),
                "scene_copula_edge_count": torch.tensor(4),
                "scene_copula_max_marginal_error": torch.tensor(0.3),
            },
            latency_ms=8.0,
        )
        model._accumulate_scene_copula_closed(
            {
                "scene_copula_tail_sample_count": torch.tensor(1),
                "scene_copula_valid_sample_count": torch.tensor(2),
                "scene_copula_fallback_count": torch.tensor(0),
                "scene_copula_edge_count": torch.tensor(1),
                "scene_copula_max_marginal_error": torch.tensor(0.1),
            },
            latency_ms=12.0,
        )

        metrics = model._finalize_scene_copula_validation_metrics()

        torch.testing.assert_close(
            metrics["val_open/scene_copula_pair_nll"], torch.tensor(2.6, dtype=torch.float64)
        )
        torch.testing.assert_close(
            metrics["val_open/scene_copula_independent_pair_nll"],
            torch.tensor(3.6, dtype=torch.float64),
        )
        torch.testing.assert_close(
            metrics["val_open/scene_copula_pair_nll_gain"],
            torch.tensor(1.0, dtype=torch.float64),
        )
        torch.testing.assert_close(
            metrics["val_open/scene_copula_topk_coverage"],
            torch.tensor(4.0 / 6.0, dtype=torch.float64),
        )
        torch.testing.assert_close(
            metrics["val_open/scene_copula_fallback_rate"],
            torch.tensor(3.0 / 5.0, dtype=torch.float64),
        )
        torch.testing.assert_close(
            metrics["val_closed/scene_copula_tail_sample_rate"],
            torch.tensor(3.0 / 12.0, dtype=torch.float64),
        )
        torch.testing.assert_close(
            metrics["val_closed/scene_copula_fallback_rate"],
            torch.tensor(1.0 / 5.0, dtype=torch.float64),
        )
        torch.testing.assert_close(
            metrics["val_closed/rollout_latency_ms"],
            torch.tensor(10.0, dtype=torch.float64),
        )
        torch.testing.assert_close(
            metrics["val_closed/scene_copula_max_marginal_error"],
            torch.tensor(0.3, dtype=torch.float64),
        )
        self.assertTrue(torch.equal(model._scene_copula_val_open_sum, torch.zeros(7, dtype=torch.float64)))
        self.assertTrue(torch.equal(model._scene_copula_val_closed_sum, torch.zeros(6, dtype=torch.float64)))
        self.assertEqual(float(model._scene_copula_val_open_max), 0.0)
        self.assertEqual(float(model._scene_copula_val_closed_max), 0.0)

    def test_cpu_rollout_timer_covers_complete_callable(self):
        with patch("src.smart.model.smart.time.perf_counter", side_effect=[1.0, 1.025]):
            result, latency_ms = SMART._run_timed_rollout(
                lambda: torch.tensor(7), torch.device("cpu")
            )

        torch.testing.assert_close(result, torch.tensor(7))
        self.assertAlmostEqual(latency_ms, 25.0)

    def test_scene_copula_rollout_metrics_require_scene_copula_criterium(self):
        model = SMART.__new__(SMART)
        LightningModule.__init__(model)
        model.scene_copula_enabled = True
        model.validation_rollout_sampling = SimpleNamespace(criterium="topk_prob")
        self.assertFalse(model._scene_copula_rollout_enabled())

        model.validation_rollout_sampling.criterium = "scene_copula"
        self.assertTrue(model._scene_copula_rollout_enabled())

    def test_batch_transfer_records_static_scene_capacity_before_cuda(self):
        class AgentStore(dict):
            ptr = torch.tensor([0, 3, 5, 9])

        model = SMART.__new__(SMART)
        LightningModule.__init__(model)
        model.scene_copula_enabled = True
        data = {"agent": AgentStore()}

        returned = model.on_before_batch_transfer(data, dataloader_idx=0)

        self.assertIs(returned, data)
        self.assertEqual(data["agent"]["max_agents_per_scene"], 4)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_rollout_timer_uses_events_for_complete_callable(self):
        device = torch.device("cuda")
        result, latency_ms = SMART._run_timed_rollout(
            lambda: torch.ones(1024, device=device).square(), device
        )

        self.assertEqual(result.device.type, "cuda")
        self.assertGreaterEqual(latency_ms, 0.0)

    def test_default_decoder_state_has_no_scene_copula_parameters(self):
        decoder = SMARTDecoder(
            hidden_dim=8,
            num_historical_steps=11,
            num_future_steps=80,
            pl2pl_radius=10.0,
            time_span=30,
            pl2a_radius=30.0,
            a2a_radius=60.0,
            num_freq_bands=4,
            num_map_layers=1,
            num_agent_layers=1,
            num_heads=1,
            head_dim=8,
            dropout=0.0,
            hist_drop_prob=0.0,
            n_token_agent=4,
        )

        self.assertIsNone(decoder.agent_encoder.scene_copula)
        self.assertFalse(
            any("scene_copula" in key for key in decoder.state_dict())
        )

    def test_baseline_checkpoint_loads_backbone_weights_without_touching_adapter(self):
        model = SMART.__new__(SMART)
        LightningModule.__init__(model)
        model.scene_copula_adapter_only = True
        model.encoder = self._decoder_shell()
        model.encoder.configure_scene_copula_training()
        adapter_before = {
            key: value.clone()
            for key, value in model.state_dict().items()
            if key.startswith("encoder.agent_encoder.scene_copula.")
        }
        baseline_state = {
            key: torch.full_like(value, 0.25)
            for key, value in model.state_dict().items()
            if not key.startswith("encoder.agent_encoder.scene_copula.")
        }

        with TemporaryDirectory() as directory:
            path = Path(directory) / "baseline.ckpt"
            torch.save({"state_dict": baseline_state}, path)
            model._load_frozen_backbone(path)

        for key, value in model.state_dict().items():
            if key in adapter_before:
                torch.testing.assert_close(value, adapter_before[key])
            else:
                torch.testing.assert_close(value, torch.full_like(value, 0.25))

    def test_adapter_only_training_requires_a_frozen_backbone_checkpoint(self):
        model = SMART.__new__(SMART)
        LightningModule.__init__(model)
        model.scene_copula_adapter_only = True

        with self.assertRaisesRegex(ValueError, "requires backbone_checkpoint_path"):
            model._initialize_scene_copula_backbone(None)

    def test_frozen_backbone_checkpoint_rejects_scene_copula_state(self):
        model = SMART.__new__(SMART)
        LightningModule.__init__(model)
        model.scene_copula_adapter_only = True
        model.encoder = self._decoder_shell()
        model.encoder.configure_scene_copula_training()
        checkpoint_state = {
            key: value.clone() for key, value in model.state_dict().items()
        }

        with TemporaryDirectory() as directory:
            path = Path(directory) / "adapter.ckpt"
            torch.save({"state_dict": checkpoint_state}, path)
            with self.assertRaisesRegex(RuntimeError, "must not contain SceneCopula"):
                model._load_frozen_backbone(path)

    def test_resume_checkpoint_without_adapter_keys_is_rejected(self):
        model = SMART.__new__(SMART)
        LightningModule.__init__(model)
        model.scene_copula_adapter_only = True
        model.encoder = self._decoder_shell()
        model.encoder.configure_scene_copula_training()
        checkpoint = {"state_dict": {"encoder.map_encoder.0.weight": torch.ones(2, 2)}}

        with self.assertRaisesRegex(RuntimeError, "backbone_checkpoint_path"):
            model.on_load_checkpoint(checkpoint)


if __name__ == "__main__":
    unittest.main()
