import unittest

import torch
from omegaconf import OmegaConf
from torch.distributions import Categorical

from src.smart.utils.rollout import (
    cal_polygon_contour,
    sample_next_token_traj,
    transform_to_global,
)


class RolloutSamplingRegressionTest(unittest.TestCase):
    def _inputs(self):
        logits = torch.tensor(
            [[0.2, 1.4, -0.3, 0.8], [1.1, -0.2, 0.4, 0.0]], dtype=torch.float32
        )
        token_traj = torch.arange(2 * 4 * 4 * 2, dtype=torch.float32).reshape(
            2, 4, 4, 2
        ) / 10.0
        token_traj_all = torch.arange(2 * 4 * 6 * 4 * 2, dtype=torch.float32).reshape(
            2, 4, 6, 4, 2
        )
        return {
            "token_traj": token_traj,
            "token_traj_all": token_traj_all,
            "next_token_logits": logits,
            "pos_now": torch.tensor([[1.0, 2.0], [-1.0, 0.5]]),
            "head_now": torch.tensor([0.1, -0.2]),
            "pos_next_gt": torch.tensor([[2.0, 2.5], [-0.5, 1.0]]),
            "head_next_gt": torch.tensor([0.2, -0.1]),
            "valid_next_gt": torch.tensor([True, False]),
            "token_agent_shape": torch.tensor([[4.0, 2.0], [0.8, 0.6]]),
        }

    def _legacy_reference(self, sampling_scheme, inputs):
        next_token_logits = inputs["next_token_logits"].detach()
        token_traj = inputs["token_traj"]
        range_a = torch.arange(next_token_logits.shape[0])
        if sampling_scheme.criterium in (
            "topk_prob",
            "topk_prob_sampled_with_dist",
        ):
            topk_logits, topk_indices = torch.topk(
                next_token_logits, sampling_scheme.num_k, dim=-1, sorted=False
            )
            if sampling_scheme.criterium == "topk_prob_sampled_with_dist":
                gt_contour = cal_polygon_contour(
                    inputs["pos_next_gt"],
                    inputs["head_next_gt"],
                    inputs["token_agent_shape"],
                ).unsqueeze(1)
                token_world_sample = token_traj[range_a.unsqueeze(1), topk_indices]
                token_world_sample = transform_to_global(
                    pos_local=token_world_sample.flatten(1, 2),
                    head_local=None,
                    pos_now=inputs["pos_now"],
                    head_now=inputs["head_now"],
                )[0].view(*token_world_sample.shape)
                distance = torch.norm(
                    token_world_sample - gt_contour, dim=-1
                ).mean(-1)
                valid = inputs["valid_next_gt"].unsqueeze(1)
                topk_logits = topk_logits.masked_fill(valid, 0.0) - distance.masked_fill(
                    ~valid, 0.0
                )
        else:
            gt_contour = cal_polygon_contour(
                inputs["pos_next_gt"],
                inputs["head_next_gt"],
                inputs["token_agent_shape"],
            ).unsqueeze(1)
            token_world_sample = transform_to_global(
                pos_local=token_traj.flatten(1, 2),
                head_local=None,
                pos_now=inputs["pos_now"],
                head_now=inputs["head_now"],
            )[0].view(*token_traj.shape)
            invalid = ~inputs["valid_next_gt"]
            distance = torch.norm(token_world_sample - gt_contour, dim=-1).mean(-1)
            selection_logits = -distance.masked_fill(invalid.unsqueeze(1), 0.0)
            selection_logits[invalid] = next_token_logits[invalid]
            _, topk_indices = torch.topk(
                selection_logits, sampling_scheme.num_k, dim=-1, sorted=False
            )
            topk_logits = next_token_logits[range_a.unsqueeze(1), topk_indices]

        sampled_topk = Categorical(logits=topk_logits / sampling_scheme.temp).sample()
        indices = topk_indices.gather(1, sampled_topk.unsqueeze(-1)).squeeze(-1)
        trajectories = inputs["token_traj_all"][range_a, indices]
        return indices, trajectories

    def test_all_original_sampling_criteria_are_unchanged(self):
        inputs = self._inputs()
        criteria = (
            "topk_prob",
            "topk_prob_sampled_with_dist",
            "topk_dist_sampled_with_prob",
        )

        for criterion in criteria:
            with self.subTest(criterion=criterion):
                scheme = OmegaConf.create(
                    {"criterium": criterion, "num_k": 3, "temp": 0.7}
                )

                torch.manual_seed(91)
                actual_indices, actual_trajectories = sample_next_token_traj(
                    sampling_scheme=scheme, **inputs
                )

                torch.manual_seed(91)
                expected_indices, expected_trajectories = self._legacy_reference(
                    scheme, inputs
                )

                torch.testing.assert_close(actual_indices, expected_indices)
                torch.testing.assert_close(actual_trajectories, expected_trajectories)


if __name__ == "__main__":
    unittest.main()
