import copy
import unittest
from typing import List
from unittest.mock import patch

import torch

from src.smart.modules.scene_copula import (
    SceneCopulaAdapter,
    TopKTailDistribution,
    build_radius_edges,
    build_topk_tail_distribution,
    coupling_mutual_information,
    log_ipf,
    map_tokens_to_categories,
    maximum_spanning_forest,
    resolve_categories_to_tokens,
    sample_forest_categories,
    sample_topk_tail_independent,
)


class TopKTailTest(unittest.TestCase):
    def test_distribution_matches_full_softmax(self):
        logits = torch.tensor([[4.0, 2.0, 1.0, -1.0], [0.2, -0.4, 1.1, 0.0]])
        distribution = build_topk_tail_distribution(logits, num_k=2, temperature=0.7)
        full_probabilities = torch.softmax(logits / 0.7, dim=-1)

        topk_probabilities = full_probabilities.gather(1, distribution.topk_indices)
        tail_probabilities = 1.0 - topk_probabilities.sum(dim=-1, keepdim=True)
        expected = torch.cat((topk_probabilities, tail_probabilities), dim=-1)

        torch.testing.assert_close(distribution.log_marginals.exp(), expected)

    def test_temperature_scaling_rejects_nonfinite_scaled_logits(self):
        maximum = torch.finfo(torch.float32).max

        with self.assertRaisesRegex(ValueError, "temperature scaling"):
            build_topk_tail_distribution(
                torch.tensor([[maximum, maximum / 2, 0.0]]),
                num_k=1,
                temperature=0.1,
            )

    def test_target_mapping_uses_tail_for_non_topk_tokens(self):
        topk = torch.tensor([[4, 2], [0, 3], [1, 4]])
        targets = torch.tensor([2, 1, 4])

        categories, in_topk = map_tokens_to_categories(topk, targets)

        torch.testing.assert_close(categories, torch.tensor([1, 2, 1]))
        torch.testing.assert_close(in_topk, torch.tensor([True, False, True]))

    def test_empirical_sampling_preserves_every_full_vocabulary_probability(self):
        logits = torch.tensor([[2.0, 1.1, 0.4, -0.2, -1.0]])
        repeated_logits = logits.expand(30000, -1)
        generator = torch.Generator().manual_seed(17)

        tokens, categories, _ = sample_topk_tail_independent(
            repeated_logits, num_k=2, generator=generator
        )

        empirical = torch.bincount(tokens, minlength=logits.shape[-1]).float()
        empirical = empirical / empirical.sum()
        expected = torch.softmax(logits[0], dim=-1)
        torch.testing.assert_close(empirical, expected, atol=0.01, rtol=0.0)
        self.assertGreater(int((categories == 2).sum()), 0)


class IPFTest(unittest.TestCase):
    def test_runs_the_configured_fixed_iteration_count(self):
        marginal = torch.tensor([[0.5, 0.3, 0.2]])
        result = log_ipf(
            marginal.log(),
            marginal.log(),
            torch.zeros((1, 3, 3)),
            max_iterations=7,
            check_every=1,
        )

        self.assertEqual(result.iterations, 7)

    def test_zero_compatibility_recovers_product_and_has_finite_gradients(self):
        marginal_i = torch.tensor([[0.6, 0.3, 0.1]])
        marginal_j = torch.tensor([[0.2, 0.5, 0.3]])
        compatibility = torch.zeros((1, 3, 3), requires_grad=True)

        result = log_ipf(marginal_i.log(), marginal_j.log(), compatibility)
        expected = marginal_i.unsqueeze(-1) * marginal_j.unsqueeze(-2)

        torch.testing.assert_close(result.log_coupling.exp(), expected)
        loss = -result.log_coupling[0, 0, 1]
        loss.backward()
        self.assertTrue(torch.isfinite(compatibility.grad).all())

    def test_random_and_extreme_logits_preserve_both_marginals(self):
        generator = torch.Generator().manual_seed(7)
        logits_i = torch.randn((5, 4), generator=generator) * 12.0
        logits_j = torch.randn((5, 4), generator=generator) * 12.0
        compatibility = torch.randn((5, 4, 4), generator=generator) * 2.0
        log_i = torch.log_softmax(logits_i, dim=-1)
        log_j = torch.log_softmax(logits_j, dim=-1)

        result = log_ipf(log_i, log_j, compatibility)
        coupling = result.log_coupling.exp()

        torch.testing.assert_close(coupling.sum(dim=-1), log_i.exp(), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(coupling.sum(dim=-2), log_j.exp(), atol=1e-5, rtol=1e-5)

    def test_nonconverged_edges_fall_back_to_independence(self):
        log_i = torch.log(torch.tensor([[0.5, 0.3, 0.2]]))
        log_j = torch.log(torch.tensor([[0.1, 0.2, 0.7]]))
        compatibility = torch.tensor(
            [
                [
                    [20.0, -20.0, -20.0],
                    [-20.0, 20.0, -20.0],
                    [-20.0, -20.0, 20.0],
                ]
            ]
        )

        result = log_ipf(
            log_i,
            log_j,
            compatibility,
            tolerance=0.0,
            max_iterations=1,
            check_every=1,
            fallback_threshold=1.0,
        )

        self.assertTrue(result.fallback_mask.item())
        expected = log_i.unsqueeze(-1) + log_j.unsqueeze(-2)
        torch.testing.assert_close(result.log_coupling, expected)

    def test_compatibility_controls_positive_and_incompatible_dependence(self):
        log_marginal = torch.full((1, 2), -torch.log(torch.tensor(2.0)))
        positive = torch.tensor([[[3.0, -3.0], [-3.0, 3.0]]])
        incompatible = -positive

        positive_q = log_ipf(log_marginal, log_marginal, positive).log_coupling.exp()
        incompatible_q = log_ipf(log_marginal, log_marginal, incompatible).log_coupling.exp()

        self.assertGreater(float(positive_q.diagonal(dim1=-2, dim2=-1).sum()), 0.5)
        self.assertLess(float(incompatible_q.diagonal(dim1=-2, dim2=-1).sum()), 0.5)
        self.assertGreater(
            float(coupling_mutual_information(positive_q.log(), log_marginal, log_marginal)),
            0.0,
        )


class GraphAndAdapterTest(unittest.TestCase):
    def _adapter(self):
        return SceneCopulaAdapter(
            hidden_dim=4,
            num_k=2,
            compatibility_hidden_dim=8,
            interaction_radius=2.0,
            max_neighbors=4,
            pair_chunk_size=2,
            loss_edge_chunk_size=2,
        )

    def _inputs(self):
        return {
            "logits": torch.tensor(
                [[2.0, 1.0, 0.0, -1.0], [0.0, 2.0, 1.0, -1.0], [1.0, 0.0, 2.0, -1.0]]
            ),
            "hidden": torch.randn(3, 4),
            "positions": torch.tensor([[0.0, 0.0], [1.0, 0.0], [10.0, 0.0]]),
            "headings": torch.tensor([0.0, 0.1, -0.2]),
            "scene_batch": torch.tensor([0, 0, 1]),
            "valid": torch.tensor([True, True, True]),
            "agent_types": torch.tensor([0, 1, 2]),
            "vocabulary_embeddings": tuple(torch.randn(4, 4) for _ in range(3)),
        }

    def test_radius_edges_include_distinct_colocated_agents(self):
        edges = build_radius_edges(
            positions=torch.tensor([[0.0, 0.0], [0.0, 0.0]]),
            scene_batch=torch.tensor([0, 0]),
            valid=torch.tensor([True, True]),
            radius=1.0,
            max_neighbors=2,
        )

        torch.testing.assert_close(edges, torch.tensor([[0], [1]]))

    def test_radius_edges_are_mutual_knn_scene_isolated_and_degree_capped(self):
        positions = torch.tensor(
            [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [0.0, 0.0]]
        )
        edges = build_radius_edges(
            positions=positions,
            scene_batch=torch.tensor([0, 0, 0, 0, 1]),
            valid=torch.tensor([True, True, True, True, False]),
            radius=1.1,
            max_neighbors=1,
        )

        torch.testing.assert_close(edges, torch.tensor([[0], [1]]))
        degree = torch.bincount(edges.flatten(), minlength=positions.shape[0])
        self.assertLessEqual(int(degree.max()), 1)

    def test_static_radius_graph_avoids_dynamic_shape_operations(self):
        positions = torch.tensor(
            [[0.0, 0.0], [1.0, 0.0], [4.0, 0.0], [0.0, 0.0], [0.5, 0.0]]
        )
        scene_batch = torch.tensor([0, 0, 0, 1, 1])
        valid = torch.ones(5, dtype=torch.bool)

        with patch(
            "torch.unique",
            side_effect=AssertionError("dynamic unique is forbidden"),
        ), patch(
            "torch.nonzero",
            side_effect=AssertionError("dynamic nonzero is forbidden"),
        ):
            edge_index, edge_valid = build_radius_edges(
                positions,
                scene_batch,
                valid,
                radius=2.0,
                max_neighbors=2,
                batch_size=2,
                max_num_nodes=3,
                return_valid_mask=True,
            )

        torch.testing.assert_close(
            edge_index[:, edge_valid], torch.tensor([[0, 3], [1, 4]])
        )
        self.assertEqual(edge_index.shape, (2, 6))
        self.assertEqual(edge_valid.shape, (6,))

    def test_static_prim_avoids_dynamic_dense_batching(self):
        edges = torch.tensor([[0, 0, 1, 0, 0, 0], [1, 2, 2, 0, 0, 0]])
        edge_valid = torch.tensor([True, True, True, False, False, False])
        weights = torch.tensor([0.5, 0.2, 0.9, 0.0, 0.0, 0.0])
        scene_batch = torch.tensor([0, 0, 0, 1])

        with patch(
            "torch.unique",
            side_effect=AssertionError("dynamic unique is forbidden"),
        ):
            forest = maximum_spanning_forest(
                edges,
                weights,
                scene_batch,
                edge_valid=edge_valid,
                batch_size=2,
                max_num_nodes=3,
            )

        selected = forest.edge_ids[forest.active_mask & ~forest.root_mask]
        torch.testing.assert_close(selected.sort().values, torch.tensor([0, 2]))

    @staticmethod
    def _kruskal_reference(
        edges: torch.Tensor, weights: torch.Tensor, scene_batch: torch.Tensor
    ) -> List[int]:
        parent = list(range(scene_batch.numel()))

        def find(node):
            while parent[node] != node:
                parent[node] = parent[parent[node]]
                node = parent[node]
            return node

        selected = []
        order = sorted(
            range(edges.shape[1]),
            key=lambda edge_id: (
                -float(weights[edge_id]),
                int(edges[0, edge_id]),
                int(edges[1, edge_id]),
                edge_id,
            ),
        )
        for edge_id in order:
            node_i, node_j = (int(edges[0, edge_id]), int(edges[1, edge_id]))
            if scene_batch[node_i] != scene_batch[node_j]:
                raise AssertionError("cross-scene test edge")
            root_i, root_j = find(node_i), find(node_j)
            if root_i == root_j:
                continue
            parent[root_j] = root_i
            selected.append(edge_id)
        return selected

    def test_batched_prim_matches_kruskal_with_unique_weights(self):
        edges = torch.tensor([[0, 0, 1, 3], [1, 2, 2, 4]])
        weights = torch.tensor([0.5, 0.2, 0.9, 0.4])
        scene_batch = torch.tensor([0, 0, 0, 1, 1, 2])

        forest = maximum_spanning_forest(edges, weights, scene_batch)
        selected_mask = forest.active_mask & ~forest.root_mask
        selected = sorted(forest.edge_ids[selected_mask].tolist())
        expected = sorted(self._kruskal_reference(edges, weights, scene_batch))

        self.assertEqual(selected, expected)
        self.assertEqual(forest.nodes.shape, (3, 3))
        self.assertEqual(forest.parents.shape, forest.nodes.shape)
        self.assertEqual(forest.edge_ids.shape, forest.nodes.shape)
        self.assertEqual(forest.root_mask.shape, forest.nodes.shape)
        self.assertEqual(forest.active_mask.shape, forest.nodes.shape)
        self.assertEqual(forest.dense_to_global.shape, forest.nodes.shape)
        self.assertTrue(
            torch.equal(
                scene_batch[forest.parents[selected_mask]],
                scene_batch[forest.nodes[selected_mask]],
            )
        )

    def test_batched_prim_matches_kruskal_on_random_unique_weight_graphs(self):
        generator = torch.Generator().manual_seed(83)
        scene_batch = torch.tensor([0] * 6 + [1] * 5 + [2] * 4)
        for _ in range(25):
            edge_pairs = []
            for source in range(scene_batch.numel()):
                for target in range(source + 1, scene_batch.numel()):
                    if scene_batch[source] != scene_batch[target]:
                        continue
                    if torch.rand((), generator=generator) < 0.4:
                        edge_pairs.append((source, target))
            if not edge_pairs:
                continue
            edges = torch.tensor(edge_pairs, dtype=torch.long).t().contiguous()
            weights = torch.randperm(
                len(edge_pairs), generator=generator, dtype=torch.long
            ).to(torch.float32)

            forest = maximum_spanning_forest(edges, weights, scene_batch)
            selected_mask = forest.active_mask & ~forest.root_mask
            selected = sorted(forest.edge_ids[selected_mask].tolist())
            expected = sorted(
                self._kruskal_reference(edges, weights, scene_batch)
            )

            self.assertEqual(selected, expected)

    def test_batched_prim_is_deterministic_for_ties_and_disconnected_graphs(self):
        edges = torch.tensor([[0, 0, 1, 3], [1, 2, 2, 4]])
        weights = torch.ones(4)
        scene_batch = torch.tensor([0, 0, 0, 1, 1, 1])

        first = maximum_spanning_forest(edges, weights, scene_batch)
        second = maximum_spanning_forest(edges, weights, scene_batch)

        for field in (
            "nodes",
            "parents",
            "edge_ids",
            "root_mask",
            "active_mask",
            "dense_to_global",
        ):
            torch.testing.assert_close(getattr(first, field), getattr(second, field))
        torch.testing.assert_close(first.nodes, torch.tensor([[0, 1, 2], [3, 4, 5]]))
        torch.testing.assert_close(
            first.root_mask, torch.tensor([[True, False, False], [True, False, True]])
        )

    def test_batched_prim_handles_232_agents(self):
        num_nodes = 232
        edges = torch.stack(
            (torch.arange(num_nodes - 1), torch.arange(1, num_nodes))
        )
        weights = torch.arange(num_nodes - 1, dtype=torch.float32)
        forest = maximum_spanning_forest(
            edges, weights, torch.zeros(num_nodes, dtype=torch.long)
        )

        self.assertEqual(forest.nodes.shape, (1, num_nodes))
        self.assertEqual(int((forest.active_mask & ~forest.root_mask).sum()), num_nodes - 1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_batched_prim_232_agent_cuda_peak_memory_is_bounded(self):
        device = torch.device("cuda")
        num_nodes = 232
        edges = torch.stack(
            (torch.arange(num_nodes - 1), torch.arange(1, num_nodes))
        ).to(device)
        weights = torch.arange(num_nodes - 1, dtype=torch.float32, device=device)
        scene_batch = torch.zeros(num_nodes, dtype=torch.long, device=device)
        torch.cuda.reset_peak_memory_stats(device)
        baseline = torch.cuda.memory_allocated(device)

        forest = maximum_spanning_forest(
            edges,
            weights,
            scene_batch,
            batch_size=1,
            max_num_nodes=num_nodes,
        )
        torch.cuda.synchronize(device)
        peak_delta = torch.cuda.max_memory_allocated(device) - baseline

        self.assertEqual(forest.nodes.shape, (1, num_nodes))
        self.assertLess(peak_delta, 64 * 1024 * 1024)

    def test_batched_prim_handles_empty_edges_and_multiple_singletons(self):
        forest = maximum_spanning_forest(
            torch.empty((2, 0), dtype=torch.long),
            torch.empty(0),
            torch.tensor([0, 0, 1]),
        )

        torch.testing.assert_close(
            forest.nodes, torch.tensor([[0, 1], [2, -1]])
        )
        torch.testing.assert_close(
            forest.root_mask, torch.tensor([[True, True], [True, False]])
        )
        self.assertTrue(torch.equal(forest.active_mask, forest.nodes >= 0))
        self.assertTrue(torch.equal(forest.parents, torch.full_like(forest.parents, -1)))
        self.assertTrue(torch.equal(forest.edge_ids, torch.full_like(forest.edge_ids, -1)))

    def test_compatibility_and_couplings_are_swap_equivariant(self):
        adapter = self._adapter()
        with torch.no_grad():
            adapter.compatibility[-1].weight.normal_()
        hidden = torch.randn(2, 4)
        candidates = torch.randn(2, 3, 4)
        positions = torch.tensor([[0.0, 0.0], [1.0, 0.5]])
        headings = torch.tensor([0.2, -0.4])
        forward_edge = torch.tensor([[0], [1]])
        reverse_edge = torch.tensor([[1], [0]])

        forward = adapter.compatibility_scores(
            hidden, candidates, positions, headings, forward_edge
        )
        reverse = adapter.compatibility_scores(
            hidden, candidates, positions, headings, reverse_edge
        )
        torch.testing.assert_close(forward, reverse.transpose(-1, -2))

        distribution = build_topk_tail_distribution(
            torch.tensor([[2.0, 1.0, 0.0, -1.0], [0.0, 1.0, 2.0, -1.0]]), 2
        )
        forward_q, _ = adapter.edge_couplings(
            distribution, hidden, candidates, positions, headings, forward_edge
        )
        reverse_q, _ = adapter.edge_couplings(
            distribution, hidden, candidates, positions, headings, reverse_edge
        )
        torch.testing.assert_close(
            forward_q.log_coupling, reverse_q.log_coupling.transpose(-1, -2)
        )

    def test_fresh_adapter_has_exactly_zero_compatibility(self):
        adapter = self._adapter()
        scores = adapter.compatibility_scores(
            hidden=torch.randn(2, 4),
            candidate_embeddings=torch.randn(2, 3, 4),
            positions=torch.tensor([[0.0, 0.0], [1.0, 0.0]]),
            headings=torch.zeros(2),
            edge_index=torch.tensor([[0], [1]]),
        )

        torch.testing.assert_close(scores, torch.zeros_like(scores))

    def test_sampling_is_seeded_cpu_safe_and_handles_mixed_types_and_singletons(self):
        adapter = self._adapter()
        inputs = self._inputs()

        first, first_stats = adapter.sample(
            **inputs, generator=torch.Generator().manual_seed(123)
        )
        second, second_stats = adapter.sample(
            **inputs, generator=torch.Generator().manual_seed(123)
        )

        torch.testing.assert_close(first, second)
        self.assertEqual(first.device.type, "cpu")
        self.assertEqual(first.shape, (3,))
        self.assertEqual(int(first_stats["edge_count"]), 1)
        self.assertEqual(int(second_stats["fallback_count"]), 0)
        self.assertEqual(int(first_stats["valid_sample_count"]), 3)
        self.assertGreaterEqual(int(first_stats["tail_sample_count"]), 0)
        self.assertLessEqual(int(first_stats["tail_sample_count"]), 3)
        self.assertNotIn("latency_ms", first_stats)
        self.assertNotIn("tail_sample_rate", first_stats)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_graph_forest_and_sampling_match_cpu_contract(self):
        positions = torch.tensor(
            [[0.0, 0.0], [1.0, 0.0], [0.5, 0.5], [10.0, 0.0]]
        )
        scene_batch = torch.tensor([0, 0, 0, 1])
        valid = torch.ones(4, dtype=torch.bool)
        cpu_edges, cpu_edge_valid = build_radius_edges(
            positions,
            scene_batch,
            valid,
            2.0,
            2,
            batch_size=2,
            max_num_nodes=3,
            return_valid_mask=True,
        )
        cuda_edges, cuda_edge_valid = build_radius_edges(
            positions.cuda(),
            scene_batch.cuda(),
            valid.cuda(),
            2.0,
            2,
            batch_size=2,
            max_num_nodes=3,
            return_valid_mask=True,
        )
        torch.testing.assert_close(cuda_edges.cpu(), cpu_edges)
        torch.testing.assert_close(cuda_edge_valid.cpu(), cpu_edge_valid)

        weights = torch.arange(cpu_edges.shape[1], dtype=torch.float32) + 0.5
        cpu_forest = maximum_spanning_forest(
            cpu_edges,
            weights,
            scene_batch,
            edge_valid=cpu_edge_valid,
            batch_size=2,
            max_num_nodes=3,
        )
        cuda_forest = maximum_spanning_forest(
            cuda_edges,
            weights.cuda(),
            scene_batch.cuda(),
            edge_valid=cuda_edge_valid,
            batch_size=2,
            max_num_nodes=3,
        )
        for field in (
            "nodes",
            "parents",
            "edge_ids",
            "root_mask",
            "active_mask",
            "dense_to_global",
        ):
            torch.testing.assert_close(
                getattr(cuda_forest, field).cpu(), getattr(cpu_forest, field)
            )

    def test_nonzero_multi_edge_forest_preserves_full_vocabulary_marginals(self):
        logits = torch.tensor(
            [[1.2, 0.3, -0.7], [0.8, 1.4, -0.2], [1.0, -0.1, 0.5]]
        )
        distribution = build_topk_tail_distribution(logits, num_k=1)
        edge_index = torch.tensor([[0, 1], [1, 2]])
        compatibility = torch.tensor(
            [[[2.0, -2.0], [-2.0, 2.0]], [[-1.5, 1.5], [1.5, -1.5]]]
        )
        source, target = edge_index
        result = log_ipf(
            distribution.log_marginals[source],
            distribution.log_marginals[target],
            compatibility,
        )
        self.assertFalse(result.fallback_mask.any())
        weights = coupling_mutual_information(
            result.log_coupling,
            distribution.log_marginals[source],
            distribution.log_marginals[target],
        )
        forest = maximum_spanning_forest(
            edge_index, weights, torch.zeros(3, dtype=torch.long)
        )
        generator = torch.Generator().manual_seed(29)
        num_samples = 12000
        category_samples = torch.stack(
            [
                sample_forest_categories(
                    distribution.log_marginals,
                    edge_index,
                    result.log_coupling,
                    forest,
                    generator,
                )
                for _ in range(num_samples)
            ]
        )
        expanded_distribution = TopKTailDistribution(
            topk_indices=distribution.topk_indices.unsqueeze(0)
            .expand(num_samples, -1, -1)
            .reshape(num_samples * 3, 1),
            log_marginals=distribution.log_marginals.unsqueeze(0)
            .expand(num_samples, -1, -1)
            .reshape(num_samples * 3, 2),
            scaled_logits=distribution.scaled_logits.unsqueeze(0)
            .expand(num_samples, -1, -1)
            .reshape(num_samples * 3, 3),
        )
        token_samples = resolve_categories_to_tokens(
            category_samples.reshape(-1), expanded_distribution, generator
        ).reshape(num_samples, 3)

        expected = torch.softmax(logits, dim=-1)
        for agent_index in range(3):
            empirical = torch.bincount(
                token_samples[:, agent_index], minlength=3
            ).float() / num_samples
            torch.testing.assert_close(
                empirical, expected[agent_index], atol=0.02, rtol=0.0
            )

    def test_pair_loss_honors_masks_and_only_backpropagates_into_adapter(self):
        adapter = self._adapter()
        n_agent, n_step, n_token = 3, 2, 4
        hidden = torch.randn(n_agent, n_step, 4, requires_grad=True)
        logits = torch.randn(n_agent, n_step, n_token, requires_grad=True)
        positions = torch.tensor(
            [[[0.0, 0.0], [0.0, 0.0]], [[1.0, 0.0], [1.0, 0.0]], [[1.5, 0.0], [1.5, 0.0]]],
            requires_grad=True,
        )
        headings = torch.zeros(n_agent, n_step, requires_grad=True)
        vocabularies = tuple(torch.randn(n_token, 4, requires_grad=True) for _ in range(3))

        output = adapter.sequence_pair_loss(
            hidden=hidden,
            logits=logits,
            target_tokens=torch.tensor([[0, 1], [1, 2], [2, 3]]),
            positions=positions,
            headings=headings,
            scene_batch=torch.zeros(n_agent, dtype=torch.long),
            valid=torch.ones(n_agent, n_step, dtype=torch.bool),
            agent_types=torch.tensor([0, 1, 2]),
            vocabulary_embeddings=vocabularies,
            train_mask=torch.tensor([True, True, False]),
        )

        self.assertEqual(int(output["pair_count"]), 2)
        torch.testing.assert_close(
            output["loss"],
            output["loss_sum"] / output["pair_count"].to(output["loss_sum"].dtype),
        )
        torch.testing.assert_close(
            output["independent_loss"],
            output["independent_nll_sum"]
            / output["pair_count"].to(output["independent_nll_sum"].dtype),
        )
        torch.testing.assert_close(output["pair_nll_gain"], torch.zeros_like(output["loss"]))
        output["loss"].backward()
        self.assertIsNone(hidden.grad)
        self.assertIsNone(logits.grad)
        self.assertIsNone(positions.grad)
        self.assertIsNone(headings.grad)
        self.assertTrue(all(vocabulary.grad is None for vocabulary in vocabularies))
        gradients = [parameter.grad for parameter in adapter.parameters()]
        self.assertTrue(
            any(
                gradient is not None and gradient.abs().sum() > 0
                for gradient in gradients
            )
        )
        self.assertTrue(
            all(
                gradient is None or torch.isfinite(gradient).all()
                for gradient in gradients
            )
        )

    def test_sequence_pair_loss_streams_couplings_in_fixed_chunks(self):
        adapter = self._adapter()
        n_agent, n_step, n_token = 3, 3, 4
        coupling_chunk_sizes = []
        original_edge_couplings = adapter.edge_couplings

        def track_chunk_size(*args, **kwargs):
            edge_index = args[5]
            coupling_chunk_sizes.append(edge_index.shape[1])
            return original_edge_couplings(*args, **kwargs)

        with patch.object(
            adapter, "edge_couplings", side_effect=track_chunk_size
        ):
            output = adapter.sequence_pair_loss(
                hidden=torch.randn(n_agent, n_step, 4),
                logits=torch.randn(n_agent, n_step, n_token),
                target_tokens=torch.randint(0, n_token, (n_agent, n_step)),
                positions=torch.tensor(
                    [
                        [[0.0, 0.0], [0.0, 0.1], [0.0, 0.2]],
                        [[0.8, 0.0], [0.8, 0.1], [0.8, 0.2]],
                        [[1.5, 0.0], [1.5, 0.1], [1.5, 0.2]],
                    ]
                ),
                headings=torch.zeros(n_agent, n_step),
                scene_batch=torch.zeros(n_agent, dtype=torch.long),
                valid=torch.ones(n_agent, n_step, dtype=torch.bool),
                agent_types=torch.tensor([0, 1, 2]),
                vocabulary_embeddings=tuple(
                    torch.randn(n_token, 4) for _ in range(3)
                ),
            )
            output["loss"].backward()

        self.assertGreater(len(coupling_chunk_sizes), 1)
        self.assertLessEqual(
            max(coupling_chunk_sizes), adapter.loss_edge_chunk_size
        )
        self.assertTrue(
            any(
                parameter.grad is not None and parameter.grad.abs().sum() > 0
                for parameter in adapter.parameters()
            )
        )

    def test_vectorized_sequence_pair_loss_matches_stepwise_reference(self):
        torch.manual_seed(41)
        vectorized_adapter = self._adapter()
        torch.nn.init.normal_(
            vectorized_adapter.compatibility[-1].weight, mean=0.0, std=0.03
        )
        torch.nn.init.normal_(
            vectorized_adapter.compatibility[-1].bias, mean=0.0, std=0.03
        )
        reference_adapter = copy.deepcopy(vectorized_adapter)
        n_agent, n_step, n_token = 4, 3, 5
        hidden = torch.randn(n_agent, n_step, 4)
        logits = torch.randn(n_agent, n_step, n_token)
        targets = torch.randint(0, n_token, (n_agent, n_step))
        positions = torch.tensor(
            [
                [[0.0, 0.0], [0.0, 0.1], [0.0, 0.2]],
                [[0.8, 0.0], [0.9, 0.1], [1.0, 0.2]],
                [[1.4, 0.0], [1.5, 0.1], [1.6, 0.2]],
                [[10.0, 0.0], [10.0, 0.1], [10.0, 0.2]],
            ]
        )
        headings = torch.randn(n_agent, n_step) * 0.1
        scene_batch = torch.tensor([0, 0, 0, 1])
        valid = torch.tensor(
            [
                [True, True, True],
                [True, True, False],
                [True, False, True],
                [True, True, True],
            ]
        )
        agent_types = torch.tensor([0, 1, 2, 0])
        train_mask = torch.tensor([True, True, True, False])
        vocabularies = tuple(torch.randn(n_token, 4) for _ in range(3))

        vectorized = vectorized_adapter.sequence_pair_loss(
            hidden=hidden,
            logits=logits,
            target_tokens=targets,
            positions=positions,
            headings=headings,
            scene_batch=scene_batch,
            valid=valid,
            agent_types=agent_types,
            vocabulary_embeddings=vocabularies,
            train_mask=train_mask,
        )

        reference_loss_sum = sum(
            parameter.sum() * 0.0 for parameter in reference_adapter.parameters()
        )
        reference_independent_sum = logits.new_zeros(())
        reference_pair_count = 0
        reference_topk_count = logits.new_zeros((), dtype=torch.long)
        reference_valid_count = logits.new_zeros((), dtype=torch.long)
        reference_fallback_count = logits.new_zeros((), dtype=torch.long)
        reference_max_error = logits.new_zeros(())
        for step in range(n_step):
            step_valid = valid[:, step] & train_mask
            distribution = build_topk_tail_distribution(
                logits[:, step], reference_adapter.num_k, reference_adapter.temperature
            )
            target_category, in_topk = map_tokens_to_categories(
                distribution.topk_indices, targets[:, step]
            )
            edge_index = build_radius_edges(
                positions[:, step],
                scene_batch,
                step_valid,
                reference_adapter.interaction_radius,
                reference_adapter.max_neighbors,
            )
            candidates = reference_adapter.candidate_embeddings(
                distribution.topk_indices, agent_types, vocabularies
            )
            ipf_result, _ = reference_adapter.edge_couplings(
                distribution,
                hidden[:, step],
                candidates,
                positions[:, step],
                headings[:, step],
                edge_index,
            )
            source, target = edge_index
            edge_ids = torch.arange(edge_index.shape[1])
            reference_loss_sum = reference_loss_sum - ipf_result.log_coupling[
                edge_ids, target_category[source], target_category[target]
            ].sum()
            reference_independent_sum = reference_independent_sum - (
                distribution.log_marginals[source, target_category[source]]
                + distribution.log_marginals[target, target_category[target]]
            ).sum()
            reference_pair_count += edge_index.shape[1]
            reference_topk_count += (in_topk & step_valid).sum()
            reference_valid_count += step_valid.sum()
            reference_fallback_count += ipf_result.fallback_mask.sum()
            if ipf_result.marginal_error.numel() > 0:
                reference_max_error = torch.maximum(
                    reference_max_error, ipf_result.marginal_error.detach().amax()
                )

        denominator = max(reference_pair_count, 1)
        reference_loss = reference_loss_sum / denominator
        torch.testing.assert_close(vectorized["loss_sum"], reference_loss_sum)
        torch.testing.assert_close(
            vectorized["independent_nll_sum"], reference_independent_sum
        )
        self.assertEqual(int(vectorized["pair_count"]), reference_pair_count)
        torch.testing.assert_close(vectorized["topk_label_count"], reference_topk_count)
        torch.testing.assert_close(vectorized["valid_label_count"], reference_valid_count)
        torch.testing.assert_close(
            vectorized["fallback_count"], reference_fallback_count
        )
        torch.testing.assert_close(
            vectorized["max_marginal_error"], reference_max_error
        )

        vectorized["loss"].backward()
        reference_loss.backward()
        for vectorized_parameter, reference_parameter in zip(
            vectorized_adapter.parameters(), reference_adapter.parameters()
        ):
            torch.testing.assert_close(
                vectorized_parameter.grad, reference_parameter.grad, atol=2.0e-6, rtol=2.0e-5
            )

    def test_empty_pair_loss_is_zero_and_backward_safe(self):
        adapter = self._adapter()
        output = adapter.sequence_pair_loss(
            hidden=torch.randn(1, 1, 4),
            logits=torch.randn(1, 1, 4),
            target_tokens=torch.zeros((1, 1), dtype=torch.long),
            positions=torch.zeros(1, 1, 2),
            headings=torch.zeros(1, 1),
            scene_batch=torch.zeros(1, dtype=torch.long),
            valid=torch.ones(1, 1, dtype=torch.bool),
            agent_types=torch.zeros(1, dtype=torch.long),
            vocabulary_embeddings=tuple(torch.randn(4, 4) for _ in range(3)),
        )

        self.assertEqual(float(output["loss"]), 0.0)
        self.assertEqual(float(output["loss_sum"]), 0.0)
        self.assertEqual(float(output["independent_nll_sum"]), 0.0)
        self.assertEqual(int(output["pair_count"]), 0)
        output["loss"].backward()
        self.assertTrue(
            all(
                parameter.grad is not None
                and torch.count_nonzero(parameter.grad) == 0
                for parameter in adapter.parameters()
            )
        )


if __name__ == "__main__":
    unittest.main()
