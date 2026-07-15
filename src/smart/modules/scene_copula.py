"""Marginal-preserving pairwise coupling and tree sampling for SceneCopula."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from src.smart.utils.geometry import wrap_angle


@dataclass
class TopKTailDistribution:
    """A full categorical distribution represented by top-K atoms and one tail."""

    topk_indices: Tensor  # [n_agent, k]
    log_marginals: Tensor  # [n_agent, k + 1]
    scaled_logits: Tensor  # [n_agent, n_token]


@dataclass
class IPFResult:
    log_coupling: Tensor  # [n_edge, n_category, n_category]
    marginal_error: Tensor  # [n_edge], before fallback
    fallback_mask: Tensor  # [n_edge]
    iterations: int


@dataclass
class OrientedForest:
    nodes: Tensor  # [n_scene, max_agent]
    parents: Tensor  # [n_scene, max_agent]
    edge_ids: Tensor  # [n_scene, max_agent]
    root_mask: Tensor  # [n_scene, max_agent]
    active_mask: Tensor  # [n_scene, max_agent]
    dense_to_global: Tensor  # [n_scene, max_agent]


def _require_tensor_condition(condition: Tensor, message: str) -> None:
    if condition.device.type == "cuda":
        torch._assert_async(condition, message)
    elif not condition:
        raise ValueError(message)


def _validate_logits(logits: Tensor, num_k: int, temperature: float) -> None:
    if logits.ndim != 2:
        raise ValueError(f"logits must have shape [n_agent, n_token], got {logits.shape}")
    if logits.shape[0] == 0:
        raise ValueError("logits must contain at least one agent")
    if not torch.is_floating_point(logits):
        raise TypeError("logits must be floating point")
    _require_tensor_condition(torch.isfinite(logits).all(), "logits must be finite")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError(f"temperature must be positive and finite, got {temperature}")
    if num_k <= 0 or num_k >= logits.shape[-1]:
        raise ValueError(
            f"num_k must satisfy 0 < num_k < n_token ({logits.shape[-1]}), got {num_k}"
        )


def build_topk_tail_distribution(
    logits: Tensor,
    num_k: int,
    temperature: float = 1.0,
) -> TopKTailDistribution:
    """Represent a full softmax as top-K probabilities plus the remaining mass."""

    _validate_logits(logits, num_k, temperature)
    scaled_logits = logits / temperature
    _require_tensor_condition(
        torch.isfinite(scaled_logits).all(),
        "temperature scaling produced non-finite logits",
    )
    log_normalizer = torch.logsumexp(scaled_logits, dim=-1, keepdim=True)
    topk_logits, topk_indices = torch.topk(
        scaled_logits, num_k, dim=-1, largest=True, sorted=True
    )
    log_topk = topk_logits - log_normalizer

    tail_logits = scaled_logits.clone()
    tail_logits.scatter_(1, topk_indices, -torch.inf)
    log_tail = torch.logsumexp(tail_logits, dim=-1, keepdim=True) - log_normalizer
    log_marginals = torch.cat((log_topk, log_tail), dim=-1)
    log_marginals = log_marginals - torch.logsumexp(
        log_marginals, dim=-1, keepdim=True
    )
    return TopKTailDistribution(topk_indices, log_marginals, scaled_logits)


def map_tokens_to_categories(topk_indices: Tensor, token_indices: Tensor) -> Tuple[Tensor, Tensor]:
    """Map token ids to their top-K position or the final tail category."""

    if topk_indices.ndim != 2:
        raise ValueError("topk_indices must have shape [n_agent, k]")
    if token_indices.shape != topk_indices.shape[:-1]:
        raise ValueError(
            "token_indices must match the leading shape of topk_indices, got "
            f"{token_indices.shape} and {topk_indices.shape}"
        )
    matches = topk_indices == token_indices.unsqueeze(-1)
    in_topk = matches.any(dim=-1)
    category = matches.to(torch.long).argmax(dim=-1)
    category = torch.where(
        in_topk, category, torch.full_like(category, topk_indices.shape[-1])
    )
    return category, in_topk


def _sample_log_prob_rows(log_probs: Tensor, generator: Optional[torch.Generator]) -> Tensor:
    if log_probs.ndim != 2:
        raise ValueError("log_probs must have shape [n_row, n_category]")
    probabilities = torch.softmax(log_probs, dim=-1)
    return torch.multinomial(probabilities, 1, generator=generator).squeeze(-1)


def resolve_categories_to_tokens(
    categories: Tensor,
    distribution: TopKTailDistribution,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """Resolve top-K atoms directly and tail atoms by conditional full-softmax sampling."""

    if categories.ndim != 1 or categories.shape[0] != distribution.topk_indices.shape[0]:
        raise ValueError("categories must have shape [n_agent]")
    num_k = distribution.topk_indices.shape[-1]
    _require_tensor_condition(
        ~((categories < 0) | (categories > num_k)).any(),
        "category indices are out of range",
    )

    direct_category = categories.clamp_max(num_k - 1)
    token_indices = distribution.topk_indices.gather(
        1, direct_category.unsqueeze(-1)
    ).squeeze(-1)
    tail_mask = categories == num_k
    tail_logits = distribution.scaled_logits.clone()
    tail_logits.scatter_(1, distribution.topk_indices, -torch.inf)
    tail_samples = _sample_log_prob_rows(tail_logits, generator)
    return torch.where(tail_mask, tail_samples, token_indices)


def sample_topk_tail_independent(
    logits: Tensor,
    num_k: int,
    temperature: float = 1.0,
    generator: Optional[torch.Generator] = None,
) -> Tuple[Tensor, Tensor, TopKTailDistribution]:
    """Sample the top-K plus tail representation without cross-agent dependence."""

    distribution = build_topk_tail_distribution(logits, num_k, temperature)
    categories = _sample_log_prob_rows(distribution.log_marginals, generator)
    tokens = resolve_categories_to_tokens(categories, distribution, generator)
    return tokens, categories, distribution


def log_ipf(
    log_marginal_i: Tensor,
    log_marginal_j: Tensor,
    compatibility: Tensor,
    tolerance: float = 1e-6,
    max_iterations: int = 100,
    check_every: int = 10,
    fallback_threshold: float = 1e-5,
) -> IPFResult:
    """Project pair energies to requested marginals with log-space IPF."""

    if log_marginal_i.shape != log_marginal_j.shape:
        raise ValueError("edge endpoint marginals must have the same shape")
    if compatibility.shape != (
        log_marginal_i.shape[0],
        log_marginal_i.shape[1],
        log_marginal_i.shape[1],
    ):
        raise ValueError("compatibility must have shape [n_edge, n_category, n_category]")
    if max_iterations <= 0 or check_every <= 0:
        raise ValueError("IPF iteration counts must be positive")
    if tolerance < 0 or fallback_threshold < 0:
        raise ValueError("IPF tolerances must be non-negative")
    _require_tensor_condition(
        torch.isfinite(compatibility).all(), "compatibility must be finite"
    )

    independent = log_marginal_i.unsqueeze(-1) + log_marginal_j.unsqueeze(-2)
    log_coupling = independent + compatibility
    for _ in range(max_iterations):
        log_coupling = log_coupling + log_marginal_i.unsqueeze(-1) - torch.logsumexp(
            log_coupling, dim=-1, keepdim=True
        )
        log_coupling = log_coupling + log_marginal_j.unsqueeze(-2) - torch.logsumexp(
            log_coupling, dim=-2, keepdim=True
        )

    coupling = log_coupling.exp()
    row_error = (coupling.sum(dim=-1) - log_marginal_i.exp()).abs().amax(dim=-1)
    column_error = (coupling.sum(dim=-2) - log_marginal_j.exp()).abs().amax(dim=-1)
    marginal_error = torch.maximum(row_error, column_error)

    # A fallback threshold may tighten, but never loosen, convergence acceptance.
    accepted_error = min(tolerance, fallback_threshold)
    fallback_mask = (~torch.isfinite(marginal_error.detach())) | (
        marginal_error.detach() > accepted_error
    )
    log_coupling = torch.where(
        fallback_mask[:, None, None], independent, log_coupling
    )
    return IPFResult(
        log_coupling, marginal_error, fallback_mask, max_iterations
    )


def coupling_mutual_information(
    log_coupling: Tensor, log_marginal_i: Tensor, log_marginal_j: Tensor
) -> Tensor:
    independent = log_marginal_i.unsqueeze(-1) + log_marginal_j.unsqueeze(-2)
    mutual_information = (
        log_coupling.exp() * (log_coupling - independent)
    ).sum(dim=(-1, -2))
    return mutual_information.clamp_min(0.0)


def _resolve_dense_layout(
    scene_batch: Tensor,
    batch_size: Optional[int],
    max_num_nodes: Optional[int],
) -> Tuple[int, int]:
    if batch_size is None:
        if scene_batch.device.type == "cuda":
            raise ValueError("CUDA dense layout requires an explicit batch_size")
        batch_size = int(scene_batch.max()) + 1 if scene_batch.numel() > 0 else 0
    if max_num_nodes is None:
        if scene_batch.device.type == "cuda":
            raise ValueError("CUDA dense layout requires an explicit max_num_nodes")
        counts = torch.zeros(batch_size, dtype=torch.long, device=scene_batch.device)
        counts.scatter_add_(0, scene_batch, torch.ones_like(scene_batch))
        max_num_nodes = int(counts.max()) if counts.numel() > 0 else 0
    if batch_size < 0 or max_num_nodes < 0:
        raise ValueError("dense layout sizes must be non-negative")
    return batch_size, max_num_nodes


def _to_dense_batch_static(
    values: Tensor,
    scene_batch: Tensor,
    batch_size: int,
    max_num_nodes: int,
    fill_value,
) -> Tuple[Tensor, Tensor]:
    """Dense batching with caller-provided output sizes and no device scalar reads."""

    if values.shape[0] != scene_batch.shape[0]:
        raise ValueError("values and scene_batch must contain the same nodes")
    if scene_batch.numel() == 0:
        shape = (batch_size, max_num_nodes, *values.shape[1:])
        return values.new_full(shape, fill_value), torch.zeros(
            (batch_size, max_num_nodes), dtype=torch.bool, device=values.device
        )
    _require_tensor_condition(
        ((scene_batch >= 0) & (scene_batch < batch_size)).all(),
        "scene_batch ids exceed the static batch size",
    )
    _require_tensor_condition(
        (scene_batch[1:] >= scene_batch[:-1]).all(),
        "scene_batch must be ordered for static dense batching",
    )
    counts = torch.zeros(batch_size, dtype=torch.long, device=scene_batch.device)
    counts.scatter_add_(0, scene_batch, torch.ones_like(scene_batch))
    starts = counts.cumsum(dim=0) - counts
    local_index = torch.arange(scene_batch.shape[0], device=values.device)
    local_index = local_index - starts[scene_batch]
    _require_tensor_condition(
        (local_index < max_num_nodes).all(),
        "max_num_nodes is smaller than a scene in the batch",
    )
    flat_index = scene_batch * max_num_nodes + local_index
    flat_shape = (batch_size * max_num_nodes, *values.shape[1:])
    dense_values = values.new_full(flat_shape, fill_value)
    dense_values[flat_index] = values
    dense_mask = torch.zeros(
        batch_size * max_num_nodes, dtype=torch.bool, device=values.device
    )
    dense_mask[flat_index] = True
    return dense_values.view(batch_size, max_num_nodes, *values.shape[1:]), (
        dense_mask.view(batch_size, max_num_nodes)
    )


def build_radius_edges(
    positions: Tensor,
    scene_batch: Tensor,
    valid: Tensor,
    radius: float,
    max_neighbors: int,
    batch_size: Optional[int] = None,
    max_num_nodes: Optional[int] = None,
    return_valid_mask: bool = False,
):
    """Build a deterministic undirected radius graph with a strict degree cap."""

    if positions.ndim != 2 or positions.shape[-1] != 2:
        raise ValueError("positions must have shape [n_agent, 2]")
    if scene_batch.shape != positions.shape[:1] or valid.shape != positions.shape[:1]:
        raise ValueError("scene_batch and valid must have shape [n_agent]")
    if radius <= 0 or max_neighbors <= 0:
        raise ValueError("radius and max_neighbors must be positive")

    num_nodes = positions.shape[0]
    if num_nodes == 0:
        empty_edges = torch.empty((2, 0), dtype=torch.long, device=positions.device)
        empty_mask = torch.empty((0,), dtype=torch.bool, device=positions.device)
        return (empty_edges, empty_mask) if return_valid_mask else empty_edges

    batch_size, max_num_nodes = _resolve_dense_layout(
        scene_batch, batch_size, max_num_nodes
    )
    global_nodes = torch.arange(num_nodes, device=positions.device)
    dense_positions, dense_mask = _to_dense_batch_static(
        positions,
        scene_batch,
        batch_size,
        max_num_nodes,
        0.0,
    )
    dense_global, _ = _to_dense_batch_static(
        global_nodes,
        scene_batch,
        batch_size,
        max_num_nodes,
        0,
    )
    dense_valid, _ = _to_dense_batch_static(
        valid.to(torch.bool),
        scene_batch,
        batch_size,
        max_num_nodes,
        False,
    )

    distances = torch.cdist(dense_positions, dense_positions)
    pair_valid = dense_valid.unsqueeze(-1) & dense_valid.unsqueeze(-2)
    diagonal = torch.eye(
        distances.shape[-1], dtype=torch.bool, device=positions.device
    ).unsqueeze(0)
    candidates = pair_valid & ~diagonal & (distances <= radius)
    sortable_distances = distances.masked_fill(~candidates, torch.inf)
    neighbor_order = torch.argsort(sortable_distances, dim=-1, stable=True)
    num_selected = min(max_neighbors, distances.shape[-1])
    selected_neighbors = neighbor_order[..., :num_selected]
    directed = torch.zeros_like(candidates)
    directed.scatter_(-1, selected_neighbors, True)
    directed = directed & candidates
    mutual = directed & directed.transpose(-1, -2)

    maximum_edges = (
        batch_size
        * max_num_nodes
        * min(max_neighbors, max(max_num_nodes - 1, 0))
        // 2
    )
    if maximum_edges == 0:
        edge_index = torch.empty((2, 0), dtype=torch.long, device=positions.device)
        edge_valid = torch.empty((0,), dtype=torch.bool, device=positions.device)
    else:
        local_source = torch.arange(max_num_nodes, device=positions.device).view(
            1, max_num_nodes, 1
        )
        local_source = local_source.expand(batch_size, -1, num_selected)
        selected_mutual = mutual.gather(-1, selected_neighbors)
        slot_valid = selected_mutual & (local_source < selected_neighbors)
        slot_valid_flat = slot_valid.reshape(-1)
        slot_rank = slot_valid_flat.to(torch.long).cumsum(dim=0) - 1
        valid_count = slot_valid_flat.sum()
        _require_tensor_condition(
            valid_count <= maximum_edges,
            "mutual-kNN edge count exceeded its static capacity",
        )
        slot_source = dense_global.unsqueeze(-1).expand(
            -1, -1, num_selected
        )
        slot_target = dense_global.gather(
            1, selected_neighbors.reshape(batch_size, -1)
        )
        slot_target = slot_target.view(
            batch_size, max_num_nodes, num_selected
        )
        edge_slots = torch.stack(
            (slot_source.reshape(-1), slot_target.reshape(-1)), dim=-1
        )
        num_slots = slot_valid_flat.shape[0]
        slot_ids = torch.arange(num_slots, device=positions.device)
        scatter_index = torch.where(
            slot_valid_flat, slot_rank, maximum_edges + slot_ids
        )
        edge_buffer = torch.zeros(
            (maximum_edges + num_slots, 2),
            dtype=torch.long,
            device=positions.device,
        )
        edge_buffer.scatter_(
            0, scatter_index.unsqueeze(-1).expand(-1, 2), edge_slots
        )
        edge_index = edge_buffer[:maximum_edges].transpose(0, 1)
        edge_valid = (
            torch.arange(maximum_edges, device=positions.device) < valid_count
        )
    if return_valid_mask:
        return edge_index, edge_valid
    if positions.device.type == "cuda":
        raise ValueError("CUDA radius graphs require return_valid_mask=True")
    return edge_index[:, edge_valid]


def relative_geometry(
    positions: Tensor, headings: Tensor, edge_index: Tensor
) -> Tuple[Tensor, Tensor]:
    """Return forward and reverse [distance, bearing, relative heading] features."""

    source, target = edge_index

    def _ordered_geometry(node_i: Tensor, node_j: Tensor) -> Tensor:
        delta = positions[node_i] - positions[node_j]
        distance = torch.linalg.vector_norm(delta, dim=-1)
        bearing = wrap_angle(torch.atan2(delta[:, 1], delta[:, 0]) - headings[node_j])
        relative_heading = wrap_angle(headings[node_i] - headings[node_j])
        return torch.stack((distance, bearing, relative_heading), dim=-1)

    return _ordered_geometry(source, target), _ordered_geometry(target, source)


def maximum_spanning_forest(
    edge_index: Tensor,
    edge_weight: Tensor,
    scene_batch: Tensor,
    edge_valid: Optional[Tensor] = None,
    batch_size: Optional[int] = None,
    max_num_nodes: Optional[int] = None,
) -> OrientedForest:
    """Compute a deterministic batched Prim maximum-spanning-forest schedule."""

    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("edge_index must have shape [2, n_edge]")
    if edge_weight.shape != edge_index.shape[1:]:
        raise ValueError("edge_weight must have shape [n_edge]")
    num_nodes = scene_batch.shape[0]
    if num_nodes == 0:
        empty_long = torch.empty((0, 0), dtype=torch.long, device=edge_index.device)
        empty_bool = torch.empty((0, 0), dtype=torch.bool, device=edge_index.device)
        return OrientedForest(
            empty_long, empty_long, empty_long, empty_bool, empty_bool, empty_long
        )

    batch_size, max_num_nodes = _resolve_dense_layout(
        scene_batch, batch_size, max_num_nodes
    )
    global_nodes = torch.arange(num_nodes, device=edge_index.device)
    dense_to_global, dense_mask = _to_dense_batch_static(
        global_nodes,
        scene_batch,
        batch_size,
        max_num_nodes,
        -1,
    )
    num_scenes, max_nodes = dense_to_global.shape
    scene_counts = torch.zeros(
        num_scenes, dtype=torch.long, device=edge_index.device
    )
    scene_counts.scatter_add_(0, scene_batch, torch.ones_like(scene_batch))
    scene_starts = scene_counts.cumsum(dim=0) - scene_counts
    global_to_local = global_nodes - scene_starts[scene_batch]

    adjacency_weight = edge_weight.new_full(
        (num_scenes, max_nodes, max_nodes), -torch.inf
    )
    adjacency_edge = torch.full(
        (num_scenes, max_nodes, max_nodes),
        -1,
        dtype=torch.long,
        device=edge_index.device,
    )
    source, target = edge_index
    edge_ids = torch.arange(edge_index.shape[1], device=edge_index.device)
    if edge_valid is None:
        edge_valid = torch.ones_like(edge_weight, dtype=torch.bool)
    if edge_valid.shape != edge_weight.shape:
        raise ValueError("edge_valid must have shape [n_edge]")
    safe_source = source.clamp(0, max(num_nodes - 1, 0))
    safe_target = target.clamp(0, max(num_nodes - 1, 0))
    in_range = (
        (source >= 0) & (source < num_nodes) & (target >= 0) & (target < num_nodes)
    )
    edge_valid = edge_valid.to(torch.bool) & in_range
    same_scene = scene_batch[safe_source] == scene_batch[safe_target]
    _require_tensor_condition(
        (~edge_valid | same_scene).all(),
        "maximum_spanning_forest received a cross-scene edge",
    )
    selected_weights = torch.where(edge_valid, edge_weight, -torch.inf)
    selected_edge_ids = torch.where(edge_valid, edge_ids, -1)
    edge_scene = scene_batch[safe_source]
    local_source = global_to_local[safe_source]
    local_target = global_to_local[safe_target]
    adjacency_weight[edge_scene, local_source, local_target] = selected_weights
    adjacency_weight[edge_scene, local_target, local_source] = selected_weights
    adjacency_edge[edge_scene, local_source, local_target] = selected_edge_ids
    adjacency_edge[edge_scene, local_target, local_source] = selected_edge_ids

    nodes = torch.full_like(dense_to_global, -1)
    parents = torch.full_like(dense_to_global, -1)
    schedule_edges = torch.full_like(dense_to_global, -1)
    root_mask = torch.zeros_like(dense_mask)
    active_mask = torch.zeros_like(dense_mask)
    visited = torch.zeros_like(dense_mask)
    best_weight = edge_weight.new_full((num_scenes, max_nodes), -torch.inf)
    best_parent = torch.full_like(dense_to_global, -1)
    best_edge = torch.full_like(dense_to_global, -1)
    scene_ids = torch.arange(num_scenes, device=edge_index.device)

    for step in range(max_nodes):
        unvisited = dense_mask & ~visited
        active = unvisited.any(dim=-1)
        reachable = unvisited & (best_edge >= 0)
        has_reachable = reachable.any(dim=-1)
        connected_node = best_weight.masked_fill(~reachable, -torch.inf).argmax(dim=-1)
        component_root = unvisited.to(torch.long).argmax(dim=-1)
        chosen = torch.where(has_reachable, connected_node, component_root)

        chosen_global = dense_to_global[scene_ids, chosen]
        chosen_parent_local = best_parent[scene_ids, chosen].clamp_min(0)
        chosen_parent = dense_to_global[scene_ids, chosen_parent_local]
        chosen_edge = best_edge[scene_ids, chosen]
        is_root = active & ~has_reachable
        nodes[:, step] = torch.where(active, chosen_global, -1)
        parents[:, step] = torch.where(active & ~is_root, chosen_parent, -1)
        schedule_edges[:, step] = torch.where(active & ~is_root, chosen_edge, -1)
        root_mask[:, step] = is_root
        active_mask[:, step] = active

        previously_visited = visited[scene_ids, chosen]
        visited.scatter_(1, chosen.unsqueeze(-1), (previously_visited | active).unsqueeze(-1))
        remaining = dense_mask & ~visited
        candidate_weight = adjacency_weight[scene_ids, chosen]
        candidate_edge = adjacency_edge[scene_ids, chosen]
        candidate_parent = chosen.unsqueeze(-1).expand(-1, max_nodes)
        valid_candidate = active.unsqueeze(-1) & remaining & (candidate_edge >= 0)
        better_weight = candidate_weight > best_weight
        equal_weight = candidate_weight == best_weight
        better_parent = (best_parent < 0) | (candidate_parent < best_parent)
        equal_parent = candidate_parent == best_parent
        better_edge = (best_edge < 0) | (candidate_edge < best_edge)
        improve = valid_candidate & (
            better_weight
            | (equal_weight & better_parent)
            | (equal_weight & equal_parent & better_edge)
        )
        best_weight = torch.where(improve, candidate_weight, best_weight)
        best_parent = torch.where(improve, candidate_parent, best_parent)
        best_edge = torch.where(improve, candidate_edge, best_edge)

    return OrientedForest(
        nodes=nodes,
        parents=parents,
        edge_ids=schedule_edges,
        root_mask=root_mask,
        active_mask=active_mask,
        dense_to_global=dense_to_global,
    )


def sample_forest_categories(
    log_marginals: Tensor,
    edge_index: Tensor,
    log_couplings: Tensor,
    forest: OrientedForest,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """Sample categories from pair conditionals along an oriented forest."""

    num_nodes = log_marginals.shape[0]
    num_scenes = forest.nodes.shape[0]
    categories = torch.full(
        (num_nodes + num_scenes,),
        -1,
        dtype=torch.long,
        device=log_marginals.device,
    )
    if forest.nodes.shape[0] == 0:
        return categories[:num_nodes]

    num_scenes, num_steps = forest.nodes.shape
    scene_ids = torch.arange(num_scenes, device=log_marginals.device)
    num_categories = log_marginals.shape[-1]
    dummy_coupling = log_marginals.new_zeros((1, num_categories, num_categories))
    safe_couplings = torch.cat((log_couplings, dummy_coupling), dim=0)
    safe_source = torch.cat(
        (edge_index[0], edge_index.new_zeros((1,))), dim=0
    )
    dummy_edge = log_couplings.shape[0]
    for step in range(num_steps):
        active = forest.active_mask[:, step]
        nodes = forest.nodes[:, step].clamp_min(0)
        scatter_nodes = torch.where(active, nodes, num_nodes + scene_ids)
        parents = forest.parents[:, step].clamp_min(0)
        edge_ids = torch.where(
            forest.edge_ids[:, step] >= 0,
            forest.edge_ids[:, step],
            dummy_edge,
        )
        parent_categories = categories[parents].clamp_min(0)

        root_log_probs = log_marginals[nodes]
        edge_log_couplings = safe_couplings[edge_ids]
        forward = edge_log_couplings[scene_ids, parent_categories, :]
        reverse = edge_log_couplings[scene_ids, :, parent_categories]
        parent_is_source = safe_source[edge_ids] == parents
        conditional = torch.where(parent_is_source.unsqueeze(-1), forward, reverse)
        log_probs = torch.where(
            forest.root_mask[:, step].unsqueeze(-1), root_log_probs, conditional
        )
        log_probs = log_probs - torch.logsumexp(log_probs, dim=-1, keepdim=True)
        samples = _sample_log_prob_rows(log_probs, generator)
        categories.scatter_(0, scatter_nodes, samples)
    return categories[:num_nodes]


class SceneCopulaAdapter(nn.Module):
    """Pairwise compatibility adapter with exact-marginal forest sampling."""

    def __init__(
        self,
        hidden_dim: int,
        num_k: int = 8,
        temperature: float = 1.0,
        interaction_radius: float = 30.0,
        max_neighbors: int = 32,
        compatibility_hidden_dim: int = 256,
        score_bound: float = 2.0,
        pair_chunk_size: int = 64,
        loss_edge_chunk_size: int = 2048,
        ipf_tolerance: float = 1e-6,
        ipf_max_iterations: int = 100,
        ipf_check_every: int = 10,
        ipf_fallback_threshold: float = 1e-5,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_k = num_k
        self.temperature = temperature
        self.interaction_radius = interaction_radius
        self.max_neighbors = max_neighbors
        self.score_bound = score_bound
        self.pair_chunk_size = pair_chunk_size
        self.loss_edge_chunk_size = loss_edge_chunk_size
        self.ipf_tolerance = ipf_tolerance
        self.ipf_max_iterations = ipf_max_iterations
        self.ipf_check_every = ipf_check_every
        self.ipf_fallback_threshold = ipf_fallback_threshold

        self.tail_embedding = nn.Embedding(3, hidden_dim)
        self.relation_embedding = nn.Sequential(
            nn.Linear(3, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.compatibility = nn.Sequential(
            nn.Linear(5 * hidden_dim, compatibility_hidden_dim),
            nn.SiLU(),
            nn.Linear(compatibility_hidden_dim, 1),
        )
        nn.init.zeros_(self.compatibility[-1].weight)
        nn.init.zeros_(self.compatibility[-1].bias)
        if pair_chunk_size <= 0 or loss_edge_chunk_size <= 0:
            raise ValueError("SceneCopula chunk sizes must be positive")

    def candidate_embeddings(
        self,
        topk_indices: Tensor,
        agent_types: Tensor,
        vocabulary_embeddings: Sequence[Tensor],
    ) -> Tensor:
        if len(vocabulary_embeddings) != 3:
            raise ValueError(
                "vocabulary_embeddings must contain vehicle, pedestrian and cyclist tables"
            )
        _require_tensor_condition(
            ((agent_types >= 0) & (agent_types < 3)).all(),
            "agent_types must contain only vehicle, pedestrian and cyclist ids",
        )
        candidates = vocabulary_embeddings[0][topk_indices]
        for agent_type, vocabulary in enumerate(vocabulary_embeddings[1:], start=1):
            type_candidates = vocabulary[topk_indices]
            type_mask = (agent_types == agent_type).view(-1, 1, 1)
            candidates = torch.where(type_mask, type_candidates, candidates)
        tail = self.tail_embedding(agent_types.long()).unsqueeze(1)
        return torch.cat((candidates.detach(), tail), dim=1)

    def _ordered_compatibility(
        self,
        hidden_i: Tensor,
        hidden_j: Tensor,
        candidates_i: Tensor,
        candidates_j: Tensor,
        relation: Tensor,
    ) -> Tensor:
        num_edge, num_category = candidates_i.shape[:2]
        outputs = []
        for start in range(0, num_edge, self.pair_chunk_size):
            stop = min(start + self.pair_chunk_size, num_edge)
            chunk_size = stop - start
            shape = (chunk_size, num_category, num_category, self.hidden_dim)
            pair_features = torch.cat(
                (
                    hidden_i[start:stop, None, None].expand(shape),
                    hidden_j[start:stop, None, None].expand(shape),
                    candidates_i[start:stop, :, None].expand(shape),
                    candidates_j[start:stop, None, :].expand(shape),
                    relation[start:stop, None, None].expand(shape),
                ),
                dim=-1,
            )
            outputs.append(self.compatibility(pair_features).squeeze(-1))
        if not outputs:
            return candidates_i.new_empty((0, num_category, num_category))
        return torch.cat(outputs, dim=0)

    def compatibility_scores(
        self,
        hidden: Tensor,
        candidate_embeddings: Tensor,
        positions: Tensor,
        headings: Tensor,
        edge_index: Tensor,
    ) -> Tensor:
        source, target = edge_index
        relation_forward, relation_reverse = relative_geometry(
            positions.detach(), headings.detach(), edge_index
        )
        relation_forward = self.relation_embedding(relation_forward)
        relation_reverse = self.relation_embedding(relation_reverse)
        score_forward = self._ordered_compatibility(
            hidden[source].detach(),
            hidden[target].detach(),
            candidate_embeddings[source],
            candidate_embeddings[target],
            relation_forward,
        )
        score_reverse = self._ordered_compatibility(
            hidden[target].detach(),
            hidden[source].detach(),
            candidate_embeddings[target],
            candidate_embeddings[source],
            relation_reverse,
        ).transpose(-1, -2)
        return self.score_bound * torch.tanh(0.5 * (score_forward + score_reverse))

    def edge_couplings(
        self,
        distribution: TopKTailDistribution,
        hidden: Tensor,
        candidate_embeddings: Tensor,
        positions: Tensor,
        headings: Tensor,
        edge_index: Tensor,
        edge_valid: Optional[Tensor] = None,
    ) -> Tuple[IPFResult, Tensor]:
        source, target = edge_index
        scores = self.compatibility_scores(
            hidden, candidate_embeddings, positions, headings, edge_index
        )
        if edge_valid is not None:
            scores = torch.where(edge_valid[:, None, None], scores, 0.0)
        result = log_ipf(
            distribution.log_marginals[source],
            distribution.log_marginals[target],
            scores,
            tolerance=self.ipf_tolerance,
            max_iterations=self.ipf_max_iterations,
            check_every=self.ipf_check_every,
            fallback_threshold=self.ipf_fallback_threshold,
        )
        return result, scores

    def sequence_pair_loss(
        self,
        hidden: Tensor,
        logits: Tensor,
        target_tokens: Tensor,
        positions: Tensor,
        headings: Tensor,
        scene_batch: Tensor,
        valid: Tensor,
        agent_types: Tensor,
        vocabulary_embeddings: Sequence[Tensor],
        train_mask: Optional[Tensor] = None,
        num_scenes: Optional[int] = None,
        max_agents_per_scene: Optional[int] = None,
    ) -> Dict[str, Tensor]:
        """Compute equally weighted pair NLL over a teacher-forced sequence."""

        if hidden.ndim != 3 or logits.ndim != 3:
            raise ValueError("hidden and logits must have shape [n_agent, n_step, ...]")
        n_agent, n_step = hidden.shape[:2]
        zero_loss = sum(parameter.sum() * 0.0 for parameter in self.parameters())
        vocabularies = tuple(vocabulary.detach() for vocabulary in vocabulary_embeddings)

        def _step_major(tensor: Tensor) -> Tensor:
            return tensor.transpose(0, 1).reshape(n_agent * n_step, *tensor.shape[2:])

        hidden_flat = _step_major(hidden)
        logits_flat = _step_major(logits).detach()
        targets_flat = _step_major(target_tokens)
        positions_flat = _step_major(positions)
        headings_flat = _step_major(headings)
        valid_flat = _step_major(valid).to(torch.bool)
        if train_mask is not None:
            valid_flat = valid_flat & train_mask.unsqueeze(0).expand(
                n_step, -1
            ).reshape(-1)

        num_scenes, max_agents_per_scene = _resolve_dense_layout(
            scene_batch, num_scenes, max_agents_per_scene
        )
        step_offsets = torch.arange(n_step, device=scene_batch.device) * num_scenes
        scene_step_batch = (
            scene_batch.unsqueeze(0) + step_offsets.unsqueeze(1)
        ).reshape(-1)
        types_flat = agent_types.unsqueeze(0).expand(n_step, -1).reshape(-1)

        distribution = build_topk_tail_distribution(
            logits_flat, self.num_k, self.temperature
        )
        target_category, in_topk = map_tokens_to_categories(
            distribution.topk_indices, targets_flat
        )
        coverage_numerator = (in_topk & valid_flat).sum()
        coverage_denominator = valid_flat.sum()
        edge_index, edge_valid = build_radius_edges(
            positions_flat,
            scene_step_batch,
            valid_flat,
            self.interaction_radius,
            self.max_neighbors,
            batch_size=num_scenes * n_step,
            max_num_nodes=max_agents_per_scene,
            return_valid_mask=True,
        )
        candidates = self.candidate_embeddings(
            distribution.topk_indices, types_flat, vocabularies
        )
        source, target = edge_index
        independent_log_prob = (
            distribution.log_marginals[source, target_category[source]]
            + distribution.log_marginals[target, target_category[target]]
        )
        loss_sum = zero_loss
        independent_nll_sum = -(independent_log_prob * edge_valid).sum()
        pair_count = edge_valid.sum()
        fallback_count = logits.new_zeros((), dtype=torch.long)
        maximum_error = logits.new_zeros(())

        def _chunk_objective(chunk_edges: Tensor, chunk_valid: Tensor):
            chunk_result, _ = self.edge_couplings(
                distribution,
                hidden_flat,
                candidates,
                positions_flat,
                headings_flat,
                chunk_edges,
                chunk_valid,
            )
            chunk_source, chunk_target = chunk_edges
            chunk_ids = torch.arange(
                chunk_edges.shape[1], device=chunk_edges.device
            )
            chunk_edge_loss = -chunk_result.log_coupling[
                chunk_ids,
                target_category[chunk_source],
                target_category[chunk_target],
            ]
            chunk_loss = (chunk_edge_loss * chunk_valid).sum()
            chunk_fallback = (
                chunk_result.fallback_mask & chunk_valid
            ).sum().detach()
            chunk_maximum_error = torch.where(
                chunk_valid,
                chunk_result.marginal_error.detach(),
                0.0,
            ).amax()
            return chunk_loss, chunk_fallback, chunk_maximum_error

        for start in range(0, edge_index.shape[1], self.loss_edge_chunk_size):
            stop = min(start + self.loss_edge_chunk_size, edge_index.shape[1])
            chunk_edges = edge_index[:, start:stop]
            chunk_valid = edge_valid[start:stop]
            if torch.is_grad_enabled():
                chunk_loss, chunk_fallback, chunk_error = checkpoint(
                    _chunk_objective,
                    chunk_edges,
                    chunk_valid,
                    use_reentrant=False,
                )
            else:
                chunk_loss, chunk_fallback, chunk_error = _chunk_objective(
                    chunk_edges, chunk_valid
                )
            loss_sum = loss_sum + chunk_loss
            fallback_count = fallback_count + chunk_fallback
            maximum_error = torch.maximum(maximum_error, chunk_error)

        denominator = pair_count.clamp_min(1).to(logits.dtype)
        loss = loss_sum / denominator
        independent_loss = independent_nll_sum / denominator
        coverage = coverage_numerator.to(logits.dtype) / coverage_denominator.clamp_min(
            1
        ).to(logits.dtype)
        return {
            "loss": loss,
            "loss_sum": loss_sum,
            "independent_nll_sum": independent_nll_sum,
            "independent_loss": independent_loss,
            "pair_nll_gain": independent_loss - loss,
            "pair_count": pair_count,
            "topk_label_count": coverage_numerator,
            "valid_label_count": coverage_denominator,
            "topk_coverage": coverage,
            "tail_label_rate": 1.0 - coverage,
            "max_marginal_error": maximum_error,
            "fallback_count": fallback_count,
        }

    @torch.no_grad()
    def sample(
        self,
        logits: Tensor,
        hidden: Tensor,
        positions: Tensor,
        headings: Tensor,
        scene_batch: Tensor,
        valid: Tensor,
        agent_types: Tensor,
        vocabulary_embeddings: Sequence[Tensor],
        generator: Optional[torch.Generator] = None,
        num_scenes: Optional[int] = None,
        max_agents_per_scene: Optional[int] = None,
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        num_scenes, max_agents_per_scene = _resolve_dense_layout(
            scene_batch, num_scenes, max_agents_per_scene
        )
        distribution = build_topk_tail_distribution(
            logits.detach(), self.num_k, self.temperature
        )
        edge_index, edge_valid = build_radius_edges(
            positions,
            scene_batch,
            valid,
            self.interaction_radius,
            self.max_neighbors,
            batch_size=num_scenes,
            max_num_nodes=max_agents_per_scene,
            return_valid_mask=True,
        )
        fallback_count = logits.new_zeros((), dtype=torch.long)
        maximum_error = logits.new_zeros(())
        candidates = self.candidate_embeddings(
            distribution.topk_indices, agent_types, vocabulary_embeddings
        )
        ipf_result, _ = self.edge_couplings(
            distribution,
            hidden,
            candidates,
            positions,
            headings,
            edge_index,
            edge_valid,
        )
        source, target = edge_index
        mutual_information = coupling_mutual_information(
            ipf_result.log_coupling,
            distribution.log_marginals[source],
            distribution.log_marginals[target],
        )
        forest = maximum_spanning_forest(
            edge_index,
            mutual_information,
            scene_batch,
            edge_valid=edge_valid,
            batch_size=num_scenes,
            max_num_nodes=max_agents_per_scene,
        )
        categories = sample_forest_categories(
            distribution.log_marginals,
            edge_index,
            ipf_result.log_coupling,
            forest,
            generator,
        )
        fallback_count = (ipf_result.fallback_mask & edge_valid).sum()
        maximum_error = torch.cat(
            (
                torch.where(edge_valid, ipf_result.marginal_error, 0.0),
                maximum_error.unsqueeze(0),
            )
        ).max()
        token_indices = resolve_categories_to_tokens(
            categories, distribution, generator
        )
        valid_bool = valid.to(torch.bool)
        return token_indices, {
            "edge_count": edge_valid.sum(),
            "tail_sample_count": ((categories == self.num_k) & valid_bool).sum(),
            "valid_sample_count": valid_bool.sum(),
            "max_marginal_error": maximum_error,
            "fallback_count": fallback_count,
        }
