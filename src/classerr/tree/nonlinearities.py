from typing import Protocol

import torch
from torch import nn
import torch.nn.functional as F


class Nonlinearity(Protocol):
    def __init__(self, module: nn.Module, xs: torch.Tensor): ...

    @property
    def num_branches(self) -> int: ...

    @property
    def num_neurons(self) -> int: ...

    def get_activity_update(self, xs: torch.Tensor) -> torch.Tensor: ...

    def get_reduction_indices(
        self, neurons_indices: torch.Tensor, reducible: torch.Tensor, argmaxima: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """returns linear_out_idx, linear_in_idx"""
        ...

    def next_mask_to_enabled_inputs(self, next_mask: torch.Tensor, input_shape: torch.Size) -> torch.Tensor: ...

    def disconnected_inputs_to_neurons(
        self, disconnected_indices: torch.Tensor, input_shape: torch.Size
    ) -> torch.Tensor: ...

    def get_criterion(
        self, neuron: torch.Tensor, layer_w: torch.Tensor, layer_bi: torch.Tensor, layer_ba: torch.Tensor, layer_active: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """returned decision_weight and decision_bias should be copies, not views"""
        ...


class ReLU:
    """linear branch is on the left, zero branch is on the right"""

    def __init__(self, module: nn.ReLU, xs: torch.Tensor):
        self.module = module
        self.num_branches = 2
        self.num_neurons = xs[0].numel()

    def get_activity_update(self, xs: torch.Tensor) -> torch.Tensor:
        relu_linear = xs.flatten(1) >= 0
        relu_linear_num = relu_linear.sum(dim=0)
        relu_zero_num = len(xs)-relu_linear_num
        return torch.stack((relu_linear_num, relu_zero_num), dim=1)

    def get_reduction_indices(
        self, neurons_indices: torch.Tensor, reducible: torch.Tensor, argmaxima: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        linear_out_idx = neurons_indices[reducible & (argmaxima == 0)]
        linear_in_idx = linear_out_idx
        return linear_out_idx, linear_in_idx

    def next_mask_to_enabled_inputs(self, next_mask: torch.Tensor, input_shape: torch.Size):
        return next_mask

    def disconnected_inputs_to_neurons(self, disconnected_indices: torch.Tensor, input_shape: torch.Size) -> torch.Tensor:
        return disconnected_indices

    def get_criterion(
        self, neuron: torch.Tensor, layer_w: torch.Tensor, layer_bi: torch.Tensor, layer_ba: torch.Tensor, layer_active: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        weight = layer_w[neuron]
        bias = layer_bi[neuron] + layer_ba[neuron]
        decision_weight = torch.stack((weight, torch.zeros_like(weight)))
        decision_bias = torch.stack((bias, torch.zeros_like(bias)))
        return decision_weight, decision_bias


class MaxPool2d:
    def __init__(self, module: nn.MaxPool2d, xs: torch.Tensor):
        self.maxpool = module
        _, C, H, W = xs.shape
        idx_grid = torch.arange(C * H * W).float().reshape(1, C, H, W)
        idx_patches = F.unfold(
            idx_grid,
            self.maxpool.kernel_size,
            self.maxpool.dilation,
            self.maxpool.padding,
            self.maxpool.stride,
        ).long()
        self.num_branches = idx_patches.shape[1] // C
        self.idx_map = (
            idx_patches.squeeze(0)  # [C * num_branches, L]
            .unflatten(0, (C, self.num_branches))  # [C, num_branches, L]
            .movedim(1, -1)  # [C, L, num_branches]
            .flatten(0, 1)  # [C * L, num_branches]
        )
        self.num_neurons = self.idx_map.shape[0]

    def get_activity_update(self, xs: torch.Tensor) -> torch.Tensor:
        patches = F.unfold(xs, self.maxpool.kernel_size, self.maxpool.dilation,
                           self.maxpool.padding, self.maxpool.stride)
        windows = patches.unflatten(1, (xs.shape[1], self.num_branches))  # [N, C, B, L]
        argmax_idx = windows.argmax(dim=2).flatten(1)  # [N, C*L]
        return F.one_hot(argmax_idx, num_classes=self.num_branches).sum(dim=0)

    def get_reduction_indices(
        self, neurons_indices: torch.Tensor, reducible: torch.Tensor, argmaxima: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        linear_out_idx = neurons_indices[reducible]
        linear_in_idx = self.idx_map[linear_out_idx, argmaxima[reducible]]
        return linear_out_idx, linear_in_idx

    def next_mask_to_enabled_inputs(self, next_mask: torch.Tensor, input_shape: torch.Size):
        ks = self.maxpool.kernel_size
        k_size = (ks, ks) if isinstance(ks, int) else ks
        weight = torch.ones((1, 1, *k_size))
        # transpose(0, 1) allows us to allocate weight tensor with just a single channel
        enabled_outputs = next_mask.transpose(0, 1).float()  # [C, 1, H, W]
        enabled_inputs = F.conv_transpose2d(
            enabled_outputs,
            weight,
            stride=self.maxpool.stride,
            padding=self.maxpool.padding,
            dilation=self.maxpool.dilation,
        ).transpose(0, 1)
        height, width = input_shape[2:]
        enabled_inputs = enabled_inputs[:, :, :height, :width] > 0  # crop if necessary and convert to bool
        return enabled_inputs

    def disconnected_inputs_to_neurons(self, disconnected_indices: torch.Tensor, input_shape: torch.Size) -> torch.Tensor:
        reconstructed_mask = torch.zeros(input_shape, dtype=torch.bool)
        reconstructed_mask.view(-1)[disconnected_indices] = True
        reconstructed_mask = (-self.maxpool(-reconstructed_mask.float())).bool()  # conjunction
        disconnected_indices = reconstructed_mask.flatten().nonzero(as_tuple=True)[0]
        return disconnected_indices

    def get_criterion(
        self, neuron: torch.Tensor, layer_w: torch.Tensor, layer_bi: torch.Tensor, layer_ba: torch.Tensor, layer_active: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        in_index = self.idx_map[neuron]
        decision_weight = layer_w[in_index]
        decision_bias = layer_bi[in_index] + layer_ba[in_index]
        active = layer_active[neuron] > 0
        return decision_weight[active], decision_bias[active]


LAYERS_NONLINEAR_TYPES: dict[type[nn.Module], type[Nonlinearity]] = {
    nn.ReLU: ReLU,
    nn.MaxPool2d: MaxPool2d,
}
