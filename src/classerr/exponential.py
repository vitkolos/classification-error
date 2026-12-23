import functools
import typing

import numpy as np
import torch
from torch import nn


class ExpParams(typing.NamedTuple):
    xmin: float
    xmax: float
    num_internal: int


@torch.no_grad()
def create_sum_exp_net(model: nn.Module, num_classes: int, target: int, exp_params: ExpParams) -> nn.Module:
    subtraction = nn.Linear(num_classes, num_classes-1, bias=False)
    rows = torch.arange(num_classes-1)
    other_indices = [k for k in range(num_classes) if k != target]
    subtraction.weight.zero_()
    subtraction.weight[rows, other_indices] = 1.0
    subtraction.weight[rows, target] = -1.0

    exp_layers = approximate_exponential_piecewise(exp_params)
    exp_multistream = exp_approx_to_multistream(exp_layers)
    setattr(exp_multistream, 'track_input', 'exp')  # input tracked by neurons.collect, later retrieved

    summation = nn.Linear(num_classes-1, 1, bias=False)
    summation.weight.fill_(1.0)

    return nn.Sequential(
        model,  # num_classes outputs
        subtraction,  # num_classes-1 outputs
        exp_multistream,  # num_classes-1 outputs
        summation,  # 1 output
    )


def approximate_exponential_piecewise(params: ExpParams) -> nn.Sequential:
    points_np = find_points(params.xmin, params.xmax, params.num_internal)
    points = torch.from_numpy(points_np).to(dtype=torch.get_default_dtype())
    layers = construct_piecewise_layers(points)
    return layers


@torch.no_grad()
def exp_approx_to_multistream(exp_layers: nn.Sequential) -> nn.Sequential:
    l1, relu, l2 = exp_layers
    assert isinstance(l1, nn.Linear) and isinstance(l2, nn.Linear)
    hidden = l1.out_features

    conv1 = nn.Conv1d(1, hidden, kernel_size=1)
    conv2 = nn.Conv1d(hidden, 1, kernel_size=1)
    assert conv1.bias is not None and conv2.bias is not None

    conv1.weight.copy_(l1.weight.unsqueeze(-1))
    conv1.bias.copy_(l1.bias)
    conv2.weight.copy_(l2.weight.unsqueeze(-1))
    conv2.bias.copy_(l2.bias)

    return nn.Sequential(
        nn.Unflatten(1, (1, -1)),  # (B, k) -> (B, 1, k)
        conv1,
        relu,
        conv2,
        nn.Flatten(1),             # (B, 1, k) -> (B, k)
    )


@torch.no_grad()
def construct_piecewise_layers(points: torch.Tensor) -> nn.Sequential:
    """we construct N(x) = z[0] + sum_{i=0}^{r} R(m[i]*x + b[i] - z[i]) - sum_{i=0}^{r-1} R(m[i]*x + b[i] - z[i+1])"""
    a = points
    z = torch.exp(a)
    r = len(a) - 2

    hidden_layer = nn.Linear(1, 2*r+1)
    output_layer = nn.Linear(2*r+1, 1)
    offset = r+1

    output_layer.bias[0] = z[0]

    for i in range(r+1):
        m = (z[i+1] - z[i]) / (a[i+1] - a[i])
        b = (a[i+1]*z[i] - a[i]*z[i+1]) / (a[i+1] - a[i])

        # first sum from i=0 to r
        output_layer.weight[0, i] = +1.0
        hidden_layer.weight[i, 0] = m
        hidden_layer.bias[i] = b - z[i]

        # second sum from i=0 to r-1
        if i < r:
            output_layer.weight[0, offset+i] = -1.0
            hidden_layer.weight[offset+i, 0] = m
            hidden_layer.bias[offset+i] = b - z[i+1]

    return nn.Sequential(hidden_layer, nn.ReLU(), output_layer)


@functools.lru_cache
def find_points(xmin: float, xmax: float, num_internal: int, tol: float = 1e-6, max_epochs: int = 1000) -> np.ndarray:
    r = num_internal
    a = np.linspace(xmin, xmax, r + 2)

    for _ in range(max_epochs):
        max_change = 0.0

        for i in range(1, r + 1):
            old_val = a[i]
            new_val = np.log((np.exp(a[i + 1]) - np.exp(a[i - 1])) / (a[i + 1] - a[i - 1]))
            a[i] = new_val
            diff = abs(new_val - old_val)

            if diff > max_change:
                max_change = diff

        if max_change < tol:
            break

    return a


def plot_exp(params: ExpParams, plot_limits: tuple[int, int], extra_points: list[torch.Tensor] | None = None):
    import matplotlib.pyplot as plt

    points_np = find_points(params.xmin, params.xmax, params.num_internal)
    points = torch.from_numpy(points_np).to(dtype=torch.get_default_dtype())
    exp_approx = construct_piecewise_layers(points)

    start, stop = plot_limits
    x = torch.linspace(start, stop, 10000)

    y_exact = torch.exp(x)
    y_approx = exp_approx(x.unsqueeze(1)).detach().flatten()

    plt.plot(x, y_exact, label='exp(x)', color='blue')
    plt.plot(x, y_approx, label='piecewise linear N(x)', color='red')

    if extra_points is not None:
        for xs in extra_points:
            y_approx_points = exp_approx(xs.reshape(-1, 1)).detach().flatten()
            plt.scatter(xs, y_approx_points)

    plt.title('Piecewise linear approximation of exp(x)')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend()
    plt.grid()
    plt.show()


if __name__ == "__main__":
    params = ExpParams(-5, 5, 14)
    plot_limits = (-1, 3)
    plot_exp(params, plot_limits)
