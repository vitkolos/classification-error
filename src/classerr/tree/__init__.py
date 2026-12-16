import torch
import torch.nn.functional as F
import tqdm

import classerr.trainable
import classerr.utils
from classerr.utils import len_ds
from classerr.tree.building import BuildingNode


class Node:
    def __init__(self, building_node: BuildingNode):
        self.is_leaf = False
        self.output_shape = building_node.output_shape

        # inner nodes
        self.decision_weight = building_node.decision_weight
        self.decision_bias = building_node.decision_bias
        self.children: list[Node] = []

        # leaves
        self.input_weight: torch.Tensor | None = None
        self.input_bias: torch.Tensor | None = None

        if building_node.children:
            self.children = [Node(child) for child in building_node.children]
        else:
            self.is_leaf = True
            self.input_weight = building_node.input_weight[-1].clone()
            self.input_bias = building_node.input_bias_init[-1] + building_node.input_bias_addit[-1]

    def __call__(self, xs: torch.Tensor) -> torch.Tensor:
        if xs.shape[0] != 1:
            raise classerr.utils.AppError("batch size has to be one")

        if self.is_leaf:
            assert self.input_weight is not None and self.input_bias is not None and self.output_shape is not None
            return F.linear(xs.flatten(1), self.input_weight, self.input_bias).reshape(self.output_shape)

        assert self.decision_weight is not None and self.decision_bias is not None
        branch = F.linear(xs.flatten(1), self.decision_weight, self.decision_bias).argmax(dim=1)
        branch_idx = int(branch)
        return self.children[branch_idx](xs)


class Tree:
    def __init__(self, building_root: BuildingNode):
        self.root = Node(building_root)

    def __call__(self, xs: torch.Tensor) -> torch.Tensor:
        return self.root(xs)

    def quality(self, metric_fn, dataset: classerr.utils.Dataset, metadata: classerr.utils.Metadata) -> float:
        loader = torch.utils.data.DataLoader(dataset, batch_size=1)
        metric_fn.reset()

        for X, y in classerr.utils.progress(loader):
            pred = self(X)
            metric_fn.update(pred, y)

        return metric_fn.compute().item() * metadata.error_scaling


def build_tree(
    model: classerr.trainable.TrainableModel,
    dataset: classerr.utils.Dataset,
    metadata: classerr.utils.Metadata,
    max_len: int = 100,
) -> Tree:
    used_length = min(len_ds(dataset), max_len)
    building_root = BuildingNode(dataset, model.layers, model.batch_size, torch.arange(used_length))
    stack = [building_root]

    with tqdm.tqdm(total=used_length-1) as pbar:  # to split N items, we will make at most N-1 splits
        while stack:
            node = stack.pop()
            node.build()

            if node.children:
                stack.extend(reversed(node.children))
                pbar.update(1)

    tree = Tree(building_root)
    loader = torch.utils.data.DataLoader(building_root.subset, batch_size=1)

    for inputs, _ in classerr.utils.progress(loader):
        torch.testing.assert_close(tree(inputs), model(inputs), rtol=1e-4, atol=1e-4)

    print(f"tree build using {used_length} input points")
    print(f"{model.metric_name} for {len_ds(dataset)} input points:", tree.quality(model.metric_fn, dataset, metadata))

    return tree
