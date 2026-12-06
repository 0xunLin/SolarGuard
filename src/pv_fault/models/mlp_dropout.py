"""Fully connected and Uniform Dropout 3-hidden-layer tanh MLPs (Section IV-A & V)."""

from __future__ import annotations

import torch
import torch.nn as nn


class FaultClassifierMLP(nn.Module):
    """3-hidden-layer MLP with configurable width, activation, and uniform dropout."""

    def __init__(
        self,
        input_dim: int = 9,
        hidden_dim: int = 50,
        num_classes: int = 5,
        num_hidden_layers: int = 3,
        activation: str = "tanh",
        dropout_p: float = 0.0,
    ) -> None:
        super().__init__()
        act_name = activation.lower()
        if act_name == "tanh":
            act_cls: type[nn.Module] = nn.Tanh
        elif act_name == "relu":
            act_cls = nn.ReLU
        elif act_name == "sigmoid":
            act_cls = nn.Sigmoid
        else:
            raise ValueError(f"Unsupported activation: {activation}")

        layers: list[nn.Module] = []
        in_features = input_dim
        for _ in range(num_hidden_layers):
            layers.append(nn.Linear(in_features, hidden_dim))
            layers.append(act_cls())
            if dropout_p > 0.0:
                layers.append(nn.Dropout(p=dropout_p))
            in_features = hidden_dim
        layers.append(nn.Linear(in_features, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
