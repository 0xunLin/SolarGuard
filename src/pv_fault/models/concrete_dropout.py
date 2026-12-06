"""Concrete Dropout layer and 3-hidden-layer classifier (Gal et al. 2017, Sec IV-B)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class ConcreteDropout(nn.Module):
    """Concrete Dropout wrapper learning per-layer dropout probability p via Gumbel-Softmax."""

    def __init__(
        self,
        layer: nn.Linear,
        weight_regularizer: float = 1e-4,
        dropout_regularizer: float = 1e-4,
        init_min: float = 0.03,
        init_max: float = 0.10,
        temperature: float = 0.1,
    ) -> None:
        super().__init__()
        self.layer = layer
        self.weight_regularizer = float(weight_regularizer)
        self.dropout_regularizer = float(dropout_regularizer)
        self.temperature = float(temperature)

        init_p = float(torch.empty(1).uniform_(init_min, init_max).item())
        init_logit = math.log(init_p) - math.log(1.0 - init_p)
        self.p_logit = nn.Parameter(torch.tensor([init_logit], dtype=torch.float32))

    @property
    def dropout_prob(self) -> torch.Tensor:
        return torch.sigmoid(self.p_logit)

    def _concrete_dropout(self, x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        p_clamped = torch.clamp(p, eps, 1.0 - eps)
        u = torch.empty_like(x).uniform_(eps, 1.0 - eps)
        drop_logits = (self.p_logit + torch.logit(u)) / self.temperature
        drop_prob = torch.sigmoid(drop_logits)
        return (x * (1.0 - drop_prob)) / (1.0 - p_clamped)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            x_dropped = self._concrete_dropout(x, self.dropout_prob)
            return self.layer(x_dropped)
        return self.layer(x)

    def regularization_loss(self) -> torch.Tensor:
        """Variational KL weight + Bernoulli entropy regularizer (Gal et al., Eq. 3)."""
        eps = 1e-7
        p = torch.clamp(self.dropout_prob, eps, 1.0 - eps)
        kernel = self.layer.weight
        input_dim = kernel.shape[1]

        weight_reg = self.weight_regularizer * torch.sum(kernel ** 2) / (1.0 - p)
        entropy = -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p))
        dropout_reg = -self.dropout_regularizer * float(input_dim) * entropy
        return (weight_reg + dropout_reg).squeeze()


class ConcreteDropoutMLP(nn.Module):
    """3-hidden-layer tanh MLP with learnable Concrete Dropout on hidden activations."""

    def __init__(
        self,
        input_dim: int = 9,
        hidden_dim: int = 50,
        num_classes: int = 5,
        num_hidden_layers: int = 3,
        weight_regularizer: float = 1e-4,
        dropout_regularizer: float = 1e-4,
        init_min: float = 0.03,
        init_max: float = 0.10,
        temperature: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_layer = nn.Linear(input_dim, hidden_dim)
        self.activation = nn.Tanh()

        # Apply Concrete Dropout before hidden layers 2..L and the output layer
        # (matching standard dropout placement after each hidden tanh activation).
        cd_layers: list[ConcreteDropout] = []
        for _ in range(num_hidden_layers - 1):
            cd_layers.append(
                ConcreteDropout(
                    nn.Linear(hidden_dim, hidden_dim),
                    weight_regularizer=weight_regularizer,
                    dropout_regularizer=dropout_regularizer,
                    init_min=init_min,
                    init_max=init_max,
                    temperature=temperature,
                )
            )
        self.hidden_cd_layers = nn.ModuleList(cd_layers)
        self.output_cd_layer = ConcreteDropout(
            nn.Linear(hidden_dim, num_classes),
            weight_regularizer=weight_regularizer,
            dropout_regularizer=dropout_regularizer,
            init_min=init_min,
            init_max=init_max,
            temperature=temperature,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.activation(self.input_layer(x))
        for cd_layer in self.hidden_cd_layers:
            h = self.activation(cd_layer(h))
        return self.output_cd_layer(h)

    def regularization_loss(self) -> torch.Tensor:
        reg = self.output_cd_layer.regularization_loss()
        for cd_layer in self.hidden_cd_layers:
            reg = reg + cd_layer.regularization_loss()
        return reg

    def learned_dropout_probs(self) -> list[float]:
        probs = [float(cd.dropout_prob.item()) for cd in self.hidden_cd_layers]
        probs.append(float(self.output_cd_layer.dropout_prob.item()))
        return probs
