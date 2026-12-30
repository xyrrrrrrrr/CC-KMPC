"""Smooth, bias-free Koopman predictors and the manuscript covariance heads."""

import numpy as np
from scipy.special import expit
import torch
from torch import nn
from torch.nn import functional as F


def mlp(n, hidden, out):
    layers = []
    for width in hidden:
        layers.extend((nn.Linear(n, width), nn.Tanh()))
        n = width
    layers.append(nn.Linear(n, out))
    return nn.Sequential(*layers)


def forward_jacobian(net, x):
    """Analytical chain rule, retaining the graph for joint NLL training."""
    jac = torch.eye(x.shape[-1], dtype=x.dtype, device=x.device)
    value = x
    for layer in net:
        if isinstance(layer, nn.Linear):
            jac = layer.weight @ jac
            value = layer(value)
        elif isinstance(layer, nn.Tanh):
            value = value.tanh()
            jac = (1 - value.square()).unsqueeze(-1) * jac
        else:
            raise TypeError("Only explicitly implemented smooth layers are supported")
    return value, jac


class MeanModel(nn.Module):
    def __init__(self, n=2, m=1, h=22, mode="control-lifted", hidden=(64, 64),
                 gate_bounds=(0.5, 2.0)):
        super().__init__()
        self.n, self.m, self.h, self.mode = n, m, h, mode
        self.gate_bounds = tuple(gate_bounds)
        self.encoder = mlp(n, hidden, h - n)
        self.A = nn.Linear(h, h, bias=False)
        self.B = nn.Parameter(torch.zeros(h, m))
        if mode == "bilinear":
            self.Btilde = nn.Parameter(torch.zeros(m, h, h))
        elif mode == "control-lifted":
            self.gate = mlp(n, hidden, m)
        elif mode != "linear":
            raise ValueError(mode)
        with torch.no_grad():
            self.A.weight.copy_(torch.eye(h))
            if mode == "control-lifted":
                self.gate[-1].weight.zero_()
                midpoint_logit = np.log((1 - gate_bounds[0]) / (gate_bounds[1] - 1))
                self.gate[-1].bias.fill_(midpoint_logit)

    def lift(self, x):
        return torch.cat((x, self.encoder(x)), dim=-1)

    def jacobian(self, x):
        return forward_jacobian(self.encoder, x)[1]

    def gains(self, x):
        lo, hi = self.gate_bounds
        return lo + (hi - lo) * self.gate(x).sigmoid()

    def coupling(self, z):
        if self.mode == "bilinear":
            return self.B + torch.einsum("mij,...j->...im", self.Btilde, z)
        return self.B.expand(*z.shape[:-1], self.h, self.m)

    def forward(self, z, u):
        effective = u * self.gains(z[..., :self.n]) if self.mode == "control-lifted" else u
        return self.A(z) + (self.coupling(z) @ effective.unsqueeze(-1)).squeeze(-1)

    def operator_penalty(self):
        penalty = self.A.weight.square().sum() + self.B.square().sum()
        if self.mode == "bilinear":
            penalty = penalty + self.Btilde.square().sum()
        return penalty

    def mean_loss(self, x, u, y, regularization):
        error = self(self.lift(x), u) - self.lift(y)
        return error.square().sum(-1).mean() + regularization * self.operator_penalty()

    def specification(self):
        return dict(n=self.n, m=self.m, h=self.h, mode=self.mode,
                    hidden=[layer.out_features for layer in self.encoder[:-1]
                            if isinstance(layer, nn.Linear)], gate_bounds=self.gate_bounds)


class CovarianceHead(nn.Module):
    def __init__(self, model, kind="JacBlock", hidden=(64, 64), floors=(1e-8, 1e-10)):
        super().__init__()
        self.n, self.h, self.kind = model.n, model.h, kind
        self.floors = tuple(floors)
        output = self.h * (self.h + 1) // 2 if kind == "BB-Chol" else self.h
        self.net = mlp(model.h + model.m, hidden, output)
        with torch.no_grad():
            self.net[-1].weight.mul_(0.01)
            self.net[-1].bias.fill_(-7)
            if kind == "BB-Chol":
                self.net[-1].bias.zero_()
                row, col = torch.tril_indices(self.h, self.h)
                self.net[-1].bias[row == col] = -7
        self.register_buffer("tril_rows", torch.tril_indices(self.h, self.h)[0])
        self.register_buffer("tril_cols", torch.tril_indices(self.h, self.h)[1])

    def raw(self, z, u):
        return self.net(torch.cat((z, u), dim=-1))

    def diagonal(self, z, u):
        raw = self.raw(z, u)
        floor = raw.new_tensor([self.floors[0]] * self.n
                               + [self.floors[1]] * (self.h - self.n))
        return F.softplus(raw) + floor

    def cholesky(self, z, u):
        raw = self.raw(z, u)
        factor = raw.new_zeros((*raw.shape[:-1], self.h, self.h))
        factor[..., self.tril_rows, self.tril_cols] = raw
        diagonal = factor.diagonal(dim1=-2, dim2=-1)
        positive = (F.softplus(diagonal) + self.floors[1]).sqrt()
        return torch.tril(factor, diagonal=-1) + torch.diag_embed(positive)

    def nll(self, residual, z, u, jacobian):
        if self.kind == "BB-Chol":
            chol = self.cholesky(z, u)
            whitened = torch.linalg.solve_triangular(chol, residual.unsqueeze(-1), upper=False)
            return 0.5 * (whitened.square().sum((-1, -2))
                          + 2 * chol.diagonal(dim1=-2, dim2=-1).log().sum(-1))
        values = self.diagonal(z, u)
        error = residual
        if self.kind == "JacBlock":
            physical = residual[..., :self.n]
            off = residual[..., self.n:] - (jacobian @ physical.unsqueeze(-1)).squeeze(-1)
            error = torch.cat((physical, off), dim=-1)
        return 0.5 * (error.square() / values + values.log()).sum(-1)


def numpy_layers(net):
    result = []
    for layer in net:
        if isinstance(layer, nn.Linear):
            result.append((layer.weight.detach().cpu().double().numpy().copy(),
                           layer.bias.detach().cpu().double().numpy().copy()))
    return result


def numpy_mlp(layers, x, jacobian=False):
    value = np.asarray(x, dtype=np.float64)
    derivative = np.eye(value.shape[-1])
    for index, (weight, bias) in enumerate(layers):
        value = value @ weight.T + bias
        if jacobian:
            derivative = weight @ derivative
        if index < len(layers) - 1:
            value = np.tanh(value)
            if jacobian:
                derivative = (1 - value ** 2)[..., :, None] * derivative
    return (value, derivative) if jacobian else value


class NumpyModel:
    def __init__(self, model):
        self.n, self.m, self.h, self.mode = model.n, model.m, model.h, model.mode
        self.encoder = numpy_layers(model.encoder)
        self.A = model.A.weight.detach().cpu().double().numpy().copy()
        self.B = model.B.detach().cpu().double().numpy().copy()
        self.bounds = model.gate_bounds
        if self.mode == "bilinear":
            self.Btilde = model.Btilde.detach().cpu().double().numpy().copy()
        elif self.mode == "control-lifted":
            self.gate = numpy_layers(model.gate)

    def lift(self, x):
        return np.concatenate((x, numpy_mlp(self.encoder, x)), axis=-1)

    def jacobian(self, x):
        return numpy_mlp(self.encoder, x, jacobian=True)[1]

    def gains(self, x):
        lo, hi = self.bounds
        return lo + (hi - lo) * expit(numpy_mlp(self.gate, x))

    def coupling(self, z):
        if self.mode == "bilinear":
            return self.B + np.einsum("mij,...j->...im", self.Btilde, z)
        return np.broadcast_to(self.B, (*z.shape[:-1], self.h, self.m))

    def predict(self, z, u):
        action = u * self.gains(z[..., :self.n]) if self.mode == "control-lifted" else u
        return z @ self.A.T + (self.coupling(z) @ action[..., None])[..., 0]

    def state_jacobian(self, z, u):
        if self.mode == "bilinear":
            return self.A + np.einsum("...m,mij->...ij", u, self.Btilde)
        if self.mode == "linear":
            return np.broadcast_to(self.A, (*z.shape[:-1], self.h, self.h))
        raw, jac = numpy_mlp(self.gate, z[..., :self.n], jacobian=True)
        sigmoid = expit(raw)
        dg = (self.bounds[1] - self.bounds[0]) * (sigmoid * (1 - sigmoid))[..., :, None] * jac
        addition = np.zeros((*z.shape[:-1], self.h, self.h))
        addition[..., :self.n] = np.einsum("im,...m,...mn->...in", self.B, u, dg)
        return self.A + addition


def assemble_covariance(physical, off, jacobian):
    cross = jacobian @ physical
    n, latent = physical.shape[-1], off.shape[-1]
    full = np.zeros((*physical.shape[:-2], n + latent, n + latent))
    full[..., :n, :n] = physical
    full[..., n:, :n] = cross
    full[..., :n, n:] = np.swapaxes(cross, -1, -2)
    full[..., n:, n:] = cross @ np.swapaxes(jacobian, -1, -2)
    indices = np.arange(latent)
    full[..., n + indices, n + indices] += off
    return full


class NumpyCovariance:
    def __init__(self, head=None, constant=None):
        self.constant = constant
        self.kind = "ConstCov" if constant is not None else head.kind
        if head is not None:
            self.net = numpy_layers(head.net)
            self.n, self.h, self.floors = head.n, head.h, head.floors

    def evaluate(self, model, z, u, predicted=None, shift=None):
        if self.constant is not None:
            full = np.broadcast_to(self.constant, (*z.shape[:-1], model.h, model.h)).copy()
            return full, full[..., :model.n, :model.n].copy()
        raw = numpy_mlp(self.net, np.concatenate((z, u), axis=-1))
        if self.kind == "BB-Chol":
            factor = np.zeros((*raw.shape[:-1], self.h, self.h))
            row, col = np.tril_indices(self.h)
            factor[..., row, col] = raw
            indices = np.arange(self.h)
            diagonal = factor[..., indices, indices]
            factor[..., indices, indices] = np.sqrt(np.logaddexp(0, diagonal) + self.floors[1])
            full = factor @ np.swapaxes(factor, -1, -2)
            return full, full[..., :self.n, :self.n].copy()
        floor = np.r_[np.full(self.n, self.floors[0]), np.full(self.h - self.n, self.floors[1])]
        values = np.logaddexp(0, raw) + floor
        physical = np.zeros((*values.shape[:-1], self.n, self.n))
        indices = np.arange(self.n)
        physical[..., indices, indices] = values[..., :self.n]
        training_block = physical.copy()
        if shift is not None:
            physical += shift
        if self.kind == "DiagCov":
            jacobian = np.zeros((*z.shape[:-1], self.h - self.n, self.n))
        else:
            predicted = model.predict(z, u) if predicted is None else predicted
            jacobian = model.jacobian(predicted[..., :self.n])
        full = assemble_covariance(physical, values[..., self.n:], jacobian)
        return full, training_block
