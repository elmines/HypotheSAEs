from typing import Callable

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin

@torch.no_grad
def featurewise_decay(x: torch.Tensor):
    assert len(x.shape) == 3
    # x_squared = x * x    
    # row_norms = torch.sqrt(torch.sum(x_squared, dim=(0, 2)))
    # col_norms = torch.sqrt(torch.sum(x_squared, dim=(0, 1)))
    row_norms = torch.linalg.vector_norm(x, dim=(0, 2))
    col_norms = torch.linalg.vector_norm(x, dim=(0, 1))
    row_mixed = torch.sum(row_norms) 
    col_mixed = torch.sum(col_norms)
    return row_mixed + col_mixed


class WeightedPairwise(ClassifierMixin, torch.nn.Module, BaseEstimator):
    def __init__(
        self,
        a_feats: int,
        b_feats: int,
        n_classes: int,
        use_mono: bool = False,
        comp: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        use_bias: bool = True,
        C: float | None = None,
        batch_size: int = 32,
        n_epochs: int = 10,
        lr: float = 1e-5,
        seed: int = 0,
        verbose: bool = False
    ):
        super().__init__()
        assert use_mono or comp is not None, "Must use at least one of mono or pairwise features"
        self.a_feats = a_feats
        self.b_feats = b_feats
        self.comp = comp
        self.n_classes = n_classes
        self.use_mono = use_mono
        self.mono_proj= torch.nn.Linear(a_feats + b_feats, n_classes, bias=False) if use_mono else None
        self.pair_proj = torch.nn.Linear(a_feats * b_feats, n_classes, bias=False) if comp else None
        self.use_bias = use_bias
        if self.use_bias:
            self.bias = torch.nn.Parameter(torch.Tensor([0. for _ in range(self.n_classes)]), requires_grad=True)
        else:
            self.bias = None
        self.C = C
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.lr = lr
        self.seed = seed
        self.verbose = verbose
        self.weight_decay = 0
        self.decoupled_weight_decay = False

    @property
    def device(self):
        return (self.pair_proj if self.pair_proj else self.mono_proj).weight.device

    def forward(self, x, y=None):
        assert x.shape[1] == self.a_feats + self.b_feats

        pair_logits = 0
        if self.comp:
            a_mono = x[:, :self.a_feats]
            b_mono = x[:, self.a_feats:]
            pair_feats = self.comp(a_mono[:, :, None], b_mono[:, None, :])
            pair_logits = self.pair_proj( torch.flatten(pair_feats, start_dim=1) )
        mono_logits = 0
        if self.mono_proj:
            mono_logits = self.mono_proj(x)
        logits = pair_logits + mono_logits
        if self.bias is not None:
            logits = logits + self.bias
        loss = None
        if y is not None:
            loss = torch.nn.functional.cross_entropy(logits, y.reshape(-1).long())
        return logits, loss

    def predict(self, X):
        self.eval()
        parameter = (self.pair_proj if self.pair_proj else self.mono_proj).weight
        features = torch.as_tensor(
            X, dtype=parameter.dtype, device=self.device
        )
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(features),
            batch_size=self.batch_size,
        )
        predictions = []
        with torch.inference_mode():
            for (batch_features,) in loader:
                logits, _ = self(batch_features)
                predictions.append(logits.argmax(dim=1).cpu().numpy())
        if not predictions:
            predictions = np.empty(0, dtype=np.int64)
        else:
            predictions = np.concatenate(predictions)
        return self.classes_[predictions]

    def _log(self, *args, **kwargs):
        if not self.verbose:
            return
        print(*args, **kwargs)

    @torch.no_grad
    def _active_features(self):
        weight_prism = self._weight_prism
        nonzero = torch.abs(weight_prism) > 1e-6
        individual = torch.sum(nonzero)
        active_a = torch.any(nonzero, dim=(0, 2))
        active_a = torch.sum(active_a)
        active_b = torch.any(nonzero, dim=(0, 1))
        active_b = torch.sum(active_b)
        return active_a, active_b, individual

    @torch.no_grad
    def _weight_l2(self):
        total = 0
        norm = lambda t: torch.sum(t * t)
        if self.pair_proj:
            total += norm(self.pair_proj.weight)
        if self.mono_proj:
            total += norm(self.mono_proj.weight)
        return float(total)

    @property
    def _weight_prism(self):
        return torch.reshape(self.pair_proj.weight, [self.n_classes, self.a_feats, self.b_feats])

    @torch.no_grad
    def decoupled_groupwise(self, optimizer: torch.optim.Optimizer, args, kwargs):
        if not self.pair_proj:
            return
        pair_proj_weight = self.pair_proj.weight

        for param_group in optimizer.param_groups:
            if pair_proj_weight in param_group['params']:
                break
        else:
            return # Didn't find the weight matrix
        lr = param_group['lr']
        decay = param_group['my_decay']
        threshold = lr * decay

        step_no: int = optimizer._step_no
        # Either 1 or 2 depending on the iteration
        axis = 1 + (step_no % 2)
        # print(f"step_no={step_no}, axis={axis}")

        weight_prism = self._weight_prism
        feature_norms = torch.linalg.vector_norm(weight_prism, dim=(0, axis), keepdim=True)
        # FIXME: This could be made cleaner
        updated_prism = torch.where(feature_norms <= threshold,
                                    torch.zeros_like(weight_prism),
                                    (1 - threshold/feature_norms) * weight_prism

        )
        flattened_updates = torch.reshape(updated_prism, shape=pair_proj_weight.shape)
        pair_proj_weight.copy_(flattened_updates)


    def fit(self, X, Y, sample_weight=None):
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if self.n_epochs < 1:
            raise ValueError("n_epochs must be positive")
        if self.C is not None and self.C <= 0:
            raise ValueError("C must be positive")
        if self.lr <= 0:
            raise ValueError("lr must be positive")
        if self.n_classes < 2:
            raise ValueError("n_classes must be at least 2")

        dtype = (self.pair_proj if self.pair_proj else self.mono_proj).weight.dtype
        features = torch.as_tensor(X, dtype=dtype, device=self.device)

        if features.ndim != 2 or features.shape[1] != self.a_feats + self.b_feats:
            raise ValueError("X must be 2D with a_feats + b_feats columns")
        raw_targets = Y.detach().cpu().numpy() if isinstance(Y, torch.Tensor) else np.asarray(Y)
        raw_targets = np.asarray(raw_targets).reshape(-1)
        classes, encoded_targets = np.unique(raw_targets, return_inverse=True)
        if len(features) == 0 or len(raw_targets) != len(features):
            raise ValueError("X and Y must have the same non-zero number of samples")
        if len(classes) != self.n_classes:
            raise ValueError("Y must contain exactly n_classes distinct labels")
        targets = torch.as_tensor(encoded_targets, dtype=torch.long, device=self.device)

        if sample_weight is None:
            weights = torch.ones(len(targets), dtype=dtype, device=self.device)
        else:
            weights = torch.as_tensor(
                sample_weight, dtype=dtype, device=self.device
            ).reshape(-1)
            if len(weights) != len(features) or torch.any(weights < 0):
                raise ValueError("sample_weight must be non-negative and match X")
            if weights.sum() == 0:
                raise ValueError("sample_weight must have a positive sum")

        cuda_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(self.seed)
            if self.pair_proj is not None:
                self.pair_proj.reset_parameters()
            if self.mono_proj is not None:
                self.mono_proj.reset_parameters()
            if self.bias is not None:
                torch.nn.init.zeros_(self.bias)

        generator = torch.Generator().manual_seed(self.seed)
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(features, targets, weights),
            batch_size=self.batch_size,
            shuffle=True,
            generator=generator,
        )

        weight_params = []
        bias_params = []
        for name, param in self.named_parameters():
            if 'bias' in name:
                bias_params.append(param)
            else:
                weight_params.append(param)
        optimizer = torch.optim.Adam([
                {"params": weight_params, "my_decay": self.weight_decay},
                {"params": bias_params},
            ],
            lr=self.lr,
            weight_decay=self.weight_decay,
            decoupled_weight_decay=self.decoupled_weight_decay
        )
        # optimizer._step_no = 0
        # def step_inc(o, args, kwargs):
        #     o._step_no += 1
        # optimizer.register_step_post_hook(step_inc)
        # optimizer.register_step_post_hook(decoupled_l1)
        # optimizer.register_step_post_hook(self.decoupled_groupwise)
        self.train()
        for i in range(self.n_epochs):
            self._log(f"EPOCH {i}")
            ce_hist = []
            for batch_features, batch_targets, batch_weights in loader:
                logits, _ = self(batch_features)
                losses = torch.nn.functional.cross_entropy(
                    logits, batch_targets, reduction="none"
                )
                ce = (losses * batch_weights).sum() / batch_weights.sum()
                loss = ce

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                ce_hist.append(float(ce.detach()))

            log_output = f"mean_ce={np.mean(ce_hist):.3f}, l2_weights={self._weight_l2():.2f}" 
            if self.pair_proj:
                active_a, active_b, individual = self._active_features()
                log_output += f", active_a={active_a}/{self.a_feats}," + \
                    f"active_b={active_b}/{self.b_feats}," +\
                    f"active_all={individual}/{self.pair_proj.weight.numel()}"
            self._log(log_output)

        self.classes_ = classes
        self.n_features_in_ = features.shape[1]
        self.eval()
        return self

__all__ = ["WeightedPairwise"]