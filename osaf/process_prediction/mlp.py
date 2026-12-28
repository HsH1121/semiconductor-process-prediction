"""공정 예측용 PyTorch MLP. 기본 설정과 Optuna 튜닝 설정을 함께 둔다.

입력 변환과 정답 표준화는 호출자가 맡는다.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("MLP 학습과 복원에는 PyTorch가 필요합니다. README의 설치 절차를 확인하세요.") from exc
    return torch


def _legacy_network(n_inputs: int, n_outputs: int):
    nn = _torch().nn
    return nn.Sequential(
        nn.Linear(n_inputs, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(),
        nn.Linear(64, n_outputs),
    ).float()


@dataclass
class MLP:
    network: Any
    info: dict

    def predict(self, X: np.ndarray) -> np.ndarray:
        torch = _torch()
        with torch.inference_mode():
            inputs = torch.as_tensor(X, dtype=torch.float32, device=next(self.network.parameters()).device)
            return self.network(inputs).cpu().numpy()

    def save(self, directory: Path) -> None:
        _torch().save(self.network.state_dict(), directory / "mlp.pt")


# 기본 설정. 드롭아웃, 가중치 감쇠, 조기 종료로 과적합을 막는다.
MAX_EPOCHS, PATIENCE = 1000, 50


def default_params() -> dict:
    """탐색 공간의 한 점이기도 하다. 튜닝의 첫 번째 시도로 쓴다."""
    return {"n_layers": 2, "hidden_size": 64, "activation": "tanh", "learning_rate": 0.003,
            "weight_decay": 0.01, "dropout": 0.1, "loss": "mse"}


def fit_mlp(X, y, device, holdout=None):
    """기본 설정 MLP를 학습한다. holdout은 조기 종료 시점을 정할 행의 위치다.

    적절한 에포크 수를 찾은 뒤 holdout까지 포함한 전체 행으로 그만큼 다시 학습한다.
    """
    if holdout is None:
        holdout = np.random.default_rng(42).permutation(len(X))[:max(1, round(len(X) * 0.15))]
    rest = np.setdiff1d(np.arange(len(X)), holdout)
    options = dict(max_steps=MAX_EPOCHS, patience=PATIENCE)
    probe = fit_tuned(X[rest], y[rest], device, default_params(), **options,
                      validation=(X[holdout], y[holdout]))
    model = fit_tuned(X, y, device, default_params(), **options, steps=probe.info["steps"])
    if probe.info["iterations"][0] == MAX_EPOCHS:
        model.info["warnings"].append(f"MLP가 최대 {MAX_EPOCHS} 에포크까지 조기 종료되지 않았습니다. 더 학습할 여지가 있습니다.")
    model.info["early_stopping"] = {"fit_rows": len(rest), "holdout_rows": len(holdout),
                                    "iterations": probe.info["iterations"][0]}
    return model


def load_legacy(directory: Path, n_inputs: int, n_outputs: int) -> MLP:
    """2026-12-28 이전의 기본 설정(LBFGS)으로 저장한 실행을 복원한다."""
    return _restore(_legacy_network(n_inputs, n_outputs), directory)


def _restore(network, directory: Path) -> MLP:
    network.load_state_dict(_torch().load(directory / "mlp.pt", map_location="cpu", weights_only=True))
    return MLP(network.eval(), {"devices": ["cpu"], "warnings": []})


def suggest_params(trial) -> dict:
    """Return the complete JSON-compatible parameter set for one trial."""
    return {
        "n_layers": trial.suggest_int("n_layers", 1, 3),
        "hidden_size": trial.suggest_categorical("hidden_size", [32, 64, 128]),
        "activation": trial.suggest_categorical("activation", ["tanh", "relu"]),
        "learning_rate": trial.suggest_float("learning_rate", 0.001, 0.02, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-5, 0.05, log=True),
        "dropout": trial.suggest_float("dropout", 0.0, 0.35),
        "loss": trial.suggest_categorical("loss", ["mse", "huber"]),
    }


def _network(n_inputs, n_outputs, params):
    torch = _torch()
    nn = torch.nn
    activation = {"relu": nn.ReLU, "tanh": nn.Tanh}[params["activation"]]
    layers = []
    width = params["hidden_size"]
    # CPU에서만 초기화한 다음 장치로 옮겨 CPU/GPU 비교 시 같은 가중치로 시작한다.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        for _ in range(params["n_layers"]):
            layers.extend([nn.Linear(n_inputs, width), activation(), nn.Dropout(params["dropout"])])
            n_inputs = width
        layers.append(nn.Linear(width, n_outputs))
    return nn.Sequential(*layers).float()


def fit_tuned(X, y, device, params, *, max_steps, patience, validation=None, steps=None):
    """Early stopping needs validation rows; a refit uses the frozen epoch count instead."""
    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"지원하지 않는 장치 {device}")
    if (validation is None) == (steps is None):
        raise ValueError("조기 종료용 검증 데이터 또는 재학습 횟수 중 하나만 지정하세요.")
    if max_steps < 1 or patience < 1:
        raise ValueError("최대 학습 횟수와 조기 종료 대기 횟수는 양수여야 합니다.")
    if steps is not None and (len(steps) != 1 or not isinstance(steps[0], (int, np.integer))
                              or not 1 <= steps[0] <= max_steps):
        raise ValueError("최대 학습 횟수 이하의 재학습 횟수 하나가 필요합니다.")
    torch = _torch()
    notes = []
    if device != "cpu" and not torch.cuda.is_available():
        if device == "cuda":
            raise RuntimeError("MLP에서 CUDA를 사용할 수 없습니다.")
        notes.append("MLP가 CUDA를 감지하지 못해 CPU로 학습했습니다.")
        device = "cpu"
    use_gpu = device != "cpu"
    target = torch.device("cuda", torch.cuda.current_device()) if use_gpu else torch.device("cpu")
    model = _network(X.shape[1], y.shape[1], params).to(target)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"]
    )
    criterion = {"mse": torch.nn.MSELoss(), "huber": torch.nn.HuberLoss(delta=0.5)}[params["loss"]]

    def tensors(pair):
        return tuple(torch.as_tensor(x, dtype=torch.float32, device=target) for x in pair)

    inputs, labels = tensors((X, y))
    if validation is not None:
        x_stop, y_stop = tensors(validation)
    epochs = max_steps if steps is None else steps[0]
    best_loss, checkpoint, best_epoch = float("inf"), None, 0
    batch_size = min(2048, len(X))
    with torch.random.fork_rng(devices=[target.index] if use_gpu else []):
        # Dropout and minibatch order should not depend on prior trials.
        torch.random.default_generator.manual_seed(42)
        if use_gpu:
            torch.cuda.manual_seed(42)
        for epoch in range(1, epochs + 1):
            model.train()
            batches = (slice(None),) if len(X) == batch_size else torch.randperm(
                len(X), device=target
            ).split(batch_size)
            for rows in batches:
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(inputs[rows]), labels[rows])
                if not torch.isfinite(loss):
                    raise ValueError("MLP 학습 손실이 유한하지 않습니다.")
                loss.backward()
                optimizer.step()
            if validation is None:
                continue
            model.eval()
            with torch.inference_mode():
                score = torch.nn.functional.mse_loss(model(x_stop), y_stop).item()
            if not np.isfinite(score):
                raise ValueError("MLP 조기 종료 검증 손실이 유한하지 않습니다.")
            if score < best_loss:
                best_loss, best_epoch = score, epoch
                checkpoint = {k: v.clone() for k, v in model.state_dict().items()}
            elif epoch - best_epoch >= patience:
                break
    if checkpoint is not None:
        model.load_state_dict(checkpoint)
    if use_gpu:
        torch.cuda.synchronize(target)
    return MLP(model.eval(), {
        "devices": [str(target)], "warnings": notes, "params": params, "seed": 42,
        "steps": [best_epoch or epochs], "iterations": [epoch],
        "optimizer": "AdamW", "batch_size": batch_size,
    })


def load_tuned(directory: Path, n_inputs: int, n_outputs: int, params: dict) -> MLP:
    return _restore(_network(n_inputs, n_outputs, params), directory)
