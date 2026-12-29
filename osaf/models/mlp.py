"""PyTorch MLP (다중 출력 회귀). YAML에서 algorithm: mlp 로 쓴다.

입력·타깃 표준화와 조기 종료는 모델 안에서 한다. epochs를 지정하지 않으면 받은 행의 뒤쪽 15%로 멈출 시점을
정하고, 전체 행으로 그만큼 다시 학습한다. 행은 분할 순서대로 들어오므로 시간순 분할이면 뒤쪽이 최근 구간이다.
"""
from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from sklearn.preprocessing import StandardScaler

HOLDOUT = 0.15
BATCH_SIZE = 2048
CLIP = 5.0  # 표준화한 입력을 ±5로 자른다. 학습 범위를 크게 벗어난 값이 예측을 폭주시키지 않도록


def _torch():
    try:
        import torch  # 선택 의존성: 쓸 때만 import
    except ImportError as e:
        raise ImportError("mlp에는 PyTorch가 필요합니다. README의 설치 방법을 확인하세요") from e
    return torch


class MLPParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    n_layers: int = Field(2, ge=1, le=6)
    hidden_size: int = Field(64, ge=1, le=1024)
    activation: Literal["tanh", "relu"] = "tanh"
    learning_rate: float = Field(0.003, gt=0)
    weight_decay: float = Field(0.01, ge=0)
    dropout: float = Field(0.1, ge=0, lt=1)
    loss: Literal["mse", "huber"] = "mse"
    epochs: int | None = Field(None, ge=1)  # 지정하면 조기 종료 없이 이만큼만 학습한다
    max_epochs: int = Field(1000, ge=1)
    patience: int = Field(50, ge=1)
    device: Literal["auto", "cpu", "cuda"] = "auto"
    random_state: int = 42


class MLPRegressor:
    def __init__(self, **params) -> None:
        _torch()  # 설치 여부를 학습 전(설정 검사)에 알린다
        self.params = MLPParams(**params)

    def fit(self, X, Y, stop=None) -> MLPRegressor:
        """stop=(X, Y)를 주면 그 행의 오차로 학습을 멈추고 가장 좋았던 시점의 가중치를 쓴다."""
        X, Y = np.asarray(X, float), np.asarray(Y, float)
        epochs, stopped_early = self.params.epochs, None
        if stop is None and epochs is None:
            cut = len(X) - max(1, round(len(X) * HOLDOUT))
            probe = MLPRegressor(**self.params.model_dump()).fit(X[:cut], Y[:cut], (X[cut:], Y[cut:]))
            epochs, stopped_early = probe.info_["epochs"], probe.info_["stopped_early"]
        self.x_scale_, self.y_scale_ = StandardScaler().fit(X), StandardScaler().fit(Y)
        self._train(X, Y, stop, epochs)
        if stopped_early is not None:
            self.info_["stopped_early"] = stopped_early
        return self

    def predict(self, X) -> np.ndarray:
        torch = _torch()
        with torch.inference_mode():
            Z = self.network_(torch.as_tensor(self._inputs(X), dtype=torch.float32))
        return self.y_scale_.inverse_transform(Z.numpy().astype(float))

    def _train(self, X, Y, stop, epochs: int | None) -> None:
        torch, p = _torch(), self.params
        device = self._device()

        def tensors(X, Y):
            return (torch.as_tensor(a, dtype=torch.float32, device=device)
                    for a in (self._inputs(X), self.y_scale_.transform(np.asarray(Y, float))))

        x, y = tensors(X, Y)
        x_stop, y_stop = tensors(*stop) if stop else (None, None)
        seed_devices = [device.index] if device.type == "cuda" else []
        batch = min(BATCH_SIZE, len(x))
        best_loss, best_epoch, best_state = float("inf"), 0, None
        limit = p.max_epochs if stop else epochs
        with torch.random.fork_rng(devices=seed_devices):  # 바깥 코드의 난수 상태는 그대로 둔다
            torch.random.default_generator.manual_seed(p.random_state)
            network = self._network(x.shape[1], y.shape[1]).to(device)  # CPU에서 초기화해 장치와 무관하게 시작
            optimizer = torch.optim.AdamW(network.parameters(), lr=p.learning_rate, weight_decay=p.weight_decay)
            criterion = torch.nn.MSELoss() if p.loss == "mse" else torch.nn.HuberLoss(delta=0.5)
            torch.random.default_generator.manual_seed(p.random_state)
            if seed_devices:
                torch.cuda.manual_seed(p.random_state)
            for epoch in range(1, limit + 1):
                network.train()
                batches = [slice(None)] if batch == len(x) else torch.randperm(len(x), device=device).split(batch)
                for rows in batches:
                    optimizer.zero_grad(set_to_none=True)
                    loss = criterion(network(x[rows]), y[rows])
                    if not torch.isfinite(loss):
                        raise FloatingPointError("MLP 학습 손실이 발산했습니다. learning_rate를 낮추세요")
                    loss.backward()
                    optimizer.step()
                if stop is None:
                    continue
                network.eval()
                with torch.inference_mode():
                    stop_loss = torch.nn.functional.mse_loss(network(x_stop), y_stop).item()
                if stop_loss < best_loss:
                    best_loss, best_epoch = stop_loss, epoch
                    best_state = {k: v.clone() for k, v in network.state_dict().items()}
                elif epoch - best_epoch >= p.patience:
                    break
        if stop:
            if best_state is None:
                raise FloatingPointError("MLP 조기 종료 검증 손실이 유한하지 않습니다")
            network.load_state_dict(best_state)
        # 저장한 모델을 GPU 없는 PC에서도 읽도록 CPU에 둔다.
        self.network_ = network.cpu().eval()
        self.info_ = {"device": str(device), "epochs": best_epoch if stop else limit,
                      "stopped_early": epoch < limit if stop else None}

    def _device(self):
        torch = _torch()
        if self.params.device == "cpu" or not torch.cuda.is_available():
            if self.params.device == "cuda":
                raise RuntimeError("device: cuda 로 지정했지만 CUDA를 쓸 수 없습니다")
            return torch.device("cpu")
        return torch.device("cuda", torch.cuda.current_device())

    def _inputs(self, X) -> np.ndarray:
        return np.clip(self.x_scale_.transform(np.asarray(X, float)), -CLIP, CLIP)

    def _network(self, n_inputs: int, n_outputs: int):
        nn, p = _torch().nn, self.params
        activation = {"tanh": nn.Tanh, "relu": nn.ReLU}[p.activation]
        layers = []
        for _ in range(p.n_layers):
            layers += [nn.Linear(n_inputs, p.hidden_size), activation(), nn.Dropout(p.dropout)]
            n_inputs = p.hidden_size
        return nn.Sequential(*layers, nn.Linear(n_inputs, n_outputs)).float()
