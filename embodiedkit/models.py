"""Unified inference interface for VLA / imitation-learning models.

The rest of the toolkit only ever talks to :class:`~embodiedkit.policy.Policy`,
i.e. ``predict(obs) -> action``. This module provides the pieces you need to
bridge *real* model backends to that interface:

* :class:`MockVLA` — a deterministic, weight-free, CPU-only stand-in used so the
  full collect -> evaluate -> report pipeline runs in CI without a GPU or a
  multi-GB checkpoint.
* :class:`HuggingFaceVLA` — an adapter that wraps a HuggingFace vision-language
  checkpoint (OpenVLA, SmolVLA, ...) as a ``Policy``. ``transformers`` / ``torch``
  are imported lazily, so importing this module stays dependency-free. Action
  decoding is model-specific and lives in :meth:`HuggingFaceVLA.decode_action`.

Plugging in another backend (LeRobot, a custom JAX policy, ...) is the same idea:
implement ``predict(obs)`` and, optionally, register it with ``@POLICIES``.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .policy import POLICIES, Observation, Policy

__all__ = ["MockVLA", "HuggingFaceVLA", "VLA"]


class VLA(Policy):
    """Convenience base class for model-backed policies.

    Subclasses own the heavy lifting; this just documents the expected surface
    and gives a default (no-op) ``reset``.
    """

    def __init__(self, action_dim: int, instruction: str = "") -> None:
        self.action_dim = int(action_dim)
        self.instruction = instruction

    def reset(self, **kwargs) -> None:  # pragma: no cover - trivial
        pass


@POLICIES.register("mock")
class MockVLA(VLA):
    """A deterministic, CPU-only mock model.

    It emulates the *interface* of a VLA — consume an observation dict, emit an
    action — using a simple proportional controller, so downstream code (metrics,
    profiling, reports, tests) can be exercised end-to-end with no weights. It is
    intentionally **not** a learned model.
    """

    def __init__(
        self,
        action_dim: int = 2,
        gain: float = 1.0,
        max_step: float = 1.0,
        instruction: str = "",
    ) -> None:
        super().__init__(action_dim=action_dim, instruction=instruction)
        self.gain = float(gain)
        self.max_step = float(max_step)

    def predict(self, obs: Observation) -> np.ndarray:
        state = np.asarray(obs.get("state", np.zeros(2)), dtype=np.float64)
        goal = np.asarray(obs.get("goal", state), dtype=np.float64)
        delta = goal - state
        norm = float(np.linalg.norm(delta))
        if norm > 1e-8:
            delta = delta / norm * min(norm * self.gain, self.max_step)
        action = np.zeros(self.action_dim, dtype=np.float64)
        action[: delta.shape[0]] = delta[: self.action_dim]
        return action


class HuggingFaceVLA(VLA):
    """Adapter turning a HuggingFace VLM/VLA checkpoint into a ``Policy``.

    Example (requires ``pip install transformers torch`` and a real checkpoint)::

        policy = HuggingFaceVLA("openvla/openvla-7b", instruction="pick up the cube")
        result = evaluate(policy, my_env, num_episodes=20)

    The text/image preprocessing is delegated to ``AutoProcessor``; the
    model-specific step of turning generated tokens into a continuous action is
    left to :meth:`decode_action`, which subclasses override per checkpoint
    (OpenVLA emits discretised tokens, SmolVLA / pi0 use a flow-matching head...).
    """

    def __init__(
        self,
        model_id: str,
        instruction: str = "",
        image_key: str = "image",
        action_dim: int = 7,
        device: str = "auto",
        torch_dtype: str | None = None,
    ) -> None:
        super().__init__(action_dim=action_dim, instruction=instruction)
        self.model_id = model_id
        self.image_key = image_key
        try:  # lazy: keep the core package dependency-free
            import torch
            from transformers import AutoModelForVision2Seq, AutoProcessor
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ImportError(
                "HuggingFaceVLA requires `transformers` and `torch`. "
                "Install with: pip install transformers torch"
            ) from exc
        self._torch = torch
        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        kwargs: dict[str, Any] = {"trust_remote_code": True}
        if torch_dtype == "bf16":
            kwargs["torch_dtype"] = torch.bfloat16
        elif torch_dtype == "fp16":
            kwargs["torch_dtype"] = torch.float16
        if device == "auto":
            kwargs["device_map"] = "auto"
        self.model = AutoModelForVision2Seq.from_pretrained(model_id, **kwargs)
        if device != "auto":
            self.model = self.model.to(device)
        self.model.eval()

    def predict(self, obs: Observation) -> np.ndarray:  # pragma: no cover - needs weights
        image = obs[self.image_key]
        inputs = self.processor(image, self.instruction, return_tensors="pt").to(self.model.device)
        with self._torch.no_grad():
            tokens = self.model.generate(**inputs, max_new_tokens=16)
        return self.decode_action(inputs, tokens)

    def decode_action(self, inputs: Any, tokens: Any) -> np.ndarray:  # pragma: no cover - model-specific
        """Turn generated tokens into an action vector. Override per checkpoint."""
        raise NotImplementedError(
            f"{type(self).__name__}.decode_action must be implemented for {self.model_id!r}: "
            "action decoding differs per checkpoint (discretised tokens vs. "
            "flow-matching heads)."
        )
