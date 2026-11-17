"""
REINFORCE (Williams, 1992) with a greedy-rollout baseline, used directly from RL4CO with no
modifications: rl4co.models.REINFORCE + rl4co.models.AttentionModelPolicy, trained with
rl4co.utils.RL4COTrainer. Only our StochasticTSPEnv is plugged in.

Note: RL4CO's TSP init embedding only encodes city coordinates, so this policy does not observe
the traffic flags (it learns a traffic-agnostic constructive policy under stochastic costs).
"""

import os

import pandas as pd
import torch
from lightning.pytorch.loggers import CSVLogger

from rl4co.models import AttentionModelPolicy, REINFORCE
from rl4co.utils import RL4COTrainer


def train_reinforce(env, epochs=20, train_data_size=50_000, val_data_size=2_000, batch_size=512,
                    lr=1e-4, log_dir="results/lightning_logs", name="reinforce", device="cuda"):
    policy = AttentionModelPolicy(env_name=env.name, num_encoder_layers=3)
    model = REINFORCE(
        env,
        policy,
        baseline="rollout",
        batch_size=batch_size,
        train_data_size=train_data_size,
        val_data_size=val_data_size,
        optimizer_kwargs={"lr": lr},
    )
    logger = CSVLogger(log_dir, name=name)
    trainer = RL4COTrainer(
        max_epochs=epochs,
        accelerator="gpu" if device.startswith("cuda") else "cpu",
        devices=1,
        precision="32",
        logger=logger,
        enable_checkpointing=False,
        enable_progress_bar=False,
    )
    trainer.fit(model)

    curve = []
    metrics_csv = os.path.join(logger.log_dir, "metrics.csv")
    if os.path.exists(metrics_csv):
        df = pd.read_csv(metrics_csv)
        for col in ("train/reward", "val/reward"):
            if col in df:
                sub = df.dropna(subset=[col]).groupby("epoch")[col].mean()
                for ep, v in sub.items():
                    curve.append({"step": int(ep), "metric": col, "return": float(v)})
    return model.policy.to(device), curve


class RL4COPolicyWrapper:
    """Evaluate an RL4CO policy on our env and expose the realised tour cost."""

    def __init__(self, policy):
        self.policy = policy.eval()

    @torch.no_grad()
    def rollout(self, env, td):
        out = self.policy(td, env, phase="test", decode_type="greedy", return_actions=True)
        return out["actions"], env.last_tour_cost, out["reward"]
