# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from motrix_env_core import registry

pytestmark = pytest.mark.integration


def test_depth_frames_shift_and_refresh_only_reset_rows():
    cfg = registry.make_env_config("cartpole-depth")
    env = registry.make("cartpole-depth", num_envs=2, seed=42, headless=True)
    initial = env.initialize().obs.policy.clone()
    assert initial.shape == (2, 2, 96, 96)
    assert initial.max() > 0
    assert torch.isfinite(initial).all()
    torch.testing.assert_close(initial[:, 0], initial[:, 1])

    after_step = env.step(torch.tensor([[3.0], [-3.0]])).obs.policy.clone()
    torch.testing.assert_close(after_step[:, 0], initial[:, 1])
    assert not torch.equal(after_step[:, 0], after_step[:, 1])

    # Make just one lane reach its time limit on the next control step.
    env.state.episode_steps[0] = cfg.max_episode_steps - 1
    state = env.step(torch.zeros(2, 1))
    assert state.truncated.tolist() == [True, False]
    assert not state.terminated.any()
    torch.testing.assert_close(state.obs.policy[0, 0], state.obs.policy[0, 1])
    torch.testing.assert_close(state.obs.policy[1, 0], after_step[1, 1])
    assert state.final_obs is not None
    assert state.final_obs.env_ids.tolist() == [0]
    torch.testing.assert_close(state.final_obs.obs.policy[0, 0], after_step[0, 1])


def test_nonfinite_depth_cartpole_state_gets_a_finite_failure_reward(monkeypatch):
    cfg = registry.make_env_config("cartpole-depth")
    env = registry.make("cartpole-depth", num_envs=4, seed=42, headless=True)
    env.initialize()
    execute = env.sim_data.execute

    def inject_invalid_state(env_ids=None):
        execute(env_ids)
        if env_ids is None:
            env.sim_data["dof_pos"][0, 1] = torch.nan
            env.sim_data["dof_vel"][1, 1] = torch.inf
            env.sim_data["dof_pos"][2:] = 0.0
            env.sim_data["dof_vel"][2:] = 0.0
            env.sim_data["dof_pos"][2, 0] = 1.0
            env.sim_data["dof_vel"][2, 1] = 1.0

    monkeypatch.setattr(env.sim_data, "execute", inject_invalid_state)
    state = env.step(torch.zeros(4, 1))

    assert state.terminated.tolist() == [True, True, True, False]
    assert not state.truncated.any()
    failure_reward = (1.0 - cfg.failure_penalty) * cfg.ctrl_dt
    torch.testing.assert_close(state.reward[:2], torch.full((2,), failure_reward))
    assert state.reward[2].item() == pytest.approx(failure_reward - cfg.pole_speed_penalty * cfg.ctrl_dt)
    assert state.reward[3].item() == pytest.approx(cfg.ctrl_dt)
