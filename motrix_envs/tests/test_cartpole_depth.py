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
