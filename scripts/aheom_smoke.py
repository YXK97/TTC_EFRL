"""Small, local DEF-MARL update check. Run with python -m scripts.aheom_smoke."""
import argparse

import jax
import numpy as np

from defmarl.algo import make_algo
from defmarl.env import make_env


def check_training(traffic=False, v2=False):
    traffic = traffic or v2
    print("JAX devices", jax.devices(), flush=True)
    agents, batch, steps = (1 if traffic else 4), 8, 128
    if traffic:
        env = make_env("AHEOMTrafficV2" if v2 else "AHEOMTraffic", agents, num_obs=8,
                       max_step=steps, comm_radius=60., reward_min=-30. if v2 else -20.)
    else:
        env = make_env("AHEOMCross", agents, num_obs=2, max_step=steps)
    # Start at the warmup boundary, as when resuming a saved model. Two
    # minibatches x two epochs must still advance schedules only once.
    initial = dict(lr_actor=6e-5, lr_critic=2e-4, coef_ent=.02, clip_eps=.3)
    schedules = {}
    for name, value in initial.items():
        for suffix, arg in dict(decay=True, init=value, decay_ratio=2.,
                                warmup_iters=1, trans_iters=2).items():
            schedules[f'{name}_{suffix}'] = arg
    algo = make_algo(
        "defmarl", env=env, n_agents=agents, node_dim=env.node_dim,
        edge_dim=env.edge_dim, state_dim=env.state_dim, action_dim=env.action_dim,
        batch_size=batch * steps // 2, rnn_step=16, use_rnn=True, epoch_ppo=2,
        iter_index=1, rnn_chunk_carry=v2, **schedules,
    )
    devices = jax.local_device_count()
    signs = set()
    for iteration, factor in enumerate((1., .75, .5, .5), start=1):
        keys = jax.random.split(jax.random.PRNGKey(71 + iteration), batch * devices)
        before = algo.params
        rollout = algo.collect(before, keys.reshape(devices, batch, 2))
        assert rollout.costs.shape == (devices, batch, steps, agents, 3)
        for field in (rollout.costs, rollout.costs_real, rollout.rewards, rollout.actions):
            assert np.isfinite(np.asarray(field)).all()
        cache = np.asarray(rollout.next_graph.env_states.contact_cache)
        assert np.any(cache[..., 2] > 0)
        if traffic:
            valid = np.asarray(rollout.next_graph.env_states.valid)
            assert not cache[..., 0, :, :][~valid].any()
        if v2:
            overlap = np.asarray(rollout.costs_real)[..., 1] > 0
            assert (np.asarray(rollout.costs)[..., 1][overlap] > 0).all()
        signs.update(np.sign(np.asarray(rollout.costs)[..., 1]).ravel())
        print("rollout", iteration, rollout.costs.shape, "valid contacts",
              int(cache[..., 2].sum()), "obstacle cost range",
              np.percentile(np.asarray(rollout.costs)[..., 1], [0, 100]), flush=True)
        metrics = jax.device_get(algo.update(rollout, iteration))
        for name, value in initial.items():
            np.testing.assert_allclose(metrics[f'hyper/{name}'], value * factor, rtol=1e-6)
        for state, name in [(algo.policy_train_state, 'lr_actor'),
                            (algo.critic_train_state, 'lr_critic'),
                            (algo.Vh_train_state, 'lr_critic')]:
            assert int(state.step) == 4 * iteration
            np.testing.assert_allclose(state.opt_state.hyperparams['learning_rate'],
                                       initial[name] * factor, rtol=1e-6)
        assert metrics['policy/entropy'] <= env.action_dim * np.log(2.) + 1e-5
        for name, value in metrics.items():
            assert np.isfinite(value).all(), name
            if "has_nan" in name:
                assert not np.any(value), name
        for name, params in algo.params.items():
            changes = jax.tree_util.tree_map(lambda x, y: np.max(np.abs(x-y)),
                                              jax.device_get(params), jax.device_get(before[name]))
            delta = np.max(jax.tree_util.tree_leaves(changes))
            assert np.isfinite(delta) and delta > 0, (name, delta)
            print("update", iteration, name, "max |delta|", delta, flush=True)
    assert {-1, 1} <= signs, "Expected both safe and unsafe obstacle samples"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--traffic", action="store_true", help="Check the single-ego AHEOMTraffic environment.")
    parser.add_argument("--v2", action="store_true", help="Check phase two with recurrent chunk carries.")
    args = parser.parse_args()
    check_training(args.traffic, args.v2)
