"""pi0.5 with three additions: requests are run in batches, several action samples can be drawn from one look at the scene,
and the instruction can be given as vectors instead of text (that is how speech goes in)."""
import types
import einops, jax, jax.numpy as jnp, numpy as np
from openpi.models import model as _model
from openpi.models.pi0 import make_attn_mask
from openpi.policies import policy_config
from openpi.shared import nnx_utils
from openpi.training import config as _config

SCALE = 2048 ** 0.5   # Gemma multiplies its token vectors by this; vectors sent in are in the table's own scale
BUCKETS = (1, 4, 8, 16)   # each size is compiled once, which takes minutes


def _sample(self, obs, inject, inject_mask, noise, num_steps=10):
    """Same steps as Pi0.sample_actions. noise: [b, k, horizon, dim] -> actions of that shape."""
    obs = _model.preprocess_observation(None, obs, train=False)
    b, k = noise.shape[:2]
    tokens, mask, ar = self.embed_prefix(obs)
    n = obs.tokenized_prompt.shape[1]
    text = jnp.where(inject_mask[..., None], (inject * SCALE).astype(tokens.dtype), tokens[:, -n:])
    tokens = jnp.concatenate([tokens[:, :-n], text], axis=1)
    _, cache = self.PaliGemma.llm([tokens, None], mask=make_attn_mask(mask, ar), positions=jnp.cumsum(mask, axis=1) - 1)
    cache = jax.tree.map(lambda x: jnp.repeat(x, k, axis=1), cache)   # layers first, batch second
    mask = jnp.repeat(mask, k, axis=0)
    x = noise.reshape(b * k, *noise.shape[2:])
    dt = -1.0 / num_steps

    def step(carry, _):
        x, t = carry
        s, s_mask, s_ar, cond = self.embed_suffix(obs, x, jnp.broadcast_to(t, b * k))
        full = jnp.concatenate([einops.repeat(mask, "b p -> b s p", s=s.shape[1]), make_attn_mask(s_mask, s_ar)], axis=-1)
        pos = jnp.sum(mask, axis=-1)[:, None] + jnp.cumsum(s_mask, axis=-1) - 1
        (_, out), _ = self.PaliGemma.llm([None, s], mask=full, positions=pos, kv_cache=cache, adarms_cond=[None, cond])
        return (x + dt * self.action_out_proj(out[:, -self.action_horizon:]), t + dt), None

    (x, _), _ = jax.lax.scan(step, (x, jnp.asarray(1.0)), None, length=num_steps)
    return x.reshape(noise.shape)


class Engine:
    def __init__(self, config="pi05_libero", checkpoint="gs://openpi-assets/checkpoints/pi05_libero"):
        self.cfg = _config.get_config(config) if isinstance(config, str) else config
        p = policy_config.create_trained_policy(self.cfg, checkpoint)
        self.pre, self.post, self.model = p._input_transform, p._output_transform, p._model
        self.fn = nnx_utils.module_jit(types.MethodType(_sample, self.model))
        self.h, self.d = self.cfg.model.action_horizon, self.cfg.model.action_dim

    def table(self):
        return np.asarray(self.model.PaliGemma.llm.embedder.input_embedding.value.astype(jnp.float32))

    def _prepare(self, r):
        obs = dict(r["obs"]); vec = r.get("vectors")
        obs["prompt"] = "x" if vec is not None else r["prompt"]
        x = self.pre(obs)
        n = len(x["tokenized_prompt"]); inj = np.zeros((n, 2048), np.float32); im = np.zeros(n, bool)
        if vec is not None:   # start token, the vectors, then the end-of-line token that closes every instruction
            tok, used = x["tokenized_prompt"], int(x["tokenized_prompt_mask"].sum()); m = len(vec)
            new = np.zeros_like(tok); new[0] = tok[0]; new[m + 1] = tok[used - 1]
            x["tokenized_prompt"], x["tokenized_prompt_mask"] = new, np.arange(n) < m + 2
            inj[1:m + 1] = vec; im[1:m + 1] = True
        noise = np.random.default_rng(r["seed"]).standard_normal((r.get("k", 1), self.h, self.d)).astype(np.float32)
        return x, inj, im, noise

    def act(self, reqs):
        """All requests must ask for the same k. Returns one [k, horizon, action] array each, in robot units."""
        rows = [self._prepare(r) for r in reqs]
        size = next(s for s in BUCKETS if s >= len(rows)); rows += [rows[0]] * (size - len(rows))
        x = jax.tree.map(lambda *a: jnp.asarray(np.stack(a)), *[r[0] for r in rows])
        inj, im, noise = (jnp.asarray(np.stack([r[i] for r in rows])) for i in (1, 2, 3))
        out = np.asarray(self.fn(_model.Observation.from_dict(dict(x)), inj, im, noise)); state = np.asarray(x["state"])
        return [np.stack([np.asarray(self.post({"state": state[i], "actions": a})["actions"]) for a in out[i]]) for i in range(len(reqs))]
