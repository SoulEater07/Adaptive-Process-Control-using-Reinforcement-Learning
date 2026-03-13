import numpy as np


class ParticipantAgent:

    def __init__(self, action_space, observation_space):

        self.action_space = action_space
        self.observation_space = observation_space

        # ---------- RLS System Identification ----------
        self.p_params = np.array([10.0, 8.0], dtype=np.float64)
        self.t_params = np.array([5.0,  2.0], dtype=np.float64)

        # Larger P → bigger Kalman gain → estimator actually adapts
        self.p_P = np.eye(2) * 100.0
        self.t_P = np.eye(2) * 100.0
        self.lam = 0.98

        # ---------- Features (8 now — added integral term for temp) ----------
        self.n_features = 8
        self.n_actions  = 3

        # Integral accumulator for temperature error
        self._t_err_integral = 0.0
        self._integral_decay = 0.99   # slow decay prevents windup
        self._integral_clip  = 5.0

        # ---------- Actor ----------
        self.W = np.zeros((self.n_actions, self.n_features), dtype=np.float64)
        self.b = np.zeros(self.n_actions, dtype=np.float64)

        # Warm start
        self.W[0, 0] =  2.0   # inlet  ← p_err
        self.W[1, 0] = -2.0   # outlet ← p_err (negative)
        self.W[2, 1] =  2.0   # heater ← t_err
        self.W[2, 7] =  0.5   # heater ← t_err integral (new feature at idx 7)

        self.log_std     = np.full(self.n_actions, -2.0, dtype=np.float64)
        self.log_std_min = -3.0

        # Higher lr — reward scale is ~-1500, need larger steps
        self.lr_actor = 0.008
        self.lr_std   = 0.002

        # ---------- Reward normalisation ----------
        # Running stats to normalise returns before computing advantages
        self._ret_mean = 0.0
        self._ret_var  = 1.0
        self._ret_n    = 0
        self._ret_lr   = 0.01   # exponential moving average rate

        # ---------- Critic ----------
        self.V_w = np.zeros(self.n_features, dtype=np.float64)
        self.V_b = 0.0
        self.lr_value = 0.02   # faster critic to keep up with actor

        # ---------- RL Parameters ----------
        self.gamma      = 0.98
        self.gae_lambda = 0.95

        # ---------- Safety ----------
        self.SAFE_P = 85.0
        self.SAFE_T = 85.0

        # ---------- Gradient clipping ----------
        self.grad_clip   = 1.0
        self.weight_clip = 10.0

        # ---------- Buffers ----------
        self._traj_features    = []
        self._traj_raw_actions = []
        self._traj_rewards     = []
        self._traj_values      = []

        self.last_obs    = None
        self.last_action = None

        self.max_steps     = 200
        self._step         = 0
        self._episode_done = True

    # ------------------------------------------------------------------

    def reset(self):
        self._traj_features.clear()
        self._traj_raw_actions.clear()
        self._traj_rewards.clear()
        self._traj_values.clear()
        self.last_obs        = None
        self.last_action     = None
        self._step           = 0
        self._episode_done   = False
        self._t_err_integral = 0.0   # reset integral each episode

    def notify_done(self, terminated_or_truncated: bool):
        if terminated_or_truncated:
            self._episode_done = True

    def _auto_reset_if_needed(self):
        if self._episode_done or self._step >= self.max_steps:
            self.reset()

    # ------------------------------------------------------------------

    def _safe_rls_update(self, params, P, x, y, lam):
        try:
            Px    = P @ x
            denom = lam + x @ Px
            if abs(denom) < 1e-10:
                return params, P
            k        = Px / denom
            residual = y - x @ params
            new_params = params + k * residual
            new_P      = (P - np.outer(k, Px)) / lam
            new_P     += np.eye(len(x)) * 1e-4
            if np.any(~np.isfinite(new_params)) or np.any(~np.isfinite(new_P)):
                return params, P
            np.fill_diagonal(new_P, np.clip(np.diag(new_P), 0, 1e6))
            return np.clip(new_params, 0.1, 50.0), new_P
        except Exception:
            return params, P

    def _update_rls(self, obs, action, next_obs):
        p, t, _, _   = obs
        p2, t2, _, _ = next_obs
        inlet, outlet, heater = action

        x = np.array([inlet, -outlet])
        self.p_params, self.p_P = self._safe_rls_update(
            self.p_params, self.p_P, x, float(p2 - p), self.lam)

        x = np.array([heater, -t / 100.0])
        self.t_params, self.t_P = self._safe_rls_update(
            self.t_params, self.t_P, x, float(t2 - t), self.lam)

    # ------------------------------------------------------------------

    def _features(self, obs):
        p, t, pt, tt = obs

        p_err = float(pt - p) / 100.0
        t_err = float(tt - t) / 100.0

        # Update and clip integral
        self._t_err_integral = np.clip(
            self._t_err_integral * self._integral_decay + t_err,
            -self._integral_clip, self._integral_clip
        )

        dist  = np.sqrt(p_err ** 2 + t_err ** 2)

        a_raw = self.p_params[0] if np.isfinite(self.p_params[0]) else 10.0
        c_raw = self.t_params[0] if np.isfinite(self.t_params[0]) else 5.0

        a = np.clip(a_raw / 20.0, 0.0, 2.0)
        c = np.clip(c_raw / 10.0, 0.0, 2.0)

        f = np.array([
            p_err,
            t_err,
            p_err ** 2 * np.sign(p_err),
            t_err ** 2 * np.sign(t_err),
            dist,
            a,
            c,
            self._t_err_integral / self._integral_clip,  # normalised integral
        ], dtype=np.float64)

        return np.where(np.isfinite(f), f, 0.0)

    # ------------------------------------------------------------------

    def _policy(self, f):
        pre  = np.clip(self.W @ f + self.b, -10.0, 10.0)
        mean = np.tanh(pre) * 0.5 + 0.5
        std  = np.exp(np.clip(self.log_std, self.log_std_min, 0.0))
        raw  = mean + std * np.random.randn(self.n_actions)
        return mean, std, raw

    # ------------------------------------------------------------------

    def act(self, observation):
        self._auto_reset_if_needed()

        if self.last_obs is not None and self.last_action is not None:
            self._update_rls(self.last_obs, self.last_action, observation)

        f              = self._features(observation)
        mean, std, raw = self._policy(f)
        action         = np.clip(raw, 0.0, 1.0)

        p, t, _, _ = observation
        if p > self.SAFE_P:
            action[0] = 0.0
            action[1] = 1.0
        if t > self.SAFE_T:
            action[2] = 0.0

        value = float(np.dot(self.V_w, f) + self.V_b)
        value = value if np.isfinite(value) else 0.0

        self._traj_features.append(f.copy())
        self._traj_raw_actions.append(raw.copy())
        self._traj_values.append(value)

        self.last_obs    = observation.copy()
        self.last_action = action.copy()
        self._step      += 1

        return action.astype(np.float32)

    # ------------------------------------------------------------------

    def _normalise_returns(self, returns):
        """Online return normalisation — keeps gradient scale consistent."""
        self._ret_n   += 1
        batch_mean     = returns.mean()
        batch_var      = returns.var() + 1e-8
        self._ret_mean += self._ret_lr * (batch_mean - self._ret_mean)
        self._ret_var  += self._ret_lr * (batch_var  - self._ret_var)
        normalised = (returns - self._ret_mean) / (np.sqrt(self._ret_var) + 1e-8)
        return np.clip(normalised, -10.0, 10.0)

    def _update(self, truncated: bool):
        T = len(self._traj_rewards)
        if T < 2:
            self._clear_buffers()
            return

        rewards = np.array(self._traj_rewards, dtype=np.float64)
        if not np.all(np.isfinite(rewards)):
            self._clear_buffers()
            return

        if truncated:
            last_f    = self._traj_features[-1]
            bootstrap = float(np.dot(self.V_w, last_f) + self.V_b)
            bootstrap = bootstrap if np.isfinite(bootstrap) else 0.0
        else:
            bootstrap = 0.0

        values = np.array(self._traj_values + [bootstrap], dtype=np.float64)
        values = np.where(np.isfinite(values), values, 0.0)

        # GAE
        advantages = np.zeros(T, dtype=np.float64)
        gae = 0.0
        for i in reversed(range(T)):
            delta         = rewards[i] + self.gamma * values[i+1] - values[i]
            gae           = delta + self.gamma * self.gae_lambda * gae
            advantages[i] = gae

        returns = np.clip(advantages + values[:-1], -1e4, 1e4)

        # Normalise returns for stable critic learning
        returns_norm = self._normalise_returns(returns)

        adv_std = advantages.std()
        if adv_std > 1e-8:
            advantages = (advantages - advantages.mean()) / (adv_std + 1e-8)
        else:
            advantages = np.zeros_like(advantages)
        advantages = np.clip(advantages, -5.0, 5.0)

        std = np.exp(np.clip(self.log_std, self.log_std_min, 0.0))

        # Actor update
        dW        = np.zeros_like(self.W)
        db        = np.zeros_like(self.b)
        d_log_std = np.zeros_like(self.log_std)

        for f, raw, A in zip(self._traj_features, self._traj_raw_actions, advantages):
            pre      = np.clip(self.W @ f + self.b, -10.0, 10.0)
            mean_s   = np.tanh(pre) * 0.5 + 0.5
            dtanh    = 0.5 * (1.0 - np.tanh(pre) ** 2)
            residual = (raw - mean_s) / (std ** 2 + 1e-8)
            grad     = residual * dtanh * A
            dW      += np.outer(grad, f)
            db      += grad
            d_log_std += np.clip(
                (raw - mean_s) ** 2 / (std ** 2 + 1e-8) - 1.0, -5.0, 5.0
            ) * A

        dW /= T
        db /= T

        dW_norm = np.linalg.norm(dW)
        if dW_norm > self.grad_clip:
            dW *= self.grad_clip / (dW_norm + 1e-8)

        self.W       += self.lr_actor * dW
        self.b       += self.lr_actor * db
        self.log_std += self.lr_std * d_log_std / T
        self.log_std  = np.clip(self.log_std, self.log_std_min, 0.0)

        self.W = np.clip(self.W, -self.weight_clip, self.weight_clip)
        self.b = np.clip(self.b, -self.weight_clip, self.weight_clip)

        if not np.all(np.isfinite(self.W)) or not np.all(np.isfinite(self.b)):
            self.W = np.zeros((self.n_actions, self.n_features), dtype=np.float64)
            self.b = np.zeros(self.n_actions, dtype=np.float64)
            self.W[0, 0] =  2.0
            self.W[1, 0] = -2.0
            self.W[2, 1] =  2.0
            self.W[2, 7] =  0.5

        # Critic update (normalised returns)
        F      = np.array(self._traj_features, dtype=np.float64)
        v_pred = F @ self.V_w + self.V_b
        errors = np.clip(returns_norm - v_pred, -1e3, 1e3)
        self.V_w += self.lr_value * (F.T @ errors) / T
        self.V_b += self.lr_value * errors.mean()

        if not np.all(np.isfinite(self.V_w)):
            self.V_w = np.zeros(self.n_features, dtype=np.float64)
            self.V_b = 0.0

        self._clear_buffers()

    def _clear_buffers(self):
        self._traj_features.clear()
        self._traj_raw_actions.clear()
        self._traj_rewards.clear()
        self._traj_values.clear()

    # ------------------------------------------------------------------

    def reward_function(self, state, action, next_state, terminated, truncated):
        _, _, tp, tt = state
        p2, t2, _, _ = next_state

        reward = -(abs(p2 - tp) + abs(t2 - tt))
        if terminated:
            reward -= 100.0

        self._traj_rewards.append(float(reward))

        if terminated or truncated:
            self._update(truncated=truncated)
            self.notify_done(True)

        return reward


    # ── Checkpoint: save / load ────────────────────────────────────────

    def save(self, path: str = "checkpoint.npz"):
        """
        Save all learned parameters to a .npz file.

        Usage (after training):
            agent.save("checkpoint.npz")
        """
        np.savez(
            path,
            W          = self.W,
            b          = self.b,
            log_std    = self.log_std,
            V_w        = self.V_w,
            V_b        = np.array([self.V_b]),
            p_params   = self.p_params,
            t_params   = self.t_params,
            p_P        = self.p_P,
            t_P        = self.t_P,
            ret_mean   = np.array([self._ret_mean]),
            ret_var    = np.array([self._ret_var]),
            ret_n      = np.array([self._ret_n]),
        )
        print(f"  Checkpoint saved → {path}")

    def load(self, path: str = "checkpoint.npz"):
        """
        Load learned parameters from a .npz file.
        Call this on a freshly constructed agent before evaluation.

        Usage:
            agent = ParticipantAgent(env.action_space, env.observation_space)
            agent.load("checkpoint.npz")
        """
        data = np.load(path)
        self.W          = data["W"]
        self.b          = data["b"]
        self.log_std    = data["log_std"]
        self.V_w        = data["V_w"]
        self.V_b        = float(data["V_b"][0])
        self.p_params   = data["p_params"]
        self.t_params   = data["t_params"]
        self.p_P        = data["p_P"]
        self.t_P        = data["t_P"]
        self._ret_mean  = float(data["ret_mean"][0])
        self._ret_var   = float(data["ret_var"][0])
        self._ret_n     = int(data["ret_n"][0])
        print(f"  Checkpoint loaded ← {path}")
        print(f"    W norm   : {np.linalg.norm(self.W):.4f}")
        print(f"    log_std  : {self.log_std.round(3)}")
        print(f"    p_params : {self.p_params.round(3)}")
        print(f"    t_params : {self.t_params.round(3)}")