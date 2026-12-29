// Per-key-dim KDA log-decay (`Op::Kda`):
// - `has_lb == 0`: `a_coef * softplus(z)` (`kimi-linear`)
// - `has_lb != 0`: `lb * sigmoid((-a_coef) * z) = lb * (1 / (1 + exp(a_coef * z)))`
//   (`kimi-k3` / `kimi-k31` / `glm5-next`)
float kda_log_decay(float z, float ac, uint has_lb, float lb) {
    if (has_lb != 0u) {
        return lb * (1.0 / (1.0 + exp(ac * z)));
    }
    float sp = max(z, 0.0) + log(1.0 + exp(-abs(z)));
    return ac * sp;
}
