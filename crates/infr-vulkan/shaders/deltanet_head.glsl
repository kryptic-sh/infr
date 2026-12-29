// Value-head to key/query-head mapping (`Op::DeltaNet::grouped_heads`).
// Tiled (qwen35/qwen4exp): h % nk. Grouped (`-DGROUPED_HEADS`, qwen3next): h / (nv / nk).
uint deltanet_khid(uint h, uint nv, uint nk) {
#ifdef GROUPED_HEADS
    return h / (nv / nk);
#else
    return h % nk;
#endif
}
