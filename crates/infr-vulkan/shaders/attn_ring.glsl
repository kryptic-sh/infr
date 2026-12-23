// The SWA ring cache's row mapping: `rcap` is the cache's row capacity (`pc.cap`, the total
// cache elements, over the row width; 0 where there is no capacity) and key/value position `j`
// lives at row `RROW(j)`. The ring only recycles rows whose positions the sliding window already
// excludes, so on a full-context cache (every live position below `rcap`) `RROW` is the identity.
//
// The include site declares `pc.cap` and `pc.nkv`, passes its head dim as HDIM, and names the
// capacity `rcap` where it expands `RROW`.
#ifndef ATTN_RING_GLSL
#define ATTN_RING_GLSL
#define ATTN_RING_CAPACITY(HDIM) ((pc.cap > 0u) ? pc.cap / (pc.nkv * (HDIM)) : 0u)
#define RROW(j) ((rcap > 0u) ? ((j) % rcap) : (j))
#endif
