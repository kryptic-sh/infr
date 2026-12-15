# Scores TOL lines of qwen3-0.6b deep runs against DEEP_TABLE (kl_max, kl_mean, cos_min, dev_max, top-1 misses).
function v(k,  i,a){ for(i=1;i<=NF;i++){ split($i,a,"="); if(a[1]==k) return a[2] } }
/^TOL/ {
  p=v("pair"); sub(/-ref$/,"",p); if (p ~ /cpuprod/) next
  cls=""
  if (p=="gpu") cls="Int8"
  else if (p=="gpu-float" || p=="gpu-float-ub32") cls="Float"
  else if (p=="gpu-kv-q8-float") cls="KvQ8"
  if (cls=="") { unsc[p]=1; next }
  if (cls=="Float") { K=2.0e-4; M=1.4e-5; C=0.9998; Dv=2.5e-3; T=1; N=(cls=="Float"?0.25:1.0) }
  if (cls=="Int8")  { K=4.0e-2; M=2.4e-3; C=0.9514; Dv=2.9e-2; T=1; N=(cls=="Float"?0.25:1.0) }
  if (cls=="KvQ8")  { K=1.5e-1; M=6.4e-3; C=0.8539; Dv=8.2e-2; T=3; N=1.0 }
  split(v("top1"),t,"/"); miss=t[2]-t[1]
  bad=""
  if (v("kl_max")+0>K) bad=bad sprintf(" kl_max %s>%g",v("kl_max"),K)
  if (v("kl_mean")+0>M) bad=bad sprintf(" kl_mean %s>%g",v("kl_mean"),M)
  if (v("cos_min")+0<C) bad=bad sprintf(" cos %s<%g",v("cos_min"),C)
  if (v("dev_max")+0>Dv) bad=bad sprintf(" dev %s>%g",v("dev_max"),Dv)
  if (miss>0 && v("widest_miss")+0>N) bad=bad sprintf(" top1_miss %d (widest %s>%g)",miss,v("widest_miss"),N)
  if (v("rank_max")+0>T) bad=bad sprintf(" rank_max %s>%d",v("rank_max"),T)
  printf "%-28s %-7s %-6s kl_max=%s %s\n", p, v("phase"), cls, v("kl_max"), (bad==""?"ok":"OVER" bad)
}
END { for (u in unsc) printf "unscored: %s\n", u }
