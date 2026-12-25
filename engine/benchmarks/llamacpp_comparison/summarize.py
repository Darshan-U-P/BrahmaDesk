"""Regenerate reports from any complete or interrupted comparison directory."""
import csv,json,math,random,re,statistics as S,sys
from pathlib import Path
D=Path(sys.argv[1])
M=json.loads((D/'manifest.json').read_text(encoding='utf8'))
R=[json.loads(x) for x in (D/'comparison_raw.jsonl').read_text(encoding='utf8').splitlines() if x.strip()]
def pct(a,p):
    if not a:return None
    a=sorted(a);i=(len(a)-1)*p;lo=int(i);hi=min(lo+1,len(a)-1)
    return a[lo]+(a[hi]-a[lo])*(i-lo)
def stats(a):
    a=[float(x) for x in a if x is not None and math.isfinite(float(x))]
    if not a:return None
    return dict(n=len(a),mean=S.mean(a),median=S.median(a),sd=S.stdev(a) if len(a)>1 else None,
                min=min(a),max=max(a),p90=pct(a,.90),p95=pct(a,.95))
def fmt(x):
    return 'N/A' if x is None else f'{x:.2f}'
def number(x):
    try:return float(x)
    except (TypeError,ValueError):return None
def metrics(r):
    d=r.get('data') or {}; ss=r['samples']; e=r['engine_metrics'];w=e.get('weight',{});io=e.get('io_metrics',{})
    stream=e.get('stream',{});pipe=e.get('pipeline',{});kv=e.get('kv_memory',{})
    def peak(k):return max((s[k] for s in ss if s.get(k) is not None),default=None)
    def avg(k):
        a=[s[k] for s in ss if s.get(k) is not None];return S.mean(a) if a else None
    disk=[]
    for k,b in r.get('disk_before',{}).items():
        a=r.get('disk_after',{}).get(k,{})
        if 'read_bytes' in a and a['read_bytes']>=b['read_bytes']:disk.append(a['read_bytes']-b['read_bytes'])
    cuda_sizes=re.findall(r'CUDA0 model buffer size\s*=\s*([\d.]+) MiB',r['stderr'])
    cpu_sizes=re.findall(r'CPU_Mapped model buffer size\s*=\s*([\d.]+) MiB',r['stderr'])
    n=d.get('generated',0);pref=d.get('prefill_s',0);dec=d.get('decode_s',0);ints=d.get('interval_ms',[])
    def mib(x):return float(x)/(1<<20) if number(x) is not None else None
    out=dict(prefill_tps=d.get('input',0)/pref if pref else None,decode_tps=(n-1)/dec if dec and n>1 else None,
        ttft_s=d.get('ttft_s',pref),token_p90_ms=pct(ints,.9),token_p50_ms=pct(ints,.5),token_p95_ms=pct(ints,.95),generation_s=dec,wall_s=r['wall_s'],
        input_tokens=d.get('input'),output_tokens=n,peak_rss_mib=mib(peak('peak_wset') or peak('rss')),peak_private_mib=mib(peak('private')),
        peak_system_used_mib=mib(peak('system_used')),peak_gpu_used_mib=mib(peak('vram_bytes')),
        gpu_util_mean=avg('util'),gpu_temp_max_c=peak('temp_c'),gpu_power_mean_w=avg('power_w'),
        physical_disk_read_gib=sum(disk)/(1<<30) if disk else None,
        gpu_weight_mib=sum(map(float,cuda_sizes)) if cuda_sizes else mib(stream.get('gpu_peak_cached')),
        cpu_mapped_mib=sum(map(float,cpu_sizes)) if cpu_sizes else None,
        host_cache_mib=mib(w.get('host_cached')),pinned_mib=mib(pipe.get('pinned')),
        kv_vram_mib=mib(kv.get('vram')),kv_ram_mib=mib(kv.get('ram')),
        logical_weight_gib=(float(stream['bytes'])/(1<<30)) if 'bytes' in stream else None,
        h2d_weight_gib=(float(stream['gpu_upload'])/(1<<30)) if 'gpu_upload' in stream else None,
        file_read_p50_ms=number(io.get('file_read_p50_ms')),file_read_p95_ms=number(io.get('file_read_p95_ms')),
        queue_p95_ms=number(io.get('queue_p95_ms')),read_wait_p95_ms=number(io.get('read_wait_p95_ms')),
        expert_p95_ms=number(io.get('expert_service_p95_ms')),host_hits=number(io.get('host_hits')),
        host_misses=number(io.get('host_misses')),host_evictions=number(io.get('host_evictions')),
        gpu_hit_ratio=number(w.get('gpu_hit_ratio')),gpu_evictions=number(w.get('evicted')),
        weight_gap_ms=number(pipe.get('weight_gap_ms')),copy_ms=number(pipe.get('copy_ms')),
        gemv_ms=number(pipe.get('gemv_ms')),overlap_ms=number(pipe.get('overlap_ms')))
    return out
valid=[r for r in R if not r['issue'] and not r['warmup']]
configs=list(M['configs']); engines=['bhrama','llama'];summary={};pairs={}
for cfg in configs:
    summary[cfg]={}
    for eng in engines:
        rows=[r for r in valid if r['config']==cfg and r['engine']==eng]
        ms=[metrics(r) for r in rows]
        summary[cfg][eng]={k:stats([m[k] for m in ms]) for k in ms[0]} if ms else {}
    by={(r['pair'],r['engine']):r for r in valid if r['config']==cfg}
    paired=[]
    for n in range(M['pairs']):
        if (n,'bhrama') not in by or (n,'llama') not in by:continue
        b,l=by[n,'bhrama'],by[n,'llama'];bm,lm=metrics(b),metrics(l)
        ratio=bm['decode_tps']/lm['decode_tps']
        bi,li=b['data']['ids'],l['data']['ids']
        first=next((i for i,(x,y) in enumerate(zip(bi,li)) if x!=y),None)
        paired.append(dict(pair=n,ratio=ratio,percent=(ratio-1)*100,
                           first_token_difference=first,identical_ids=bi==li))
    ratios=[x['ratio'] for x in paired];ci=None
    if len(ratios)>=10:
        rng=random.Random(14012)
        boots=[S.median(rng.choices(ratios,k=len(ratios))) for _ in range(10000)]
        ci=[pct(boots,.025),pct(boots,.975)]
    pairs[cfg]=dict(records=paired,ratio=stats(ratios),median_ratio_bootstrap_95=ci)
result=dict(manifest=M,run_count=len(R),failures=[{k:r[k] for k in ('config','pair','warmup','engine','issue','exit_code')} for r in R if r['issue']],
            summary=summary,paired=pairs)
(D/'comparison_results.json').write_text(json.dumps(result,indent=2),encoding='utf8')
with (D/'comparison_summary.csv').open('w',newline='',encoding='utf8') as f:
    w=csv.writer(f);w.writerow(['config','engine','metric','n','mean','median','sd','min','max','p90','p95'])
    for cfg in configs:
        for eng in engines:
            for k,v in summary[cfg][eng].items():
                if v:w.writerow([cfg,eng,k,*[v[x] for x in ('n','mean','median','sd','min','max','p90','p95')]])
lines=['# Controlled benchmark report','',
       f"Preset: {M.get('preset','full')}. Output limit: {M['output_tokens']} tokens.",
       '',
       f"Recorded {len(R)} runs, including warm-ups. {len(valid)} measured runs completed with the required output length. "
       f"Expected {len(configs)*M['pairs']*2} measured runs. Failures and incomplete runs remain in the raw log.",
       '', 'Decode throughput counts the intervals after the first token. TTFT starts after model loading and context creation. '
       'Wall time includes loading, inference, reporting and cleanup. All table values are medians of successful measured runs.',
       '']
for cfg in configs:
    lines += [f'## {cfg}','','| Metric | BhramaEngine | llama.cpp |','|---|---:|---:|']
    for key,label in [('decode_tps','Decode tok/s'),('prefill_tps','Prefill tok/s'),('ttft_s','TTFT seconds'),
        ('token_p50_ms','Token P50 ms'),('token_p95_ms','Token P95 ms'),('generation_s','Decode seconds'),
        ('wall_s','Wall seconds'),('peak_rss_mib','Process peak RSS MiB'),('peak_system_used_mib','System used MiB'),
        ('peak_gpu_used_mib','Device-wide peak VRAM MiB'),('gpu_weight_mib','GPU weight cache peak / model buffer MiB'),
        ('gpu_util_mean','Device GPU utilization %'),('gpu_temp_max_c','GPU max temperature C'),
        ('gpu_power_mean_w','GPU mean power W'),('physical_disk_read_gib','Device-wide disk read GiB')]:
        vals=[summary[cfg][e].get(key) for e in engines]
        lines.append(f"| {label} | " + ' | '.join(fmt(v['median'] if v else None) for v in vals)+' |')
    p=pairs[cfg];ratio=p['ratio'];ci=p['median_ratio_bootstrap_95']
    lines += ['',f"Valid pairs {len(p['records'])}. Median paired decode ratio Bhrama / llama {fmt(ratio['median'] if ratio else None)}. "
              + (f"Bootstrap 95% interval {ci[0]:.2f}–{ci[1]:.2f}." if ci else 'Insufficient pairs for an interval.'),
              f"Identical token sequences in {sum(x['identical_ids'] for x in p['records'])} pairs. "
              'First differing positions are recorded in comparison_results.json.','']
    lines += ['### Bhrama streaming measurements','','| Metric | Median |','|---|---:|']
    for key in ('logical_weight_gib','h2d_weight_gib','file_read_p50_ms','file_read_p95_ms','queue_p95_ms',
                'read_wait_p95_ms','expert_p95_ms','host_cache_mib','host_hits','host_misses','host_evictions',
                'gpu_hit_ratio','gpu_evictions','weight_gap_ms','copy_ms','gemv_ms','overlap_ms','pinned_mib','kv_vram_mib','kv_ram_mib'):
        v=summary[cfg]['bhrama'].get(key)
        lines.append(f"| {key} | {fmt(v['median'] if v else None)} |")
    lines.append('')
lines += ['## Failures','',json.dumps(result['failures'],indent=2) if result['failures'] else 'No completed runs reported a failure.',
          '', '## Limitations','',
          'GPU telemetry and physical disk counters are device-wide and include other processes. Windows file cache may serve logical reads without physical reads. '
          'GPU weight cache peak and llama model buffer size measure different allocations. The latter includes all GPU model tensors. '
          'CPU-mapped model buffers are not equivalent to private committed RAM. Device sampling can miss short peaks. '
          'llama.cpp does not expose comparable expert-cache, per-read or weight-transfer metrics through this harness. '
          'No cold-cache reset or fixed power limit was applied. Thermal and background activity can affect results. '
          'Bootstrap intervals describe paired runs on this machine and do not establish general performance.',
          '', 'All individual timings, telemetry, output IDs, decoded text, exit codes and logs are in comparison_raw.jsonl.']
(D/'BhramaEngine_vs_llama_cpp_Benchmark_Report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print(f'Reports updated in {D}')
