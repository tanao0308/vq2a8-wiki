import csv, json, statistics, collections, bisect
from pathlib import Path
from decimal import Decimal
root=Path(r'C:\Users\t00958607\Desktop\profiling\vq2a8')
versions=[('baseline','基线ascend版本/ep0', '26'),('vq_off','ascend vq版本关闭vq量化/ep0','26'),('vq','ascend vq版本开启vq量化/ep0','8'),('fill','ascend vq版本开启vq量化+fill消除','8'),('dispatch_off','vq+fill消除+dispatch关闭/ep0','8'),('dispatch','vq+fill消除+dispatch合并/ep0','20'),('multi','vq+fill消除+dispatch合并+共享专家多流/ep0','2'),('multi_ep1','vq+fill消除+dispatch合并+共享专家多流/ep1','2')]
interesting=['Fill','ZerosLike','MoeInitRoutingV3','MoeDistributeDispatchV3','MoeDistributeCombineV3','GroupedMatmul','SwigluGroupQuant','QuantBatchMatmulV3','DynamicMxQuant','mixed_w2w4_moe_ffn_v4','_prepare_activation_kernel','_prepare_routed_quantized_kernel','_prefill_metadata_kernel','_sanitize_device_counts_kernel','_finish_full_ffn_kernel','_reduce_full_ffn_validity_kernel','MoeFinalizeRoutingV2']
result={}
for name,path,stream in versions:
 f=root/path/'kernel_details.csv'; rows=[]; other=[]
 with f.open(encoding='utf-8-sig',newline='') as h:
  for line,r in enumerate(csv.DictReader(h),2):
   if r['Stream ID']==stream:
    r['line']=line;r['t']=Decimal(r['Start Time(us)'].strip());r['d']=Decimal(r['Duration(us)']);rows.append(r)
   elif name.startswith('multi'):
    r['line']=line;r['t']=Decimal(r['Start Time(us)'].strip());r['d']=Decimal(r['Duration(us)']);other.append(r)
 starts=[i for i,r in enumerate(rows) if r['Type']=='HcPre' and '1,4,4096' in r['Input Shapes']]
 other.sort(key=lambda r:r["t"]); times=[r["t"] for r in other]
 windows=[]
 for j in range(0,len(starts)-2,2):
  a,b,c=starts[j:j+3]
  if not any('VllmAscendQuantLightningIndexerV2' in r['Name'] for r in rows[a:b]):continue
  ffn=rows[b:c];t0=rows[b]['t'];t1=rows[c]['t'];relevant=other[bisect.bisect_left(times,t0):bisect.bisect_left(times,t1)] if len(windows)<100 else []
  shared=[r for r in relevant if r['Stream ID']=='191']; core=[r for r in ffn if r['Type']=='mixed_w2w4_moe_ffn_v4']
  shared_sum=sum((r['d'] for r in shared),Decimal(0)); overlap=sum((max(Decimal(0),min(x['t']+x['d'],y['t']+y['d'])-max(x['t'],y['t'])) for x in shared for y in core),Decimal(0))
  by=collections.defaultdict(list)
  for r in ffn:by[r['Type']].append(float(r['d']))
  windows.append({'shared_sum':float(shared_sum),'core_shared_overlap':float(overlap),'ffn':float(sum(r['d'] for r in ffn)),'layer':float(sum(r['d'] for r in rows[a:c])),'span':float(t1-t0),'layer_span':float(t1-rows[a]['t']),'lines':[rows[a]['line'],rows[b]['line'],rows[c]['line']],'types':{k:[len(v),sum(v)] for k,v in by.items()},'other':[(r['Stream ID'],r['Type'],float(r['t']-t0),float(r['d'])) for r in relevant]})
 w=windows[:100]; med=lambda key:round(statistics.median(v[key] for v in w),3)
 def typ(k):
  return [round(statistics.median(v['types'].get(k,[0,0])[0] for v in w),3),round(statistics.median(v['types'].get(k,[0,0])[1] for v in w),3)]
 result[name]={'path':str(f),'stream':stream,'candidate_count':len(windows),'sample_count':len(w),'median':{k:med(k) for k in ['ffn','layer','span','layer_span','shared_sum','core_shared_overlap']},'types':{k:typ(k) for k in interesting},'sample11':windows[10] if len(windows)>10 else None}
 print(name,result[name]['candidate_count'],result[name]['median'])
 print(' '.join(f'{k}={v}' for k,v in result[name]['types'].items() if v[0]))
 if name.startswith('multi'):print('other sample',result[name]['sample11']['other'])
output=Path(__file__).with_name('C4耗时统计.json');output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')


