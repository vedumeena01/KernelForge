// KernelForge external checks. Synthetic unit data only. Never export as benchmarks.
import test from 'node:test';
import assert from 'node:assert/strict';
import { summarize } from '../dashboard/metrics.mjs';
const row=(variant='naive',ms=4,patch={})=>({
  run_id:'unit-a',backend:'cuda',device:'unit-device',op:'matmul',shape:'31x37x17',
  variant,dtype:'fp32',scope:'kernel',status:'ok',correct:true,iterations:30,warmup:5,
  median_ms:ms,p95_ms:ms,min_ms:ms,max_ms:ms,mean_ms:ms,stddev_ms:0,
  gflops:null,gbps:null,reason:'',...patch
});
const make=(...rows)=>({schema_version:1,run_id:'unit-a',fixture:true,rows});
const out=(index,median_ms,speedup=null)=>({index,median_ms,speedup});
const check=(rows,want)=>assert.deepEqual(summarize(make(...rows)),want);
test('01 Empty results produce no data',()=>check([],[]));
test('02 Resolve a baseline even after its candidate',()=>check([row('tiled',2),row()],[out(0,2,2),out(1,4)]));
test('03 A slowdown stays below one',()=>check([row(),row('tiled',8)],[out(0,4),out(1,8,.5)]));
test('04 Never cross devices',()=>check([row(),row('tiled',2,{device:'other'})],[out(0,4),out(1,2)]));
test('05 Exclude another run entirely',()=>check([row('naive',4,{run_id:'unit-b'}),row('tiled',2)],[out(1,2)]));
test('06 Separate scope and shape',()=>check([row(),row('tiled',1,{scope:'end_to_end'}),row('tiled',1,{shape:'32x32x32'})],[out(0,4),out(1,1),out(2,1)]));
test('07 Do not trust failures and incorrect rows',()=>check([row('naive',4,{correct:false}),row('tiled',1),row('x',1,{status:'skipped'}),row('y',42,{status:'failed'})],[out(1,1)]));
test('08 No invalid numeric values or coercion',()=>check([0,-1,'1',null,NaN,Infinity].map((n,i)=>row('x'+i,n)),[]));
test('09 No truthy strings or fake counts',()=>check([row('x',1,{correct:'true'}),row('y',2,{iterations:0}),row('z',1,{warmup:-1})],[]));
test('10 No ambiguous duplicates',()=>assert.throws(()=>summarize(make(row(),row('naive',3)))));
test('11 Reduction and vector use different baselines',()=>{
 const r={op:'reduce',shape:'1003'},v={op:'vector',shape:'1003'};
 check([row('basic',6,r),row('warp',4,r),row('unfused',3,v),row('fused',2,v)],[out(0,6),out(1,4,1.5),out(2,3),out(3,2,1.5)]);
});
test('12 Transpose copy never becomes a speedup',()=>{
 const p={op:'transpose',shape:'31x37'};
 check([row('naive',7,p),row('copy',1,p),row('padded',3,p)],[out(0,7),out(1,1),out(2,3,7/3)]);
});
test('13 CPU, GPU and invalid backend combinations',()=>{
 const cpu={scope:'compute',backend:'cpu',device:'CPU'};
 check([row('reference',5,cpu),row('tiled',2),row('naive',3,{scope:'compute'}),row('z',1,{backend:'cpu'})],[out(0,5),out(1,2)]);
});
test('14 Reject malformed document headers',()=>{
 for(const d of [{...make(),schema_version:2},{...make(),rows:null},{...make(),run_id:''},null])
   assert.throws(()=>summarize(d));
});
test('15 Transfer durations have no speedup',()=>check([row('naive',2,{scope:'h2d'}),row('tiled',1,{scope:'h2d'})],[out(0,2),out(1,1)]));
test('16 Retain full precision without mutating source',()=>{
 const data=make(row('naive',5),row('tiled',3));const before=structuredClone(data);
 assert.deepEqual(summarize(data),[out(0,5),out(1,3,5/3)]);assert.deepEqual(data,before);
});
