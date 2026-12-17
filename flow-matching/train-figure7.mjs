// Run with Node 24: node train-figure7.mjs [output file]. No dependencies.
// Synthetic 4x4 checkerboard as in §3.1. Online CFM training with Adam and EMA.
import {writeFileSync} from 'node:fs';
import {randomStream} from './matching-math.js';
import {dims,forward,buffers} from './figure7-math.js';
const batch=256,steps=20000,seed=3162026,train=randomStream(seed),A=buffers(),D=buffers();
const make=()=>dims.slice(1).map((out,i)=>new Float64Array(out*(1+dims[i])));
const W=make(),G=make(),M=make(),V=make(),ema=make();
for(let l=0;l<3;l++){
  const n=dims[l];
  for(let i=0;i<W[l].length;i++)W[l][i]=i%(n+1)===0?0:train.normal()*Math.sqrt((l===2?.025:1.8)/n);
  ema[l].set(W[l]);
}
function sample(r,params,update){
  const ex=r.normal(),ey=r.normal(),t=r.uniform(),cell=Math.floor(r.uniform()*8);
  const row=cell>>1,col=2*(cell%2)+(row%2);
  const x=1.6*(col+r.uniform()-2),y=1.6*(row+r.uniform()-2);
  const v=forward(params,A,ex+t*(x-ex),ey+t*(y-ey),t);
  const dx=v[0]-(x-ex),dy=v[1]-(y-ey);
  if(update){
    D[3][0]=2*dx/batch;D[3][1]=2*dy/batch;
    for(let l=2;l>=0;l--){
      const w=W[l],g=G[l],p=A[l],q=A[l+1],d=D[l],up=D[l+1],n=p.length;
      d.fill(0);
      for(let i=0,k=0;i<q.length;i++){
        const delta=up[i]*(l===2||q[i]>=0?1:.12);
        g[k++]+=delta;
        for(let j=0;j<n;j++,k++){
          g[k]+=delta*p[j];
          if(l)d[j]+=delta*w[k];
        }
      }
    }
  }
  return dx*dx+dy*dy;
}
const snapshots=[];
for(let step=0;step<=steps;step++){
  if(step){
    for(const a of G)a.fill(0);
    for(let b=0;b<batch;b++)sample(train,W,true);
    const lr=.00026+.00225*(1+Math.cos(Math.PI*step/steps))/2;
    const alpha=lr*Math.sqrt(1-.999**step)/(1-.9**step);
    const weight=Math.max(.008,1/step);
    for(let l=0;l<3;l++){
      for(let j=0;j<W[l].length;j++){
        const g=G[l][j];
        M[l][j]=.9*M[l][j]+.1*g;V[l][j]=.999*V[l][j]+.001*g*g;
        W[l][j]-=alpha*M[l][j]/(Math.sqrt(V[l][j])+1e-8);
        ema[l][j]+=weight*(W[l][j]-ema[l][j]);
      }
    }
  }
  if([0,200,1500,6000,20000].includes(step)){
    const params=ema.map(w=>Array.from(w,Math.fround)),rng=randomStream(91072);
    let loss=0;
    for(let j=0;j<16384;j++)loss+=sample(rng,params,false)/16384;
    snapshots.push({step,loss,params});
    console.log({step,loss});
    writeFileSync(process.argv[2]||'figure7-weights.js','export const checkpoints='+JSON.stringify(snapshots)+';\n');
  }
}
