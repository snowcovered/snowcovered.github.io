import {randomStream} from './matching-math.js';
export function risks(a,b,p,v){
  const m=p*a+(1-p)*b,K=p*(1-p)*(a-b)**2;
  return {m,K,fm:(v-m)**2,cfm:p*(v-a)**2+(1-p)*(v-b)**2,g:2*(v-m)};
}
// Use one stream for the first sample and an independent stream for the rest.
// Changing B preserves the full single-sample trajectory.
export function descent(a,b,p,v0,lr,B,seed,n=80){
  const {m,K}=risks(a,b,p,v0),one=randomStream(seed),rest=randomStream((seed^0x9e3779b9)>>>0);
  const sample=r=>r.uniform()<p?a:b;
  const path=[{v:[v0,v0,v0]}];
  for(let j=0;j<n;j++){
    const first=sample(one),old=path[j].v;
    let sum=first;
    for(let i=1;i<B;i++)sum+=sample(rest);
    const labels=[first,sum/B,m],g=old.map((v,i)=>2*(v-labels[i]));
    path.push({v:old.map((v,i)=>v-lr*g[i]),g,labels,expected:2*(old[0]-m)});
  }
  return {m,K,path};
}
