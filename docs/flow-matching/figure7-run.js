import {solveNet,coverage} from './figure7-math.js';
const references=new Map();
export function evaluateNet({step,params,initial,n,method}){
  const weights=params.map(row=>Float64Array.from(row));
  const frames=solveNet(weights,initial,n,method),last=frames[n];
  const {fraction,counts}=coverage(last);
  const tv=(1-fraction+counts.reduce((s,x)=>s+Math.abs(x/(initial.length/2)-.125),0))/2;
  const key=step+'-'+initial[0]+'-'+initial[1];
  if(!references.has(key))references.set(key,solveNet(weights,initial.slice(0,256),192,'heun').at(-1));
  const ref=references.get(key);
  const delta=Math.sqrt(ref.reduce((s,x,i)=>s+(x-last[i])**2,0)/(ref.length/2));
  return {frames,fraction,tv,delta};
}
