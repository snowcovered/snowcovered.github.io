// D has mean p.D. Break the triangular density at its mode and at every economic kink.
const nodes=[0.1834346424956498,0.525532409916329,0.7966664774136267,0.9602898564975363]
const weights=[0.362683783378362,0.3137066458778873,0.2223810344533745,0.1012285362903763]
export function G({D=100,a=0,dist},z){
 if(!a)return +(D>z)
 if(dist==='two')return (+(D-a>z)+ +(D+a>z))/2
 const t=Math.max(-1,Math.min(1,(z-D)/a))
 return t<0?1-(1+t)**2/2:(1-t)**2/2
}
export function pdf({D=100,a=0,dist},z){
 return !a||dist==='two'?0:Math.max(0,a-Math.abs(z-D))/(a*a)
}
export function quadrature(p,fn,breaks=[]){
 const {D=100,a=0,dist}=p
 if(!a){fn(D,1);return}
 if(dist==='two'){fn(D-a,0.5);fn(D+a,0.5);return}
 const grid=[D-a,D,D+a,...breaks.filter(x=>x>D-a&&x<D+a)].sort((x,y)=>x-y)
 for(let i=1;i<grid.length;i++){
   const mid=(grid[i]+grid[i-1])/2, half=(grid[i]-grid[i-1])/2
   if(half===0)continue
   for(let j=0;j<4;j++){
     const l=mid-half*nodes[j],r=mid+half*nodes[j],w=weights[j]*half
     fn(l,w*pdf(p,l));fn(r,w*pdf(p,r))
   }
 }
}
export function integrate(p,f,breaks=[]){
 let sum=0; quadrature(p,(x,w)=>{sum+=w*f(x)},breaks);return sum
}
export function mean(p,f,breaks=[]){
 const out={}
 quadrature(p,(x,w)=>{const a=f(x); for(const k in a) out[k]=(out[k]??0)+w*a[k]},breaks)
 return out
}
export const baseParams={D:100,delta:1,s:20,b:80,p:50,K:20,a:20,dist:'tri'}
export const common={
 a:{key:'a',label:'需求半宽 a',value:20,min:0,max:40,step:1},
 K:{key:'K',label:'容量 K',value:20,min:0,max:40,step:1},
 p:{key:'p',label:'后市价 p',value:50,min:20,max:80,step:1},
 dist:{key:'dist',label:'需求分布',value:'tri',options:[['tri','对称三角'],['two','等权两点']]}
}
export function controls(model){return model.params.map(x=>typeof x==='string'?common[x]:x)}
export function defaults(model){
 return {...baseParams,...Object.fromEntries(controls(model).map(x=>[x.key,x.value]))}
}
export function evaluate(model,q,p){
 const res=model.solve(q,p)
 if(!res)return null
 const cost=Object.values(res.parts).reduce((a,b)=>a+b,0)
 if(!Number.isFinite(cost)) throw Error(model.title+' q='+q+' 非有限成本')
 return {...res,cost}
}
export const domain=(model,p)=>({lo:30,hi:170,step:1,unit:'单位',money:'元',...model.grid?.(p)})
export const tolerance=(...xs)=>1e-7+1e-10*Math.max(1,...xs.map(Math.abs))
export function series(model,p,fixed=false){
 const grid=domain(model,p)
 const env=fixed?{...p,a:0,fixed:true}:{...p,fixed:false}
 const n=Math.round((grid.hi-grid.lo)/grid.step)
 const rows=Array.from({length:n+1},(_,i)=>{
    const q=+(grid.lo+i*grid.step).toFixed(9)
    const res=evaluate(model,q,env)
    return {q,...res,feasible:!!res}
 })
 let checks=0,ups=[]
 for(const [i,r] of rows.entries()){
   const next=rows[i+1],third=rows[i+2]
   if(!r.feasible||!next?.feasible)continue
   r.m=r.cost-next.cost;r.value=r.m/grid.step
   if(!third?.feasible)continue
   r.second=r.cost+third.cost-2*next.cost
   checks++
   if(r.second < -tolerance(r.cost,next.cost,third.cost)){ups.push(i);r.rise=true}
 }
 return {grid,rows,ups,checks,fixed}
}
