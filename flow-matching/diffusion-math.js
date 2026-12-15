// One deterministic stream for each (seed, path, coordinate). The prefix
// does not depend on how many other paths are requested, or how often we draw.
function mix32(x){
  x=Math.imul(x^(x>>>16),0x7feb352d);
  x=Math.imul(x^(x>>>15),0x846ca68b);
  return (x^(x>>>16))>>>0;
}
function normalStream(seed,id){
  let s=mix32((seed>>>0)^mix32(id+1)),spare=null;
  function uniform(){
    // Mulberry32, with a half-unit offset to avoid log(0).
    let v=s=(s+0x6d2b79f5)>>>0;
    v=Math.imul(v^(v>>>15),v|1);
    v^=v+Math.imul(v^(v>>>7),v|61);
    return (((v^(v>>>14))>>>0)+.5)/4294967296;
  }
  return ()=>{
    if(spare!==null){const z=spare;spare=null;return z}
    const r=Math.sqrt(-2*Math.log(uniform())),angle=2*Math.PI*uniform();
    spare=r*Math.sin(angle);
    return r*Math.cos(angle);
  };
}
export function bridge(seed,id,n){
  if(!Number.isInteger(n)||n<1||(n&(n-1)))throw new RangeError('Expected a dyadic grid');
  const w=new Float64Array(n+1),normal=normalStream(seed,id);
  w[n]=normal();
  for(let width=n;width>1;width/=2){
    const deviation=Math.sqrt(width/n)*.5;
    for(let j=0;j<n;j+=width)
      w[j+width/2]=(w[j]+w[j+width])*.5+deviation*normal();
  }
  return w;
}
export function noiseScale(n,alpha){return n**(.5-alpha)}
export function sectionStats(paths,k,scale){
  const values=new Float64Array(paths.length);
  let mean=0,ss=0,max=0;
  paths.forEach((path,j)=>{
    const x=values[j]=scale*path[k],delta=x-mean;
    mean+=delta/(j+1);ss+=delta*(x-mean);
    max=Math.max(max,Math.abs(x));
  });
  return {values,mean,variance:ss/(paths.length-1),max};
}
export function histogram(values,limit,count){
  const step=2*limit/count,density=new Float64Array(count);
  for(const x of values){
    const j=Math.max(0,Math.min(count-1,Math.floor((x+limit)/step)));
    density[j]+=1/(values.length*step);
  }
  return {density,step};
}

export const startPoint=[1.2,.5];
export const drifts={
  rotation:{
    tex:'u(x,y)=(-y,x)',
    at:([x,y])=>[-y,x],
    exact:([x,y],t)=>[x*Math.cos(t)-y*Math.sin(t),x*Math.sin(t)+y*Math.cos(t)]
  },
  ou:{
    tex:'u(x,y)=(-x,-y)',
    at:([x,y])=>[-x,-y],
    exact:([x,y],t)=>[x*Math.exp(-t),y*Math.exp(-t)]
  },
  constant:{
    tex:'u(x,y)=(1,0.6)',
    at:()=>[1,.6],exact:([x,y],t)=>[x+t,y+.6*t]
  }
};
// The start point, first increment and Euler update are the same in both modes.
export function driver(seed,index,n){
  return [bridge(seed,10000+2*index,n),bridge(seed,10001+2*index,n)];
}
export function advance(p,field,h,sigma,noise,j){
  const v=field.at(p);
  return p.map((x,k)=>x+h*v[k]+(sigma===0?0:sigma*(noise[k][j+1]-noise[k][j])));
}
export function oneStep(seed,n,field,sigma,count){
  const center=advance(startPoint,field,1/n,0,null,0);
  const sd=sigma/Math.sqrt(n),mean=[0,0],ss=[0,0];
  const points=Array.from({length:count},(_,i)=>{
    const q=advance(startPoint,field,1/n,sigma,sigma?driver(seed,i,n):null,0);
    for(let j=0;j<2;j++){
      const delta=q[j]-mean[j];mean[j]+=delta/(i+1);
      ss[j]+=delta*(q[j]-mean[j]);
    }
    return q;
  });
  return {center,sd,points,mean,variance:count>1?ss.map(x=>x/(count-1)):null};
}
export function severalSteps(seed,n,field,sigma,shared,count=16){
  const walk=(s,noise)=>{
    const points=[startPoint];
    for(let j=0;j<n;j++)points.push(advance(points[j],field,1/n,s,noise,j));
    return points;
  };
  const first=driver(seed,0,n);
  const paths=Array.from({length:count},(_,i)=>walk(sigma,shared||i===0?first:driver(seed,i,n)));
  return {paths,euler:walk(0,null),exact:t=>field.exact(startPoint,t)};
}
