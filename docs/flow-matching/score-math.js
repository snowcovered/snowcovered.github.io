// Two equal Gaussian components, Z ~ N(±M e1, R² I), X_t = t Z + (1-t) ε.
export const M=1.65,R=.48,N=4096,steps=240,frames=120;
export function path(t){
  const m=M*t,V=(1-t)**2+(R*t)**2,C=t*R*R-(1-t);
  return {m,V,c:C/V};
}
export function fields(t,x,y){
  const {m,V,c}=path(t),d=Math.tanh(m*x/V);
  const rx=x-m*d,dx=M*d+t*R*R/V*rx;
  const p=(Math.exp(-((x-m)**2+y*y)/(2*V))+Math.exp(-((x+m)**2+y*y)/(2*V)))/(4*Math.PI*V);
  return {p,s:[-rx/V,-y/V],u:[M*d+c*rx,c*y],D:[dx,t*R*R/V*y]};
}

function gaussian(seed){
  function uniform(){
    // Mulberry32 mixes the bits before the Box–Muller transform. A plain
    // congruential stream aliases with the power-of-two ensemble stride.
    seed=(seed+0x6d2b79f5)>>>0;
    let v=Math.imul(seed^(seed>>>15),seed|1);
    v^=v+Math.imul(v^(v>>>7),v|61);
    return (((v^(v>>>14))>>>0)+.5)/4294967296;
  }
  let extra=null;
  return ()=>{
    if(extra!==null){const z=extra;extra=null;return z}
    const r=Math.sqrt(-2*Math.log(uniform())),a=2*Math.PI*uniform();
    extra=r*Math.sin(a);return r*Math.cos(a);
  };
}

export function simulate(sigma,seed=184){
  const normal=gaussian(seed),start=Float64Array.from({length:2*N},normal);
  const clouds=[start,start.slice(),start.slice()];
  const out=clouds.map(()=>new Float32Array((frames+1)*2*N));
  const dt=1/steps,noise=sigma*Math.sqrt(dt);
  for(let k=0;k<=steps;k++){
    if(k%2===0)clouds.forEach((a,j)=>out[j].set(a,k*N));
    if(k===steps)break;
    const {m,V,c}=path(k*dt),gain=m/V;
    for(let i=0;i<2*N;i+=2){
      // Draw ONCE per particle and time step, then reuse for the two SDEs.
      const wx=noise*normal(),wy=noise*normal();
      for(let j=0;j<3;j++){
        const a=clouds[j],x=a[i],y=a[i+1],d=Math.tanh(gain*x);
        const rate=c-(j===2?sigma*sigma/(2*V):0);
        a[i]=x+dt*(M*d+rate*(x-m*d))+(j?wx:0);
        a[i+1]=y+dt*rate*y+(j?wy:0);
      }
    }
  }
  return out;
}

export function ou(far=false){
  const normal=gaussian(2026),a=new Float32Array((frames+1)*2*N);
  const decay=Math.exp(-5/frames),spread=Math.sqrt(1-decay**2);
  for(let i=0;i<2*N;i++){
    const z=normal();
    a[i]=far?(i%2?0:3.5)+.15*z:z;
  }
  // Exact transition of dX = -X dt + sqrt(2) dW over one displayed interval.
  for(let i=2*N;i<a.length;i++)a[i]=decay*a[i-2*N]+spread*normal();
  return a;
}
export const cloud=(a,k)=>a.subarray(k*2*N,(k+1)*2*N);
export function moments(points){
  let x=0,y=0,xx=0,yy=0;
  for(let i=0;i<points.length;i+=2){
    x+=points[i];y+=points[i+1];xx+=points[i]**2;yy+=points[i+1]**2;
  }
  const n=points.length/2;
  return {x:x/n,y:y/n,xx:xx/n,yy:yy/n};
}
