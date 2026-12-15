export const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
export const slopes=[
 (t,y,k)=>k*y,
 (t,y,k)=>-k*y,
 (t,y,k)=>k*y*(1-y),
 (t,y,k)=>Math.sin(t)-k*y
];
export function rk4(t,y,h,f){
 const a=f(t,y), b=f(t+h/2,y+h*a/2), c=f(t+h/2,y+h*b/2), d=f(t+h,y+h*c);
 return y+h*(a+2*b+2*c+d)/6;
}
export function heatStep(u,next,r,fixed){
 const n=u.length-1;
 next[0]=fixed?0:u[0]+r*(u[1]-u[0]);
 for(let i=1;i<n;i++) next[i]=(1-2*r)*u[i]+r*(u[i-1]+u[i+1]);
 next[n]=fixed?0:u[n]+r*(u[n-1]-u[n]);
}
export function oscillator(t,x,v,w,g){
 const beta=g/2, d=w*w-beta*beta;
 if(d < -1e-10){
  const s=Math.sqrt(-d), slow=-w*w/(beta+s), fast=-beta-s;
  const a=(v-fast*x)/(slow-fast), b=x-a, p=a*Math.exp(slow*t), q=b*Math.exp(fast*t);
  return [p+q,slow*p+fast*q];
 }
 const s=Math.sqrt(Math.max(0,d)), C=Math.cos(s*t), S=s===0?t:Math.sin(s*t)/s, decay=Math.exp(-beta*t);
 return [decay*(x*C+(v+beta*x)*S),decay*(v*C-(w*w*x+beta*v)*S)];
}
export function stringMode(t,x,a,b,c,k){
 const w=c*k*Math.PI;
 return (a*Math.cos(w*t)+b*Math.sin(w*t)/w)*Math.sin(k*Math.PI*x);
}
export function reflectedPulse(x,shift,f){
 const periodic=z=>f(((z%2)+2)%2);
 return periodic(x-shift)-periodic(-x-shift);
}
