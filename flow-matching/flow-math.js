// Vectors are in world coordinates. Exactly the same u drives arrows, probes and integration.
const {cos, sin, exp, PI} = Math;
export function rotate([x,y], angle) {
  const c=cos(angle), s=sin(angle);
  return [c*x-s*y,s*x+c*y];
}

function dilation(sign) {
  const inward=sign<0, s=inward?'-':'';
  return {
    title:inward?'线性收缩':'线性膨胀', parameter:'θ', initial:1, min:0, max:1.6,
    equation:'u(q)='+s+'\\theta q,\\qquad \\psi_t(q)=e^{'+s+'\\theta t}q',
    note:'空间导数是 '+s+'θI，算子范数为 θ。每段长度都乘以相同的指数因子。'+(inward?'任意有限时刻，格子仍有正面积。':'视窗固定，移出边界的点仍在运动。'),
    L:a=>a,
    area:(p,q,t,a)=>exp(2*sign*a*t),
    velocity:([x,y],t,a)=>[sign*a*x,sign*a*y],
    solve:([x,y],t,a)=>{const f=exp(sign*a*t);return [x*f,y*f]}
  };
}
export const fields={
  contract:dilation(-1),
  expand:dilation(1),
  rotate:{
    title:'旋转',parameter:'ω',initial:1,min:-3.2,max:3.2,
    equation:'u(q)=\\omega Rq=\\omega(-y,x)^\\top,\\qquad \\psi_t(q)=\\operatorname{Rot}_{\\omega t}q',
    note:'R 表示逆时针旋转 90°，Rot 表示按下标给出的弧度旋转。R 保持长度，故 L = |ω|。试将 ω 设为 1，观察同一粒子的速度方向。',
    area:()=>1,L:Math.abs,velocity:([x,y],t,a)=>[-a*y,a*x],solve:(p,t,a)=>rotate(p,a*t)
  },
  gradient:{
    title:'各向异性梯度流',parameter:'β',initial:4,min:1,max:5,
    equation:'u(q)=(-x,-\\beta y)^\\top,\\qquad \\psi_t(q)=(e^{-t}x,e^{-\\beta t}y)^\\top',
    note:'势函数为 (x² + βy²)/2，速度等于它的负梯度。对角矩阵的算子范数为 max(1, β)。默认 β = 4，竖直方向收缩更快。',
    area:(p,q,t,a)=>exp(-(1+a)*t),
    L:a=>Math.max(1,a),velocity:([x,y],t,a)=>[-x,-a*y],solve:([x,y],t,a)=>[x*exp(-t),y*exp(-a*t)]
  },
  vortex:{
    title:'非线性涡旋',parameter:'a',initial:3.2,min:0,max:4.5,
    equation:'u(q)=a e^{-\\|q\\|^2/2} A q,\\qquad A=\\begin{pmatrix}-1/4&-1\\\\1&-1/4\\end{pmatrix}',
    note:'中心附近转得快，远处转得慢。散度为 a exp(−r²/2)(r²−2)/4，故内圈压缩、外圈扩张。展开下方说明可核对导数界。',
    L:a=>a*Math.sqrt(17)/4,
    area:(p,q,t,a)=>{
      const s0=p[0]**2+p[1]**2, s=q[0]**2+q[1]**2;
      return s0===0?exp(-a*t/2):(s/s0)*exp((s0-s)/2);
    },
    velocity:([x,y],t,a)=>{const f=a*exp(-(x*x+y*y)/2);return [f*(-x/4-y),f*(x-y/4)]}
  },
  shear:{
    title:'显式含时剪切',parameter:'a',initial:3,min:0,max:5,
    equation:'\\begin{aligned}u_t(q)&=(a\\cos(\\pi t)\\sin y,0)^\\top\\\\ \\psi_t(q)&=(x+\\tfrac a\\pi\\sin(\\pi t)\\sin y,y)^\\top\\end{aligned}',
    note:'唯一可能非零的空间偏导为 a cos(πt) cos y，绝对值不超过 a。t = 0.5 时全场静止，随后箭头反向。t = 1 时整张网格复原。',
    area:()=>1,L:a=>a,velocity:([x,y],t,a)=>[a*cos(PI*t)*sin(y),0],solve:([x,y],t,a)=>[x+a/PI*sin(PI*t)*sin(y),y]
  }
};

// Classical vector RK4. No interpolation between cached time slices.
export const STEPS=80;
function add([x,y],[u,v],h){return [x+h*u,y+h*v]}
export function step(v,p,t,h,a) {
  const b=v(p,t,a), c=v(add(p,b,h/2),t+h/2,a);
  const d=v(add(p,c,h/2),t+h/2,a), e=v(add(p,d,h),t+h,a);
  return [0,1].map(i=>p[i]+h*(b[i]+2*c[i]+2*d[i]+e[i])/6);
}
export function solve(f,p,t,a){
  if(f.solve) return f.solve(p,t,a);
  let q=p;
  for(let k=0;k<Math.ceil(t*STEPS);k++)
    q=step(f.velocity,q,k/STEPS,Math.min(1/STEPS,t-k/STEPS),a);
  return q;
}

// Store only exact integration nodes. Reversing playback queries the same IVP at decreasing times.
export function trajectories(field,points,a){
  if(field.solve)return t=>points.map(p=>field.solve(p,t,a));
  // The vortex commutes with every planar rotation. Integrate one representative
  // of each radius, then rotate its RK4 solution back to the original direction.
  const radii=new Map(),unique=[];
  const directions=field===fields.vortex?points.map(([x,y])=>{
    const r=Math.hypot(x,y);
    if(!radii.has(r)){radii.set(r,unique.length);unique.push([r,0])}
    return [radii.get(r),r?x/r:1,r?y/r:0];
  }):null;
  const slices=[directions?unique:points];
  return t=>{
    const n=Math.floor(t*STEPS);
    for(let k=slices.length-1;k<n;k++)
      slices.push(slices[k].map(p=>step(field.velocity,p,k/STEPS,1/STEPS,a)));
    const h=t-n/STEPS;
    const base=h>0?slices[n].map(p=>step(field.velocity,p,n/STEPS,h,a)):slices[n];
    return directions?directions.map(([index,c,s])=>{
      const [x,y]=base[index];
      return [c*x-s*y,s*x+c*y];
    }):base;
  };
}
export const distance=(p,q)=>Math.hypot(p[0]-q[0],p[1]-q[1]);
export function separation(field,x,y,t,a){
  const d=distance(x,y), scale=exp(field.L(a)*t);
  const p=solve(field,x,t,a),q=solve(field,y,t,a);
  return {t,p,q,actual:distance(p,q),upper:d*scale,lower:d/scale};
}

// One predictor-corrector step, keeping both evaluations for the geometric diagram.
export function rotationStep(h){
  const p=[0,-1],u=fields.rotate.velocity;
  const v1=u(p,0,1),euler=add(p,v1,h);
  const v2=u(euler,h,1),avg=v1.map((v,i)=>(v+v2[i])/2);
  return {p,v1,v2,euler,tip:add(euler,v2,h),translated:add(p,v2,h),
    heun:add(p,avg,h),exact:rotate(p,h)};
}

// Each independent Box–Muller pair supplies one entire 2D initial point.
export function gaussianPoint(random=Math.random){
  const r=Math.sqrt(-2*Math.log(1-random())),angle=2*PI*random();
  return [r*cos(angle),r*sin(angle)];
}
const drift=.7, decay=1.85, amp=1.7, freq=1.5;
const bend=x=>amp*sin(freq*x);
export function modelVelocity([x,y]){
  const vx=drift*Math.tanh(x);
  return [vx,amp*freq*cos(freq*x)*vx-decay*(y-bend(x))];
}
export function modelFlow([x0,y0],t){
  if(t===0)return [x0,y0];
  const x=Math.asinh(exp(drift*t)*Math.sinh(x0));
  return [x,bend(x)+exp(-decay*t)*(y0-bend(x0))];
}
export function sampleEuler(p,n){
  const h=1/n;
  let q=p;
  for(let i=0;i<n;i++)q=add(q,modelVelocity(q,i*h),h);
  return q;
}
