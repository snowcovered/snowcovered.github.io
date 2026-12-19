import {test} from 'node:test';
import assert from 'node:assert/strict';
import {fields,simulate,path,frames,moments,cloud,ou} from '../docs/flow-matching/score-math.js';

function close(x,y,tol=1e-7){assert.ok(Math.abs(x-y)<tol,x+' vs '+y)}
test('posterior mean, velocity and differential of log density',()=>{
  for(const t of [.05,.34,.76,.99])for(const x of [-1.7,0,1.1]){
    const y=.7,h=1e-5,{s,D,u}=fields(t,x,y);
    const f=(a,b)=>Math.log(fields(t,a,b).p);
    close(s[0],(f(x+h,y)-f(x-h,y))/(2*h));
    close(s[1],(f(x,y+h)-f(x,y-h))/(2*h));
    [x,y].forEach((v,i)=>{
      close(s[i],(t*D[i]-v)/(1-t)**2);
      close(u[i],((1-t)*s[i]+v)/t);
      close(u[i],(D[i]-v)/(1-t));
    });
  }
  for(const t of [0,.5,1])close(fields(t,0,1).u[0],0);
});
test('the analytic path satisfies the continuity equation',()=>{
  const h=1e-5;
  for(const t of [.1,.4,.85]){
    const f=(t,x,y,i)=>{const {p,u}=fields(t,x,y);return p*u[i]};
    const x=1,y=.25;
    const div=f(t,x+h,y,0)-f(t,x-h,y,0)+f(t,x,y+h,1)-f(t,x,y-h,1);
    close((fields(t+h,x,y).p-fields(t-h,x,y).p+div)/(2*h),0);
  }
});
test('zero diffusion gives identical trajectories',()=>{
  const [a,b,c]=simulate(0);
  assert.deepEqual(a,b);assert.deepEqual(b,c);
});
test('shared initial particles, target moments and excess diffusion',()=>{
  const [a,b,c]=simulate(1.2);
  assert.deepEqual(cloud(a,0),cloud(b,0));assert.deepEqual(cloud(a,0),cloud(c,0));
  for(const k of [30,60,90,120]){
    const {m,V}=path(k/frames);
    const rows=[a,b,c].map(r=>moments(cloud(r,k)));
    console.log(k,'target',Math.sqrt(V),'measured',rows.map(z=>Math.sqrt(z.yy)));
    for(const z of [rows[0],rows[2]]){
      close(z.yy,V,.04);close(z.xx,V+m*m,.1);
    }
    assert.ok(rows[1].yy>V+.14);
  }
});
test('OU marginal means and variances match the exact solutions',()=>{
  for(const far of [false,true]){
    const a=ou(far);
    for(const k of [0,12,48,120]){
      const v=moments(cloud(a,k)),t=5*k/frames;
      close(v.x,far?3.5*Math.exp(-t):0,.05);
      close(v.yy,far?1-.9775*Math.exp(-2*t):1,.06);
    }
  }
});
