// Chapter 3 uses a fixed coupling throughout a replay. All random draws are made here.
export function randomStream(seed) {
  let state=seed>>>0;
  function uniform() {
    let a=state=(state+0x6d2b79f5)>>>0;
    a=Math.imul(a^(a>>>15),a|1);
    a^=a+Math.imul(a^(a>>>7),a|61);
    return (((a^(a>>>14))>>>0)+0.5)/4294967296;
  }
  const normal=()=>Math.sqrt(-2*Math.log(uniform()))*Math.cos(2*Math.PI*uniform());
  return {uniform,normal};
}
export function figureSamples(seed,n=8192) {
  const {uniform,normal}=randomStream(seed);
  const points=new Float64Array(n*4);
  for(let i=0;i<n*4;i+=4){
    const cell=Math.floor(8*uniform()),row=cell>>1,col=2*(cell%2)+(row%2);
    points[i]=normal();points[i+1]=normal();
    points[i+2]=1.6*(col+uniform()-2);points[i+3]=1.6*(row+uniform()-2);
  }
  return points;
}
export function positions(data,t,z) {
  const coords=new Float64Array(data.length/2);
  for(let j=0;j<data.length;j+=4) {
    coords[j/2]=(1-t)*data[j]+t*(z?z[0]:data[j+2]);
    coords[j/2+1]=(1-t)*data[j+1]+t*(z?z[1]:data[j+3]);
  }
  return coords;
}

const logRoot2pi=Math.log(2*Math.PI)/2;
// Integrate exp(-x²/2) by expanding (Phi(x)-1/2)/phi(x) in odd powers.
// All terms have one sign. Beyond 8.3 the omitted tail is below 6e-17.
export function cdf(x) {
  if(Math.abs(x)>8.3)return x>0?1:0;
  let term=x,sum=x;
  for(let k=3;k<255;k+=2){
    term*=x*x/k;
    const next=sum+term;
    if(next===sum)break;
    sum=next;
  }
  return Math.max(0,Math.min(1,.5+sum*Math.exp(-.5*x*x-logRoot2pi)));
}
export function mixtureCDF(x,t,{left,right,p}) {
  if(t===1)return p*Number(x>=left)+(1-p)*Number(x>=right);
  return p*cdf((x-t*left)/(1-t))+(1-p)*cdf((x-t*right)/(1-t));
}
// Equal variances allow the log likelihood ratio to be simplified before exponentiating.
// Never divide by densities which may both underflow in the valley between modes.
export function weights(x,t,{left,right,p}) {
  if(!(t>=0&&t<1))throw new RangeError('Velocity requires 0 <= t < 1');
  const s=1-t;
  const logOdds=Math.log((1-p)/p)+t*(right-left)*(x-t*(left+right)/2)/(s*s);
  const correction=Math.log1p(Math.exp(-Math.abs(logOdds)));
  const logL=-Math.max(logOdds,0)-correction,logR=Math.min(logOdds,0)-correction;
  return {logL,logR,l:t===0?p:Math.exp(logL),r:t===0?1-p:Math.exp(logR)};
}
export function localState(x,t,m) {
  const {left,right,p}=m,s=1-t,w=weights(x,t,m);
  const logDensity=z=>-.5*((x-t*z)/s)**2-Math.log(s)-logRoot2pi;
  const la=logDensity(left),lb=logDensity(right);
  const a=Math.exp(la)*p,b=Math.exp(lb)*(1-p);
  const uL=(left-x)/s,uR=(right-x)/s;
  return {...w,la,lb,a,b,total:a+b,uL,uR,u:w.l*uL+w.r*uR};
}

export const steps=200;
export const binCount=61,binWidth=.2;
export const binOf=x=>Math.max(0,Math.min(binCount-1,Math.round(x/binWidth)+30));
export function masses(points) {
  const bins=new Float64Array(binCount);
  for(const x of points)bins[binOf(x)]+=1/points.length;
  return bins;
}
export function targetMasses(t,m) {
  if(t===1){
    const bins=new Float64Array(binCount);
    bins[binOf(m.left)]+=m.p;bins[binOf(m.right)]+=1-m.p;return bins;
  }
  let prev=0;
  return Float64Array.from({length:binCount},(_,j)=>{
    const next=j===binCount-1?1:mixtureCDF((j-29.5)*binWidth,t,m);
    const diff=Math.max(next-prev,0);prev=Math.max(next,prev);return diff;
  });
}
export function binError(hist,expected) {
  return .5*hist.reduce((s,v,i)=>s+Math.abs(v-expected[i]),0);
}
// Integrate dx/ds = E[Z | X_t=x] - x, where s = -log(1-t).
// The precomputed RK4 stages are shared by all initial points, never their labels.
function slopeAt(s,{left,right,p}) {
  const t=-Math.expm1(-s),mid=t*(left+right)/2,scale=t*(right-left)*Math.exp(2*s);
  const logPrior=Math.log((1-p)/p);
  return x=>{
    const logit=logPrior+scale*(x-mid);
    const e=Math.exp(-Math.abs(logit));
    return logit>=0 ? (right-x)+e*(left-right)/(1+e) : (left-x)+e*(right-left)/(1+e);
  };
}
export function evolve(initial,m,maxStep=.014) {
  const frames=[initial],residuals=[0],ranks=initial.map(x=>cdf(x));
  const x=initial.slice();
  for(let j=1;j<steps;j++){
    const t=j/steps,from=-Math.log1p(-(j-1)/steps),len=-Math.log1p(-t)-from;
    const count=Math.ceil(len/maxStep),h=len/count;
    for(let k=0;k<count;k++){
      const s=from+k*h,f=slopeAt(s,m),g=slopeAt(s+h/2,m),q=slopeAt(s+h,m);
      for(let i=0;i<x.length;i++){
        const a=f(x[i]),b=g(x[i]+h*a/2),c=g(x[i]+h*b/2),d=q(x[i]+h*c);
        x[i]+=h*(a+2*b+2*c+d)/6;
      }
    }
    frames.push(x.slice());
    let max=0;
    for(let i=0;i<x.length;i++)max=Math.max(max,Math.abs(mixtureCDF(x[i],t,m)-ranks[i]));
    residuals.push(max);
  }
  // A continuous one-dimensional flow preserves quantiles. Evaluate its weak
  // endpoint directly, without calling the singular vector field at t=1.
  frames.push(ranks.map(q=>q<m.p?m.left:q>m.p?m.right:(m.left+m.right)/2));
  return {frames,residuals};
}
export function pairedSamples(seed,m,n=1024) {
  const {normal,uniform}=randomStream(seed);
  const initial=Float64Array.from({length:n},normal);
  const targets=initial.map(()=>uniform()<m.p?m.left:m.right);
  const conditional=Array.from({length:steps+1},(_,j)=>{
    const t=j/steps;
    return initial.map((v,i)=>(1-t)*v+t*targets[i]);
  });
  const {frames,residuals}=evolve(initial,m);
  return {initial,targets,conditional,marginal:frames,residuals};
}

// §3.2. A translating density with a central plateau of half-width r and two
// half-normal tails. r=0 recovers a unit Gaussian, with the very same CDF.
const root2pi=Math.sqrt(2*Math.PI);
export const regions=[
  {center:-2.15,r:0,speed:1.8},
  {center:-.9,r:2,speed:1.8},
  {center:.35,r:0,speed:1.8}
];
export function profile(y,r=0){
  return Math.exp(-.5*Math.max(0,Math.abs(y)-r)**2)/(root2pi+2*r);
}
export function profileCDF(y,r=0){
  if(r===0)return cdf(y);
  if(y < -r)return root2pi*cdf(y+r)/(root2pi+2*r);
  if(y > r)return 1-root2pi*cdf(r-y)/(root2pi+2*r);
  return .5+y/(root2pi+2*r);
}
export function ranks32(r,n){
  return Float64Array.from({length:n},(_,i)=>{
    const q=(i+.5)/n;
    let a=-9-r,b=9+r;
    for(let j=0;j<48;j++){
      const x=(a+b)/2;
      if(profileCDF(x,r)<q)a=x;else b=x;
    }
    return (a+b)/2;
  });
}
export function balance(t,{center,r,speed},a,b){
  const mu=center+speed*t,ja=speed*profile(a-mu,r),jb=speed*profile(b-mu,r);
  // Use the reflected CDF in the right tail to avoid subtracting near-ones.
  const mass=a>mu?profileCDF(mu-a,r)-profileCDF(mu-b,r):profileCDF(b-mu,r)-profileCDF(a-mu,r);
  return {mu,ja,jb,mass,rate:ja-jb};
}
export function affine(t,c,k){
  const scale=Math.exp(k*t),mu=k===0?c*t:c*Math.expm1(k*t)/k;
  return {scale,mu,map:x0=>mu+scale*x0,density:x=>profile((x-mu)/scale)/scale};
}
export function observe(t,c,k,x,x0){
  const flow=affine(t,c,k),{map,density,mu,scale}=flow;
  const at=map(x0),fixed=density(x),traced=density(at);
  const gradient=-(x-mu)*fixed/(scale*scale);
  const transport=-(c+k*x)*gradient,deform=-k*fixed;
  return {...flow,at,fixed,traced,transport,deform,total:transport+deform};
}
