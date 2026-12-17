// Fixed positional features of (x, y, t) only. No data points or labels at inference.
export const dims=[21,40,40,2];
export function encode(a,x,y,t){
  a[0]=x*.55;a[1]=y*.55;a[2]=2*t-1;a[3]=t*t;a[4]=Math.exp(12*(t-1));
  const f=Math.PI/(1.6*Math.max(.5,t));
  for(let j=1;j<=4;j++){
    const k=5+(j-1)*4,w=t*t/Math.sqrt(j);
    a[k]=w*Math.cos(j*f*x);a[k+1]=w*Math.sin(j*f*x);
    a[k+2]=w*Math.cos(j*f*y);a[k+3]=w*Math.sin(j*f*y);
  }
}
export function buffers(){return dims.map(n=>new Float64Array(n))}
export function forward(params,a,x,y,t){
  encode(a[0],x,y,t);
  for(let l=0;l<3;l++){
    const w=params[l],p=a[l],q=a[l+1],n=p.length;
    for(let i=0,idx=0;i<q.length;i++){
      let s=w[idx++];
      for(let j=0;j<n;j++)s+=w[idx++]*p[j];
      q[i]=s>=0||l===2?s:.12*s;
    }
  }
  return a[3];
}
export function solveNet(params,initial,n,method){
  const a=buffers(),frames=[Float64Array.from(initial)];
  for(let i=0;i<n;i++){
    const p=frames[i],q=new Float64Array(p.length);
    for(let j=0;j<p.length;j+=2){
      const x=p[j],y=p[j+1],first=forward(params,a,x,y,i/n),dx=first[0],dy=first[1];
      q[j]=x+dx/n;q[j+1]=y+dy/n;
      if(method==='heun'){
        const second=forward(params,a,q[j],q[j+1],(i+1)/n);
        q[j]=x+(dx+second[0])/(2*n);q[j+1]=y+(dy+second[1])/(2*n);
      }
    }
    frames.push(q);
  }
  return frames;
}
export function coverage(points){
  const counts=new Uint32Array(8);
  for(let i=0;i<points.length;i+=2){
    const x=Math.floor(points[i]/1.6+2),y=Math.floor(points[i+1]/1.6+2);
    if(x>=0&&x<4&&y>=0&&y<4&&(x+y)%2===0)counts[y*2+(x>>1)]++;
  }
  return {fraction:counts.reduce((a,b)=>a+b,0)*2/points.length,counts:[...counts]};
}
