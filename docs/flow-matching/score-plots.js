import {path,fields,N,frames,cloud} from './score-math.js';

const mint='#78f0cd',gold='#ffc775',blue='#8dbbff',coral='#ff948a';
const ink='#0b1324',white='#eef3ff';
const colors=[mint,coral,blue];

function line(ctx,pts,color,width=2){
  ctx.strokeStyle=color;ctx.lineWidth=width;ctx.beginPath();
  for(const [x,y] of pts)ctx.lineTo(x,y);
  ctx.stroke();
}
function dot(ctx,x,y,r,color){
  ctx.fillStyle=color;ctx.beginPath();ctx.arc(x,y,r,0,2*Math.PI);ctx.fill();
}
function text(ctx,x,y,s,color='#afc3df',size=18){
  ctx.fillStyle=color;ctx.font=size+'px system-ui';ctx.fillText(s,x,y);
}
function plane(canvas,extent){
  const ctx=canvas.getContext('2d'),w=canvas.width,h=canvas.height;
  ctx.fillStyle=ink;ctx.fillRect(0,0,w,h);
  const scale=w/(2*extent);
  const X=x=>w/2+x*scale,Y=y=>h/2-y*scale;
  ctx.lineCap='round';
  return {ctx,w,h,scale,X,Y,extent};
}
function grid({ctx,w,h,X,Y,extent},labels=true){
  for(let i=-Math.floor(extent);i<=extent;i++){
    const color=i?'#a8c0ff13':'#a8c0ff42';
    line(ctx,[[X(i),0],[X(i),h]],color,1.3);
    line(ctx,[[0,Y(i)],[w,Y(i)]],color,1.3);
    if(labels&&i%2===0&&X(i)>18&&X(i)<w-18)text(ctx,X(i)-7,h-10,String(i));
  }
}

const stops=[[11,19,36],[24,59,99],[38,124,154],[78,196,181],[172,244,207]];
function paintHeat({ctx,w,h},data,width,max){
  const layer=document.createElement('canvas');
  layer.width=width;layer.height=data.length/width;
  const c=layer.getContext('2d'),img=c.createImageData(width,layer.height);
  for(let i=0;i<data.length;i++){
    const z=Math.min(3.9999,4*Math.pow(data[i]/max,.65)),j=Math.floor(z);
    for(let k=0;k<3;k++)img.data[4*i+k]=stops[j][k]+(stops[j+1][k]-stops[j][k])*(z-j);
    img.data[4*i+3]=255;
  }
  c.putImageData(img,0,0);ctx.drawImage(layer,0,0,w,h);
}

// Bilinear binning and separable Gaussian smoothing. Keep the divisor N even
// when a particle lies outside the viewport. All three columns share the scale.
function heat(p,points){
  const width=112,height=Math.round(width*p.h/p.w),dx=2*p.extent/width;
  const bins=new Float32Array(width*height),temp=bins.slice();
  for(let i=0;i<points.length;i+=2){
    const u=points[i]/dx+width/2-.5,v=height/2-points[i+1]/dx-.5;
    const x=Math.floor(u),y=Math.floor(v);
    if(x<0||y<0||x>=width-1||y>=height-1)continue;
    for(let j=0;j<2;j++)for(let k=0;k<2;k++)
      bins[(y+j)*width+x+k]+=(1-Math.abs(u-x-k))*(1-Math.abs(v-y-j));
  }
  const kernel=Array.from({length:13},(_,i)=>Math.exp(-.5*((i-6)*dx/.13)**2));
  const sum=kernel.reduce((a,b)=>a+b);
  for(let i=0;i<bins.length;i++){
    const x=i%width;
    for(let j=-6;j<=6;j++)if(x+j>=0&&x+j<width)temp[i]+=bins[i+j]*kernel[j+6]/sum;
  }
  bins.fill(0);
  for(let i=0;i<bins.length;i++)for(let j=-6;j<=6;j++){
    const idx=i+width*j;
    if(idx>=0&&idx<bins.length)bins[i]+=temp[idx]*kernel[j+6]/(sum*N*dx*dx);
  }
  paintHeat(p,bins,width,.44);
}

// p(x,y)=p(x,0) exp(-y²/(2V)). Solve for y instead of tracing sample contours.
function contours(p,t){
  const {Y,ctx,extent,w}=p,{V}=path(t);
  const values=Array.from({length:w+1},(_,i)=>fields(t,2*extent*i/w-extent,0).p);
  const peak=Math.max(...values);
  ctx.setLineDash([7,6]);
  for(const ratio of [.15,.6]){
    let pts=[];
    function flush(){
      if(pts.length)line(ctx,[...pts,...pts.slice().reverse().map(([x,y])=>[x,p.h-y]),pts[0]],'#ffffffcc',1.9);
      pts=[];
    }
    for(let i=0;i<=w;i++){
      const v=values[i]/(peak*ratio);
      if(v>=1)pts.push([i,Y(Math.sqrt(2*V*Math.log(v)))]);
      else if(pts.length)flush();
    }
    flush();
  }
  ctx.setLineDash([]);
}

function arrow(ctx,x,y,dx,dy,color,width){
  const l=Math.hypot(dx,dy);
  if(l<.45)return;
  const end=[x+dx,y+dy],a=Math.min(.36,8/l);
  line(ctx,[[x,y],end],color,width);
  if(l>4)line(ctx,[[x+dx*(1-a)-dy*a*.5,y+dy*(1-a)+dx*a*.5],end,
    [x+dx*(1-a)+dy*a*.5,y+dy*(1-a)-dx*a*.5]],color,width);
}
export function field(canvas,t,x,y,relative){
  const p=plane(canvas,4),{ctx,X,Y}=p;
  const values=new Float32Array(192*120);
  for(let j=0;j<120;j++)for(let i=0;i<192;i++)
    values[j*192+i]=fields(t,(i+.5)/24-4,2.5-(j+.5)/24).p;
  paintHeat(p,values,192,Math.max(...values));
  grid(p);
  const at=(a,b)=>{
    const {p,s}=fields(t,a,b);
    return relative?s:s.map(z=>p*z);
  };
  const arrows=[];
  for(let i=-9;i<=9;i++)for(let j=-5;j<=5;j++){
    const a=i*.4,b=j*.4;
    arrows.push([X(a),Y(b),...at(a,b)]);
  }
  const unit=35/Math.max(...arrows.map(([,,u,v])=>Math.hypot(u,v)));
  for(const [a,b,u,v] of arrows){
    arrow(ctx,a,b,u*unit,-v*unit,'#061225aa',4.3);
    arrow(ctx,a,b,u*unit,-v*unit,white,2);
  }
  const [u,v]=at(x,y);
  ctx.strokeStyle=gold;ctx.lineWidth=2;
  ctx.beginPath();ctx.arc(X(x),Y(y),13,0,Math.PI*2);ctx.stroke();
  dot(ctx,X(x),Y(y),6,gold);
  arrow(ctx,X(x),Y(y),u*unit,-v*unit,gold,4);
  text(ctx,19,34,relative?'∇ log p':'∇p',white,24);
  line(ctx,[[770,30],[805,30]],gold,3);
  const scale=(35/unit).toPrecision(3);
  text(ctx,819,38,scale,gold,22);
  return scale;
}

export function frame(canvas,a,k,j,density,isOU=false){
  const p=plane(canvas,isOU?5.5:4.2),{X,Y,ctx}=p;
  const points=cloud(a,k);
  if(density)heat(p,points);
  grid(p,canvas.clientWidth>225);
  if(!density){
    if(!isOU){
      ctx.fillStyle=colors[j]+'70';
      for(let i=0;i<points.length;i+=2)ctx.fillRect(X(points[i])-1.5,Y(points[i+1])-1.5,3,3);
    }
    for(let i=isOU?0:14;i>=0;i--){
      const pts=[];
      for(let h=0;h<=k;h++){
        const m=2*(N*h+i);
        pts.push([X(a[m]),Y(a[m+1])]);
      }
      if(!i)line(ctx,pts,'#0b1324b0',6);
      line(ctx,pts,i?colors[j]+'8c':gold,i?1.6:3);
      if(!i)dot(ctx,...pts[0],5,white);
    }
  }
  contours(p,isOU?0:k/frames);
  if(!density||isOU){
    dot(ctx,X(points[0]),Y(points[1]),8,ink);
    dot(ctx,X(points[0]),Y(points[1]),6,gold);
  }
}

export function cover(canvas,paths){
  const {ctx,w,h}=plane(canvas,4);
  ctx.clearRect(0,0,w,h);
  for(const j of [2,0]){
    for(let i=0;i<240;i++){
      const pts=[];
      for(let k=0;k<=frames;k++)
        pts.push([35+k/frames*(w-90),h*.5-76*paths[j][2*(N*k+i)]]);
      line(ctx,pts,j?'#87aaff22':'#78f0cd44',j?1.5:2);
      dot(ctx,...pts.at(-1),3,colors[j]+'be');
    }
  }
  for(const j of [0,2]){
    const pts=Array.from({length:frames+1},(_,k)=>[35+k/frames*(w-90),h*.5-76*paths[j][2*N*k]]);
    line(ctx,pts,j?gold:white,3.5);
    dot(ctx,...pts.at(-1),7,j?gold:white);
  }
}
