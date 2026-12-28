import {G, mean} from './core.js'

const plus = x => Math.max(0,x)
const num = (key,label,min,max,step,value,unit='',show) => ({key,label,min,max,step,value,unit,show})
const choice = (key,label,value,options) => ({key,label,value,options})
const energy = (unit, money) => () => ({lo:30,hi:170,step:1,unit,money})
const isReturn = p => p.variant === 'return'
const tiered = p => p.variant === 'tiers'
const notReturn = p => !isReturn(p)
const aggregated = p => ['hourly','month'].includes(p.basis)
const sideLimits = (left,right) => Math.abs(left-right)<1e-9 ? {v:(left+right)/2} : {limits:[left,right]}

// E[(m D + c)+]. The triangular tail integrates to a cubic. Keep the atom case exact.
function hinge(p,m,c) {
  const t=m*p.D+c, a=Math.abs(m)*p.a
  if (Math.abs(t)>=a) return plus(t)
  if (p.dist==='two') return (plus(t-a)+plus(t+a))/2
  return plus(t)+(a-Math.abs(t))**3/(6*a*a)
}

function tails(p,z) {
  if (Math.abs(z-p.D)<1e-10) z=p.D
  if (Math.abs(z-(p.D+p.a))<1e-10) z=p.D+p.a
  if (Math.abs(z-(p.D-p.a))<1e-10) z=p.D-p.a
  if (!p.a) return [+(p.D>=z),+(p.D>z)]
  if (p.dist==='two') return [
    (+(p.D-p.a>=z)+ +(p.D+p.a>=z))/2,
    (+(p.D-p.a>z)+ +(p.D+p.a>z))/2
  ]
  const prob=G(p,z)
  return [prob,prob]
}

// With a return obligation, clipped in-kind amounts replace cash settlement in the band.
function returned(q,p) {
  const {s,b,tau,u,backup,standby} = p
  const breaks=[0,backup]
  const offsets=p.a ? [-p.a,0,p.a] : [0]
  for (const d of offsets) for (const t of [-tau,tau]) {
    const y=p.D+d-q+t
    if (0<y && y<backup) breaks.push(y)
  }
  breaks.sort((a,b)=>a-b)
  const candidates=[...breaks]
  const derivative = y => standby - (s+(u-s)*G(p,q+y-tau)+(b-u)*G(p,q+y+tau))
  // Between demand breakpoints the derivative is quadratic. Compare all roots even
  // when the in-kind value is outside the cash prices and the objective is nonconvex.
  if (p.a && p.dist!=='two') for (let i=1;i<breaks.length;i++) {
    const l=breaks[i-1], width=breaks[i]-l
    if (!width) continue
    const c=derivative(l), d=derivative(l+width), mid=derivative(l+width/2)
    const a=2*(d+c-2*mid), b=d-c-a
    const disc=b*b-4*a*c
    const roots=Math.abs(a)<1e-11 ? (Math.abs(b)<1e-11 ? [] : [-c/b]) :
      disc<0 ? [] : [(-b+Math.sqrt(disc))/(2*a),(-b-Math.sqrt(disc))/(2*a)]
    for (const t of roots) if (t>0 && t<1) candidates.push(l+width*t)
  }
  let best
  for (const y of candidates) {
    const short=hinge(p,1,-q-y-tau), long=hinge(p,-1,q+y-tau)
    const within=p.D-q-y-short+long
    const cost=standby*y+u*within+b*short-s*long
    if (!best || cost<best.cost-1e-9 || (Math.abs(cost-best.cost)<1e-9 && y<best.y))
      best={y,within,short,long,cost}
  }
  const {y,within,short,long}=best
  const inside=tails(p,q-tau),outside=tails(p,q+tau)
  const slopes=inside.map((prob,i)=>s+(u-s)*prob+(b-u)*outside[i])
  return {
    parts:{本地备用:standby*y,带内返还净成本:u*within,带外补款:b*short,带外收款:-s*long},
    actions:{预先调用备用:y,期望净还电量:within,期望带外缺额:short,期望带外余量:long},
    aux:u*within,...(backup===0?sideLimits(...slopes):{})
  }
}

function graduated(q,p) {
  if (isReturn(p)) return returned(q,p)
  const {tPlus,tMinus,wPlus,wMinus,lPlus,lMinus,b,s}=p
  const a=tiered(p)?p.topPlus:lPlus, c=tiered(p)?p.topMinus:lMinus
  const deficit=hinge(p,1,-q), excess=hinge(p,-1,q)
  const overB=hinge(p,1,-q-tPlus), overS=hinge(p,-1,q-tMinus)
  const secondB=tiered(p)?hinge(p,1,-q-tPlus-wPlus):0
  const secondS=tiered(p)?hinge(p,-1,q-tMinus-wMinus):0
  const shortFee=lPlus*(overB-secondB)+a*secondB
  const longFee=lMinus*(overS-secondS)+c*secondS
  const slopes=[s-c,s-c]
  for (const [offset,jump] of [[-tMinus-wMinus,c-lMinus],[-tMinus,lMinus],[0,b-s],[tPlus,lPlus],[tPlus+wPlus,a-lPlus]]) {
    if (!jump) continue
    const [left,right]=tails(p,q+offset)
    slopes[0]+=left*jump
    slopes[1]+=right*jump
  }
  const parts={基础缺额:b*deficit,基础余量:-s*excess,缺额首档:lPlus*(overB-secondB),余量首档:lMinus*(overS-secondS)}
  if (tiered(p)) Object.assign(parts,{缺额二档:a*secondB,余量二档:c*secondS})
  return {
    parts,aux:shortFee+longFee,
    actions:{期望超带缺额:overB,期望超带余量:overS,...(tiered(p)?{其中缺额二档:secondB,其中余量二档:secondS}:{})},
    ...sideLimits(...slopes)
  }
}

const C4={
  title:'上下限不同与分档累进',
  intuition:p=>isReturn(p)?'带内多取的电以后要还，少取则取得受电权。多买一手先改变还电义务，超带时才改变现金结算。':'缺额一侧多买能省附加费，过量一侧多买可能增加附加费。即使两侧都只收超额，不同档宽也会造出不同长度的平台。',
  timeline:p=>isReturn(p)?['关市锁定进口量','按当前信息调用备用','观察区际净差','相似时段还电，带外现金结算']:['关市锁定净购量','计量最终需求','分开核对余缺档位','基础价款加各档费用'],
  info:p=>isReturn(p)?['返还带、情景估值和备用能力','最终净需求','需求揭晓前调用的备用量']:['各侧门槛、档宽和费率','最终需求','关市后没有可选动作'],
  math:p=>isReturn(p)?String.raw`令 $d=D-q-y$，$[d]_{-\tau}^{\tau}$ 为截断值，正数要还电，负数有受电权。备用单价为 $c$，可用量上限为 $K$。$$C(q)=\min_{0\le y\le K}\{cy+\mathbb E[u[d]_{-\tau}^{\tau}+b(d-\tau)_+-s(-d-\tau)_+]\}$$只结算这三段，不再叠加基础双价。`:
    String.raw`令 $z_+=x_+$、$z_-=(-x)_+$。每侧先扣除免罚量，再按首档宽度 $w_j$ 分拆，二档费率替代首档费率。$$t_j=(z_j-\tau_j)_+,\qquad F_j=\lambda_j\min(t_j,w_j)+\mu_j(t_j-w_j)_+$$ $$C(q)=\mathbb E[\Phi(D-q)+F_++F_-]$$单档时令 $\mu_j=\lambda_j$。正好达到门槛时超额量为零。`,
  algorithm:p=>isReturn(p)?'对所有情景共用一个备用量。检查容量端点、折点及各区间内所有驻点，三角分布下各段导数至多二次。最低成本相同时先选较小备用量。':'先按各侧实际落入的档位分配数量，再乘档价。正部期望按三角分布分段解析积分，两点分布逐点相加。',
  theory:p=>isReturn(p)?String.raw`待核实。若 $s\le u\le b$，三段斜率有序，与备用量联合凸，重选备用后仍满足 DMR。实际返还机会成本与现行条款待核实。`:
    String.raw`当 $b\ge s$ 且两侧费率非负、向外非减时，成本凸，满足 DMR。若外档更便宜，跨档边际可能上升，需检查当前可行网格。`,
  shape:p=>isReturn(p)?'备用为零时，从左到右单位价值为带外付价、返还估值、带外收价。备用可用时，部分区间会转为备用单价。图中门槛按未调用备用标注。':'缺额一侧，价值是缺额价加当前附加费率。余量一侧，价值是余量售价减当前费率。加宽首档只把外侧转折推远。',
  random:p=>isReturn(p)?'固定备用时需求误差平移两条边界。关市后按分布选择备用，动作也可切换，不能直接平滑已优化的确定曲线。':'固定门槛和费率时，各情景按需求平移，连续误差使阶梯变成斜坡。改变档价只调高度。',
  limits:p=>isReturn(p)?'SAPP 指南第 16 页的敏感性分析。按一小时将 25 MW 换成 25 MWh。无平衡激活，返还估值、币种、备用成本和一手 1 MWh 均为示例。现行门槛与区内协议待核实。':'分档是教学示例。印度的档宽会随实时成交后的计划变化，需按实时拍卖模型重算。南部非洲的实物返还另选下方规则。',
  params:[
    choice('variant','计费结构','tiers',[['bands','两侧单档'],['tiers','两侧各两档'],['return','SAPP 带内还电']]),
    num('tPlus','缺额免罚量',0,40,1,20,'',notReturn),num('tMinus','余量免罚量',0,40,1,10,'',notReturn),
    num('lPlus','缺额首档费率',0,60,1,20,'',notReturn),num('lMinus','余量首档费率',0,60,1,10,'',notReturn),
    num('wPlus','缺额首档宽',1,30,1,15,'',tiered),num('wMinus','余量首档宽',1,30,1,20,'',tiered),
    num('topPlus','缺额二档费率',0,80,1,40,'',tiered),num('topMinus','余量二档费率',0,80,1,25,'',tiered),
    num('tau','还电带半宽',0,45,1,25,'MWh',isReturn),num('u','还电机会成本',0,120,1,50,'元/MWh',isReturn),
    num('backup','本地备用上限',0,40,1,0,'MWh',isReturn),num('standby','备用成本',0,120,1,60,'元/MWh',isReturn),
    'a','dist'
  ],
  grid:p=>energy(isReturn(p)?'MWh':'单位','元')(),
  solve:graduated,aux:p=>isReturn(p)?'带内还电净成本（元）':'两侧附加费（元）',initial:80,
  markers:p=>isReturn(p)?[[p.D-p.tau,'还电界'],[p.D+p.tau,'收电界']]:
    [[p.D-p.tPlus,'缺额门槛'],[p.D,'零偏差'],[p.D+p.tMinus,'余量门槛'],
    ...(tiered(p)?[[p.D-p.tPlus-p.wPlus,'缺额换档'],[p.D+p.tMinus+p.wMinus,'余量换档']]:[])]
}


// Thresholds and balances are affine in realized demand and q. Charge only the
// overflow at each checkpoint. Never settle the prior snapshot as a second supply.
function proportions(p) {
  const {basis,alpha}=p
  const history=aggregated(p)?p.pastUse-p.pastBuy:0
  const tauD=basis==='position'||basis==='plan'?0:alpha
  const tauQ=basis==='position'?alpha:0
  const tau0=alpha*(basis==='plan'?p.plan:aggregated(p)?p.pastUse:0)
  return {history,tauD,tauQ,tau0}
}
function ratio(q,p) {
  const {history,tauD,tauQ,tau0}=proportions(p)
  const constant=q*tauQ+tau0
  const final=history-q
  const shortage=hinge(p,1,final), surplus=hinge(p,-1,-final)
  const slopes=tails(p,-final).map(prob=>p.s+(p.b-p.s)*prob)
  function overflow(d,share) {
    let total=0
    for (const sign of [1,-1]) {
      // k D + c - h q > 0. At a threshold the active side depends on the sign of h.
      const k=sign*d-tauD, c=sign*(history-share*q)-constant, h=sign*share+tauQ
      total+=hinge(p,k,c)
      const tail=k===0 ? [+(c>=-1e-10),+(c>1e-10)] : tails(p,-c/k)
      const [weak,strict]=k<0 ? [1-tail[1],1-tail[0]] : tail
      slopes[0]+=p.charge*h*(h>0?weak:strict)
      slopes[1]+=p.charge*h*(h>0?strict:weak)
    }
    return total
  }
  const end=overflow(1,1), early=p.basis==='hourly'?overflow(0.5,p.share):0
  return {
    parts:{缺额结算:p.b*shortage,余量收入:-p.s*surplus,
      ...(p.basis==='hourly'?{首段累计考核:p.charge*early}:{}),
      [p.basis==='month'?'月末净额考核':'期末超限费']:p.charge*end},
    actions:{期望门槛:constant+tauD*p.D,期末净缺额均值:p.D+final,
      ...(p.basis==='hourly'?{首段期望超限量:early}:{}),期末期望超限量:end},
    aux:p.charge*(end+early),...sideLimits(...slopes)
  }
}
function ratioMarkers(p) {
  const {history,tau0,tauD,tauQ}=proportions(p)
  const marks=[]
  function checkpoint(start,share,label) {
    for (const side of [1,-1]) {
      const denominator=share+side*tauQ
      if (denominator>0) marks.push([(start-side*(tau0+tauD*p.D))/denominator,label+(side===1?'下界':'上界')])
    }
  }
  checkpoint(history+p.D,1,'期末')
  if (p.basis==='hourly') checkpoint(history+0.5*p.D,p.share,'首段')
  return marks
}
const C5={
  title:'比例门槛、累计偏差与月度回收',
  intuition:'比例相同，按合同量、计划量或实用量算出的免罚带不同。逐时考核会留下中途超限的费用，月末只算一次则允许前后抵消。',
  timeline:['固定历史净仓及计划','确定当前合约量','观察分段实际用量','对选定检查点计费'],
  info:['比例、计费方式和历史量','当前实际用量','锁仓后无主动调整'],
  math:p=>aggregated(p)?
    String.raw`历史用量 $Q_0$、已购 $M$，令 $e_0=Q_0-M$。示例把新增需求平分为两段，首段已购占比为 $\beta$。$$e_1=e_0+D/2-\beta q,\quad e_2=e_0+D-q,\quad \tau=\alpha(Q_0+D)$$ $$C(q)=\mathbb E[\Phi(e_2)+\lambda\sum_{j\in J}(|e_j|-\tau)_+]$$逐时取 $J=\{1,2\}$，月末仅取 $J=\{2\}$。` :
    String.raw`缺额或盈余超过当期门槛才收费，计费量只含超出部分。$$\tau=\alpha B,\qquad C(q)=\mathbb E[\Phi(D-q)+\lambda(|D-q|-\alpha B)_+]$$基数 $B$ 分别取本次净仓 $q$、已定计划 $L$ 或实际量 $D$。`,
  algorithm:'把每个超限量写成两个仿射函数的正部之和。按同一实际需求逐项计算基础价和各次附加费，取条件期望。最终能量只结一次。',
  theory:'本例各门槛在给定情景下对仓位仿射，正部成本权重非负。所有版本均满足弱 DMR。比例门槛配合全额计费时须重算。',
  shape:p=>aggregated(p)?'首段配量占比改变中途费的拐点。改变历史净缺额会移动期末零点及两边门槛。':
    String.raw`按净仓计时，边界在 $D/(1+\alpha)$ 与 $D/(1-\alpha)$，两边附加斜率的绝对值分别是 $\lambda(1+\alpha)$、$\lambda(1-\alpha)$。按固定计划和实用量计费，两侧斜率幅度均为 $\lambda$。`,
  random:'固定计划时，需求只水平平移整条曲线。按实际量或仓位计算时边界移动速度不同，不能用一个卷积核描述全部变化。两点情景会留下台阶。',
  limits:'这里是双侧同费率、两段等用量的教学例。山东按同一省级价差确定回收方向，德国按工业计量日量给容差，澳洲达到比例后按全部偏差计，均有独立算例。',
  params:[
    choice('basis','门槛及检查频率','position',[['position','净仓比例'],['plan','给定计划比例'],['actual','实际用量比例'],['hourly','逐时累计'],['month','月末净额']]),
    num('alpha','门槛比例',0,0.5,0.01,0.2),num('charge','每单位超限费',0,60,1,20),
    num('plan','固定计划',10,200,5,120,'',p=>p.basis==='plan'),
    num('pastUse','前期用量',0,180,5,100,'',aggregated),num('pastBuy','其他净仓',0,180,5,110,'',aggregated),
    num('share','首段配量比例',0.1,0.9,0.05,0.35,'',p=>p.basis==='hourly'),
    'a','dist'
  ],
  solve:ratio,markers:ratioMarkers,aux:'超限费（元）',initial:83
}

// PEG. R, A and H have to be a consistent history. UI controls parameterize them
// as net share, absolute volume and historic volume-weighted price.
export function pegMonth(x,R,A,H,P) {
  return A+Math.abs(x)===0?0:(R+x)*(H+P*Math.abs(x))/(A+Math.abs(x))
}
function pegHistory(p) {
  return {R:p.A*p.netShare, A:p.A, H:p.A*p.historyPrice}
}
function pegBill(q,p) {
  const {R,A,H}=pegHistory(p), P=p.gasPrice
  // Subdivide geometrically away from the kink. On each interval the largest
  // denominator is at most twice the smallest, even for a very small history.
  const cuts=[q]
  if (A>0) for(let w=A;w<Math.abs(q-p.D)+p.a;w*=2) cuts.push(q-w,q+w)
  const m=mean(p,d=>{
    const x=d-q, den=A+Math.abs(x)
    const price=den?(H+P*Math.abs(x))/den:0
    const derivative=sign=>den ? P+(H-P*A)*(A-sign*R)/den**2 : P
    return {cost:pegMonth(x,R,A,H,P),price,
      left:derivative(x>=0?1:-1),right:derivative(x>0?1:-1),
      weight:den?Math.abs(x)/den:0}
  },cuts)
  const today=P*(R+p.D-q)
  return {
    parts:{全月净缺额按今日价:today,历史价格权重调整:m.cost-today},
    actions:{历史净缺额:R,历史绝对量:A,历史加权金额:H,当日平均权重:m.weight,期望月净缺额:R+p.D-q,月结均价期望:m.price},
    aux:m.price,...sideLimits(m.left,m.right)
  }
}
function pegDaily(q,p) {
  const premium=0.025*Math.abs(p.gasPrice)
  const buy=p.gasPrice+premium,sell=p.gasPrice-premium
  const [left,right]=tails(p,q)
  return {
    parts:{当日补购:buy*hinge(p,1,-q),当日回售:-sell*hinge(p,-1,q)},
    actions:{缺额单价:buy,盈余单价:sell,净缺额均值:p.D-q},
    aux:sell+(buy-sell)*right,
    ...sideLimits(sell+(buy-sell)*left,sell+(buy-sell)*right)
  }
}
const C6={
  title:'历史权重重算 · 法国 PEG',
  intuition:'多买一手会缩小当天缺口，还会改变历史高价气在整月的权重。昨天剩下的气越值钱，今天从少缺一手到刚好平衡时，节省额反而可能增加。',
  timeline:['月末气日 02:00 关市','假设 03:00 前无场外对手','核实气量与 ALIZES 资格','适用日进月结，普通用户按日结算'],
  info:['月内已知净缺额、绝对量及加权金额','最后一日用气量','只考察没有场外深度的状态'],
  math:String.raw`月末，$x=D-q$。$R$ 为历史净缺额，$A$ 为历史各日绝对偏差之和，$H$ 为各日均价乘该日绝对偏差的金额之和。令当日 PEG 均价为 $P$。$$C(q)=\mathbb E[M(x)],\quad M(x)=(R+x)\frac{H+P|x|}{A+|x|}$$分母为零时成本为零。未订阅者在无管网干预时按日结，成本为 $\mathbb E[(P+0.025|P|)x_+-(P-0.025|P|)(-x)_+]$。`,
  algorithm:p=>{
    const {R,A,H}=pegHistory(p)
    return '当前历史净缺额 R = '+(+R.toFixed(3))+' MWh，历史绝对量 A = '+A+' MWh，加权金额 H = '+H+' 欧元。R 等于 A 乘净缺额占比，H 等于 A 乘历史加权均价。各需求情景先更新价格，再乘月净额。连续情景在零点和距零点 A、2A、4A 等位置分段积分。'
  },
  theory:'存在反例。默认历史盈余 1 MWh、历史价 60、今日价 30，确定需求下的三笔月结净成本为 40、0、−60 欧元。后一手价值从 40 升至 60。普通日结的两侧价格有序，满足弱 DMR。',
  shape:String.raw`若 $H=PA$，成本退化为按今日价计算的仿射项。偏差不为零时，$$v(q)=P+\frac{(H-PA)(A-R\,\mathrm{sgn}(x))}{(A+|x|)^2}$$这是固定需求的连续边际。离散一手会跨过一段变化的权重。`,
  random:'固定月内历史和今日价，只有需求变化时是水平平移，期望相当于卷积，可缓和峰值。历史状态变化会重塑曲线。价格和净缺额相关时要对乘积取期望。',
  limits:'NaTran D2 第 11–14 条。主线条件是已订阅、最后一日符合服务资格，历史均属适用日。日结对照为未订阅者，营业条件相同且无管网干预。忽略与仓位无关的固定费。',
  scenarios:'虚线用气量固定为 100 MWh，实线只改变当天用气量。两种结算采用同一需求和当日气价。历史净缺额为负表示盈余。',
  params:[
    num('A','历史绝对量 A',0,40,1,1,'MWh'),num('netShare','净缺额占绝对量',-1,1,0.1,-1,'',p=>p.A>0),
    num('historyPrice','历史加权均价',-40,120,1,60,'欧元/MWh',p=>p.A>0),
    num('gasPrice','当日 PEG 均价',-40,120,1,30,'欧元/MWh'),'a','dist'
  ],
  solve:pegBill,grid:energy('MWh','欧元'),aux:'月结均价期望（欧元/MWh）',initial:98,
  markers:p=>[[p.D,'当日平衡'],[p.D+pegHistory(p).R,'月内平衡']]
}
const PEGDAY={
  ...C6,title:'法国 PEG · 未订阅日结',solve:pegDaily,aux:'右侧连续边际（欧元/MWh）',
  markers:p=>[[p.D,'当日平衡']],
  intuition:'无干预时，补购价和回售价对当日均价各作 2.5% 的调整。未订阅者不重算历史权重。',
  theory:'普通日结价格有序，满足弱 DMR。'
}


export function auPair(q,Q,P,r) {
  const e=Q-q
  // Multiply first to retain the inclusive 5% boundary on the integer GJ grid.
  const hit=+(20*Math.abs(e)>=q)
  return {base:P*e,extra:0.25*P*r*Math.abs(e)*hit,hit,Q}
}
function australia(q,p) {
  if (q<=0) return null
  const probability=p.report==='missing'?0:p.fixed?1:p.rho
  const m=mean({...p,D:p.Q},Q=>auPair(q,p.report==='cap'?Math.min(q,Q):Q,p.P,Number(p.r)),
    [0.95*q,q,1.05*q])
  const extra=probability*m.extra
  const received=(1-probability)*q+probability*m.Q
  return {
    parts:{交收量差:probability*m.base,责任调整:extra},
    actions:{交收量均值:received,净偏差均值:received-q,门槛量:q/20,触发概率:probability*m.hit,
      责任系数:Number(p.r)},
    aux:extra
  }
}
const validReport=p=>p.report!=='missing'
const AU={
  title:'澳大利亚 Wallumbilla · 配对交收',
  intuition:'合同量增加会同时改变申报偏差和 5% 门槛。恰好达到门槛就对整笔偏差做责任调整，下一手又回到按增量计算。',
  timeline:['日前 13:00 锁定单笔净额','假设后市没有深度','交收故障后双方确认实量及责任','按地点气日均价逐笔结算'],
  info:['合同量、故障分布与设定责任','故障是否发生及实际交收量','本例无可成交的后续调整'],
  math:String.raw`令 $Q$ 为实际确认的交收量，$P$ 为该地点气日加权价，$e=Q-q$。$$J_B=P e+0.25P r|e|\mathbf 1_{\{|e|\ge0.05q\}}$$本方、对方、均无责任分别取 $r=1,-1,0$。单笔 $q>0$，一手 100 GJ。这里 $C(q)=\mathbb E[J_B]$，只看结算项，不重复计入购气款。`,
  algorithm:'正常时足量交收。故障时按设定的实报量，或取合约量与设备上限中的较小值。逐情景用 20 倍绝对偏差与合约量比较，在两处触发界和零偏差处分段积分。未有效申报按足量处理。',
  theory:'有反例。固定交收 3800 GJ、本方有责、价格 10 澳元/GJ，3900、4000、4100 三处成本为 −1000、−1500、−2250 澳元。多买一手的价值从 500 升至 750，二阶差分 −250 澳元。',
  shape:String.raw`实量固定时，触发区为 $q\le Q/1.05$ 或 $q\ge Q/0.95$。短交侧从 3900 到 4000 GJ，新增的 500 澳元责任费抵消了一半节省额。对方有责时附加项反号。`,
  random:'若只有故障概率变化，足量时结算项为零，故障曲线按概率缩放，门槛位置不动。连续故障量能平滑跳点，但不保证恢复 DMR。',
  limits:'AEMO 结算方法 v5.3 表 1。单笔配对，订约管容覆盖图示区间，不计与该结算项无关的生产用气净成本。实际多笔须逐一配对核算，责任归属不由买方选择。',
  scenarios:'虚线固定为故障、交收量取设定中心。实线按故障概率混合正常与故障，波动半宽只作用于故障分支。未有效申报时两线均按足量结算。',
  params:[
    choice('report','交收状态','reported',[['reported','实报固定中心量'],['cap','收气能力受限'],['missing','未有效申报']]),
    { ...choice('r','责任归属','1',[['1','本方有责'],['-1','对方有责'],['0','均无责']]),show:validReport },
    num('Q','故障交收量或上限',3000,5000,50,3800,'GJ',validReport),
    num('P','地点均价',0,40,0.01,10,'澳元/GJ',validReport),
    num('rho','故障概率',0,1,0.05,0.5,'',validReport),
    num('a','故障量半宽',0,700,25,0,'GJ',validReport),
    {...choice('dist','故障量分布','tri',[['tri','对称三角'],['two','等权两点']]),show:p=>validReport(p)&&p.a>0}
  ],
  grid:()=>({lo:2000,hi:6000,step:100,money:'澳元',unit:'GJ'}),initial:3900,
  markers:p=>validReport(p)?[...(p.report==='cap'?[]:[[p.Q/1.05,'多交界']]),[p.Q/0.95,'少交界']]:[],
  solve:australia,aux:'责任调整（澳元）'
}

export function sdRates(spread,gamma) {
  return {a:plus(-gamma*spread),b0:plus(gamma*spread)}
}
function shandong(q,p) {
  const z=p.M+q
  const vol=p.fixed?0:p.dVol
  const low=sdRates(p.d-vol,p.gamma),high=sdRates(p.d+vol,p.gamma)
  const a=(low.a+high.a)/2,b0=(low.b0+high.b0)/2
  const monthly={...p,D:p.Q}
  const upper=hinge(monthly,-p.u,z), lower=hinge(monthly,p.l,-z)
  const gross=a*upper+b0*lower
  const [loLeft,loRight]=tails(monthly,z/p.l)
  const [hiLeft,hiRight]=tails(monthly,z/p.u)
  const slope=(lo,hi)=>p.theta*p.U+(1-p.w)*(b0*lo-a*(1-hi))
  return {
    parts:{参考点差价:-p.theta*p.U*(q-p.q0),高仓回收:a*upper,低仓回收:b0*lower,自身返还:-p.w*gross},
    actions:{当月总净仓:z,期望高仓系数:a,期望低仓系数:b0,平均超上限量:upper,平均低于下限量:lower},
    aux:(1-p.w)*gross,...sideLimits(slope(loLeft,hiLeft),slope(loRight,hiRight))
  }
}
const SD={
  title:'山东 · 参考点差价与月度回收',
  intuition:'加仓先改变固定价部分的参考点抵扣，还可能改变全月的回收额。两端是否收费由同一个全省价差决定，自身分到的返还要扣掉。',
  timeline:['最后一场月内滚撮关市','日前申报及实时调度','按参考点价计算差价','按月结算量核回收与返还'],
  info:['初仓、其他时段净仓及固定价比例','月结算量与全省价差','日前申报与本次仓位分离'],
  math:String.raw`其他净仓为 $M$，月总仓 $z=M+q$，月结算量 $Q$。省级合约价减参考价为 $d$。$$a=(-\gamma d)_+,\quad b_0=(\gamma d)_+$$ $$H(z)=a(z-uQ)_++b_0(lQ-z)_+$$ $$C(q)=\mathbb E[-\theta U_*(q-q_0)+(1-w)H(z)]+\text{常数}$$图中常数归零。$U_*$ 为小时参考点加权均价，$w$ 为买方自身返还份额。历史购电款、固定价成交款不再计入。`,
  algorithm:'先按省级价差逐情景取正部，再乘相应超限量。月结算量与两点省级价差在本例独立，因此可以分别求期望。实际存在相关性时须用联合情景。日前、实时购电和其他分摊在本例对新增仓位的最优值相同，作为常数省略。',
  theory:'后续可行集和月结算量分布不随新增仓位变化时，非负权重下的凸回收项加仿射差价，满足弱 DMR。这是差价结算对照。',
  shape:String.raw`固定情景下两条界线在 $lQ-M$ 和 $uQ-M$。正价差只收低仓，负价差只收高仓。自返份额为 1 时只剩单位价值 $\theta U_*$。若某一侧费率为零，该侧界线没有折角。`,
  random:'月用电量扰动使两道界线以不同速度移动。省级价差跨零时，期望账单可能两侧都有金额，单个情景仍只有一侧收费。参考价只改变基础平台。',
  limits:'山东 2026 年 4 月版第 14.3、14.10.4、14.10.6 条。2027 年通知的固定价比例为 50%。阈值、额度、其他仓位、价格和 1 MWh 步长均为可行区间内的教学设定。假设市场力回收未触发。',
  scenarios:'虚线取月结算量和省级价差的中心值。实线在月量波动之外，还可加入独立等概率的正负价差扰动。',
  params:[
    num('M','其他月内净仓 M',800,1000,5,900,'MWh'),num('Q','月结算量中心',900,1100,5,1000,'MWh'),
    num('q0','小时初仓',0,30,1,20,'MWh'),num('theta','固定价比例',0,1,0.05,0.5),
    num('U','小时参考点价',-100,600,5,350,'元/MWh'),num('d','全省价差中心',-150,150,5,60,'元/MWh'),
    num('gamma','回收系数',0,1,0.05,0.8),num('w','自身返还份额',0,1,0.01,0.05),
    num('l','下限比',0.9,1,0.01,0.98),num('u','上限比',1,1.1,0.01,1.02),
    num('dVol','价差两点半宽',0,150,5,0,'元/MWh'),num('a','月结算量半宽',0,100,5,20,'MWh'),
    choice('dist','月结算量分布','tri',[['tri','对称三角'],['two','等权两点']])
  ],
  grid:energy('MWh','元'),initial:80,solve:shandong,aux:'净回收（元）',
  markers:p=>[[p.l*p.Q-p.M,'低仓界'],[p.u*p.Q-p.M,'高仓界']]
}

// German THE. All actions are chosen before the final load is observed. Search in
// integer kWh; the plotted contract step remains 1 MWh.
export function theBill(q,p,y) {
  const daily=p.P, fee=p.mol==='both'?p.f:0
  const spread=Math.max(0.02*daily,fee)
  const buy=daily+spread, sell=daily-spread
  const z=p.early-q-y, b=0.075*p.rlmPast
  const short=hinge(p,1,z), long=hinge(p,-1,-z)
  const prev=hinge(p,-0.075,Math.abs(p.early)-b)
  const last=hinge(p,0.925,z-b)+hinge(p,-1.075,-z-b)
  const parts={场外净支出:daily*y+p.halfSpread*Math.abs(y),前段累计超限:fee*prev,末段累计超限:fee*last,
    日终缺额:buy*short,日终余量:-sell*long}
  return {parts,actions:{关市后净购:y,期望容差:b+0.075*p.D,期望日末缺额:short,期望日末余量:long,
    日终付价:buy,日终收价:sell,灵活费率:fee},aux:fee*(prev+last)}
}
function germany(q,p) {
  const cap=Math.round(1000*p.K)
  const cost=k=>Object.values(theBill(q,p,k/1000).parts).reduce((a,b)=>a+b,0)
  let lo=-cap,hi=cap
  while(lo<hi){
    const k=Math.floor((lo+hi)/2)
    // Direct ties toward 0, including plateaus with zero OTC spread.
    const diff=cost(k+1)-cost(k)
    if (diff < -1e-10 || (Math.abs(diff)<=1e-10 && k<0)) lo=k+1
    else hi=k
  }
  return theBill(q,p,lo/1000)
}
const THE={
  title:'德国 THE · 逐时超限与气日结算',
  intuition:'末小时多买一手能改变日净额和最后一次累计偏差，却不能撤销上个小时已形成的超限。容差只用于灵活费，不能抵消日终短缺。',
  timeline:['02:00 末小时合约关市','04:29 前按已知报价调仓','计量最后一小时负荷','逐时核超限，日终另结净额'],
  info:['前段累计缺口、已用气量、场外报价','末小时工业用气量','看到实量前决定净买入或卖出'],
  math:String.raw`教学中前 22 小时累计偏差为零，倒数第二小时末为 $e$，前 23 小时工业用气为 $R$。仅末小时有后市深度。$$X=e+D-q-y,\quad B=0.075(R+D)$$ $$F=f[(|e|-B)_++(|X|-B)_+]$$ $$C(q)=\min_{|y|\le K}\mathbb E[Py+c|y|+F+V^-X_+-V^+(-X)_+]$$同一 $y$ 用于所有末小时需求。报价单位欧元/MWh，$y$ 按整数 kWh，合约每手 1 MWh。`,
  algorithm:'无调用时令 f 为零。双向时假设各一笔 MOL 1 平衡成交，价格为日均价 P 加减 f，灵活费率即 f。日终付价和收价分别为 P 加减 max(0.02P, f)。解析积分各正部后，二分搜索净购格点上首次不再降本的位置，同成本选离零最近者。',
  theory:'已知后市深度和外生负荷分布下，各情景对净仓加场外净购量凸，场外价差成本凸。整数 kWh 网格上合并非减边际后仍凸，按整 MWh 比较满足弱 DMR。',
  shape:'图上标未调仓时的门槛。即使未出容差带，日终偏差仍按双价结算。可用深度增加会扩大按场外报价调仓的平台，已发生的前段超限费只改成本水平。',
  random:'负荷同时改变日净额和 7.5% 容差。短缺侧和盈余侧门槛移动速度不同。调仓先于计量，不能在每条已知需求路径上各找一次最优量。',
  limits:'THE 平衡组合同 2024-10-01 版第 6、10、14 条。选择工业小时计量买方。前段偏差、双向平衡调用和后市深度取情景参数，未还原全日订单簿、热值调整与分摊常数。',
  scenarios:'固定和随机两条线分别在各自的需求分布下选择一笔场外净购，故账单动作是事前最优量，并非事后平均动作。',
  params:[
    num('early','前段累计缺额',-40,40,1,20,'MWh'),num('rlmPast','前段工业用量',50,400,5,100,'MWh'),
    num('P','气日加权均价',10,100,1,40,'欧元/MWh'),
    choice('mol','平衡调用','both',[['both','双向且产生成本'],['none','无调用']]),
    num('f','平衡成交半价差',0,20,0.5,5,'欧元/MWh',p=>p.mol==='both'),
    num('K','场外双向深度',0,40,1,10,'MWh'),num('halfSpread','场外半价差',0,20,0.5,2,'欧元/MWh'),
    'a','dist'
  ],
  grid:energy('MWh','欧元'),initial:105,solve:germany,aux:'逐时灵活费（欧元）',
  markers:p=>{
    const z=p.D+p.early, band=0.075*(p.rlmPast+p.D)
    return p.mol==='both'&&p.f>0?[[z-band,'缺额超限'],[z,'日净平衡'],[z+band,'余量超限']]:[[z,'日净平衡']]
  }
}
export const models={C4,C5,C6,AU,SD,THE,PEG:C6,PEGDAY}
