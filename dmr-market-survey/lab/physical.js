import { G, integrate, mean } from './core.js'

const pos = x => Math.max(0, x)
const clip = (x, lo, hi) => Math.max(lo, Math.min(x, hi))
const close = (x, y) => Math.abs(x - y) < 1e-9
const select = (key, label, options, show) => ({key, label, value:options[0][0], options, show})
const range = (key, label, value, min, max, unit, show, step = 1) =>
  ({key, label, value, min, max, step, unit, show})
const byMode = (key, fields) => p => fields[p[key]] ?? fields.other
const e1 = fields => byMode('modeE1',fields)
const e4 = fields => byMode('modeE4',fields)
const scaleGrid = (step, unit, money='元') => ({lo:30*step, hi:170*step, step, unit, money})
const sampleD = p => p.dist==='two' ? p.D-p.a : p.D

// Right and left limits of the continuous extension. Atoms matter even with a
// continuous settlement function. A pair [height, z] adds height × Pr(D > z).
function slopes(p, base, terms) {
  let right = base, jump = 0
  for (const [height,z] of terms) {
    if (!p.a && close(p.D,z)) {
      jump += height
    } else if (p.a && p.dist==='two' && close(Math.abs(z-p.D),p.a)) {
      right += z<p.D ? height/2 : 0
      jump += height/2
    } else {
      right += height*G(p,z)
    }
  }
  return close(jump,0) ? {v:right} : {limits:[right+jump,right]}
}

// E1. Demand is revealed before the plant chooses u in these two variants.
function curtail(q,p) {
  const quadratic = p.modeE1==='quad'
  const uStar = d => clip(d-q,0,30)
  const t = p.tierE1
  const x = mean(p,d=>{
    const u = uStar(d), rest = d-q-u
    return {
      u, cost:quadratic ? 20*u+u*u : 35*u+30*pos(u-t),
      buy:p.b*pos(rest), sell:-p.s*pos(-rest)
    }
  },quadratic ? [q,q+30] : [q,q+t,q+30])
  return {
    parts:{减载损失:x.cost, 缺额款:x.buy, 售余收入:x.sell},
    actions:{期望减载:x.u, ['若需求为' + sampleD(p) + '，减载']:uStar(sampleD(p))},
    aux:x.u,
    ...quadratic ? {v:20+2*x.u} : slopes(p,20,[[15,q],[30,q+t],[15,q+30]])
  }
}

// The German plant must balance the known forecast. The error only enters the bill.
const DE_LOT = .025
function forecast(q,p) {
  const u = DE_LOT*p.D-q, t = DE_LOT*p.tierE1
  if (u < -1e-9 || u>30*DE_LOT+1e-9) return null
  const err = integrate(p,d=>pos(d-p.D)*DE_LOT,[p.D])
  return {
    parts:{首档及基础减载:35*u, 第二档加价:30*pos(u-t), 同价误差期望:0, 缺额附加期望:p.floorE1*err},
    actions:{预测减载量:u, 期望正误差:err},
    aux:u,
    ...close(u,t) ? {limits:[65,35]} : {v:u>t ? 65 : 35}
  }
}

// SAPP sensitivity case. One reserve call across all outcomes. The surrender
// value can lie outside [s,b], so a local optimum or a convex solver is unsafe.
function reserve(q,p) {
  const t = 25, u = p.returnE1
  const nodes = !p.a ? [p.D] : [p.D-p.a,p.D,p.D+p.a]
  const lo = q, hi = q+p.K
  const cuts = [lo,hi,...nodes.flatMap(d=>[d-t,d+t]).filter(z=>lo<z && z<hi)]
  const points = [...new Set(cuts)].sort((a,b)=>a-b)
  const candidates = points.slice()
  if (p.a && p.dist!=='two') {
    // On each open interval, the derivative is a quadratic in r ∈ [0,1].
    const deriv = z => p.p-p.s-(u-p.s)*G(p,z-t)-(p.b-u)*G(p,z+t)
    for (let i=1; i<points.length; i++) {
      const l=points[i-1], h=points[i]
      const c=deriv(l), m=deriv((l+h)/2), e=deriv(h)
      const a=2*(e+c-2*m), b=e-c-a
      const disc=b*b-4*a*c
      const roots = Math.abs(a)<1e-10 ? (Math.abs(b)>1e-10 ? [-c/b] : []) :
        disc>=0 ? [(-b+Math.sqrt(disc))/(2*a),(-b-Math.sqrt(disc))/(2*a)] : []
      for(const r of roots) if (0<r && r<1) candidates.push(l+(h-l)*r)
    }
  }
  let best, cost=Infinity
  for(const z of candidates) {
    const x=mean(p,d=>({
      k:clip(d-z,-t,t), buy:p.b*pos(d-z-t), sell:-p.s*pos(z-d-t)
    }),[z-t,z+t])
    const y=z-q, v=p.p*y+u*x.k+x.buy+x.sell
    if(v<cost-1e-9 || (close(v,cost) && y<best.aux)) {
      cost=v
      best={
        parts:{备用调用:p.p*y, 带内返还机会成本:u*x.k, 超带付价:x.buy, 超带收价:x.sell},
        actions:{事前共同调用量:y, 期望净还电量:x.k, ['若需求为' + sampleD(p) + '，净还电']:clip(sampleD(p)-z,-t,t)},
        aux:y
      }
    }
  }
  return best
}

const E1 = {
  title:'减载或自供',
  params:[
    select('modeE1','信息与费用',[
      ['quad','见需求后 · 二次减载'],['linear','见需求后 · 两档减载'],
      ['de','德国 · 按预测调平'],['sapp','SAPP · 事前备用与返还']
    ]),
    'a','dist',
    range('tierE1','首档上限',15,1,29,'手',p=>['de','linear'].includes(p.modeE1)),
    range('floorE1','缺额附加价差',0,0,40,'欧元/MWh',p=>p.modeE1==='de'),
    range('returnE1','还电机会成本',50,0,110,'每 MWh',p=>p.modeE1==='sapp'),
    range('p','备用单价',50,20,80,'每 MWh',p=>p.modeE1==='sapp'),
    range('K','备用上限',20,0,40,'MWh',p=>p.modeE1==='sapp')
  ],
  initial:p=>p.modeE1==='de'?2:80,
  grid:p=>p.modeE1==='de'?{lo:1.75,hi:2.5,step:DE_LOT,unit:'MWh',money:'欧元'}:
    p.modeE1==='sapp'?scaleGrid(1,'MWh','计价单位'):scaleGrid(1,'单位'),
  aux:e1({de:'预测减载量（MWh）',sapp:'事前备用量（MWh）',other:'期望减载量（单位）'}),
  intuition:e1({
    quad:'先知道需求，再决定停多少产线。仓位增加时先省缺额款，接着少停产，最后多卖余量。减载越深，恢复一单位产出的价值越高。',
    linear:'先调用损失较小的产线，再调用昂贵产线。多买一手会先替代高价减载，再替代低价减载。',
    de:'关市时工厂按当时的预测减载，多买一手就少减一手。后来的运行误差只改变余差账单。',
    sapp:'先决定本地备用，随后才知道区际净差。带内须日后还电或取得收电权，今天省下的电也有价值。'
  }),
  timeline:p=>p.modeE1==='de'?['关市，已知预测','据预测减载','计量运行误差','结算余差']:
    p.modeE1==='sapp'?['关市，冻结净仓','统一调用备用','计量区际余缺','带内还电，带外收付']:
    ['关市，固定仓位','需求揭晓','选择减载量','结算剩余缺口'],
  info:p=>p.modeE1==='de'?['预测、两档成本和容量','计划执行误差','满足预测平衡的减载量']:
    p.modeE1==='sapp'?['备用费用与上限、返还带','区际净需求','事前备用量，所有情景共用']:
    ['减载成本、容量、结算价','实际需求','见需求后的减载量'],
  scenarios:e1({
    de:'需求半宽在此指运行误差的半宽，单位为手，每手 0.025 MWh。固定线取零误差，两组都按 2.5 MWh 预测调平。',
    sapp:'按一小时计，教学步长为 1 MWh。固定线需求 100 MWh，随机线对同一个备用决策取期望。',
    other:'固定线需求为 100，随机线按各情景分别调整产线后取期望。'
  }),
  math:e1({
    quad:String.raw`见到 $D$ 后，$u$ 与 $q$ 同单位，金额为元。余缺按 $80,20$ 结算。
$$C(q)=\mathbb E\min_{0\le u\le30}\{20u+u^2+\Phi(D-q-u)\}.$$
$$u^*=\min(30,(D-q)_+),\qquad v(q)=20+2\mathbb E[u^*].$$`,
    linear:String.raw`用 $t$ 表示首档容量，每手一单位。减载每单位先付 35 元，再付 65 元，均介于售余价 20 和补购价 80 之间。
$$C(q)=\mathbb E\min_{0\le u\le30}\{35u+30(u-t)_++\Phi(D-q-u)\}.$$
$$u^*=\min(30,(D-q)_+).$$
在可微处，$v(q)=20+15G(q)+30G(q+t)+15G(q+30)$。`,
    de:String.raw`设 $\widehat D=2.5$ MWh，每手 $0.025$ MWh。$t$ 是首档手数乘以每手电量，$e$ 是实耗相对减载后计划的零均值误差，$r$ 是演示用缺额附加价差。
$$C(q)=\min_{\substack{0\le u\le0.75\\q+u=\widehat D}}\{35u+30(u-t)_++\mathbb E[50e+r e_+]\}.$$
预测已知。可行域为 $1.75\le q\le2.5$，$u^*=\widehat D-q$。两侧每 MWh 的边际价值为 65、35 欧元。`,
    sapp:String.raw`用指南口径示意一小时区际结算。$z=D-q-y$，$\tau=25$ MWh，$k(z)=\max(-\tau,\min(\tau,z))$。$u$ 为每 MWh 还电机会成本，备用单价 $p$。
$$C(q)=\min_{0\le y\le K}\{py+\mathbb E[u k(z)+80(z-\tau)_+-20(-z-\tau)_+]\}.$$
$y$ 在 $D$ 揭晓前确定，负的带内数量表示未来收电。每增一手重选 $y$，按最优成本差计算。`
  }),
  algorithm:e1({
    de:'预测约束唯一决定减载量。先按两档算产出损失，再加误差期望款。普通同价下均值为零，可提高附加价差观察成本平移。',
    sapp:'以两条返还边界碰到分布端点或峰值的位置分段。三角分布下各段目标的导数是至多二次式，比较全部内部驻点和端点。固定与两点情景只需比较各段端点。并列时选较小调用量。',
    other:'用减载替代缺额款，最多减到没有缺额或触及容量。继续减载换取售余没有额外收益。在换档和触顶处切开积分，按情景累加各项。'
  }),
  theory:e1({
    sapp:'若售余价不高于还电价值，且还电价值不高于缺额价，联合成本凸，优化后满足弱 DMR。超出此区间时需检查实际参数，原案例仍待核实。',
    de:'在可行仓位内，两档减载损失凸，误差项与仓位无关，故满足弱 DMR。',
    other:'减载成本与余缺成本均凸，取最小值消去连续减载量后仍凸。取期望保留凸性，满足弱 DMR。'
  }),
  shape:e1({
    quad:'固定需求下，仓位从 70 升至 100 时减载量逐单位下降，边际从 80 线性降到 20。斜率来自二次产出损失。仓位 80 时减载 20，连续边际 60，下一手省 59 元。',
    linear:'固定需求时从左到右依次节省 80、65、35、20。首档上限只移动中间的换档点，两个端点仍在 70 和 100。',
    de:'仓位越过预测减去首档容量时，恢复一单位产出的价值由 65 降至 35。改变首档容量能移动该点。',
    sapp:'标线给出未调备用时的返还边界。调用备用会把边界向左移。若还电代价超过缺额现金价，多买一手进入带内时可能更值钱。'
  }),
  random:e1({
    de:'固定预测后，误差分布只影响与仓位无关的期望常数。两条边际重合。更早时点的预测修订才可能平滑换档点。',
    sapp:'需求波动移动带内外切换点，并可能改变事前备用。需要先对给定备用算期望再优化，不能直接平均事后最优曲线。',
    other:'需求改变整条固定情景曲线的水平位置，可以对需求扰动做卷积。连续分布摊开换档区间，两点分布仍可留下折点。'
  }),
  limits:e1({
    de:'德国工厂的预测调平是原文企业假设。示意固定同价 50 欧元/MWh，附加价差用于模拟缺额侧下限的影响。忽略新场外对手与计划更正。',
    sapp:'仅作 SAPP 指南的敏感性分析。假定无平衡激活，统一使用示例单价。现行返还带、机会成本、区内分摊和真实手数待核实。',
    other:'教学示例。允许连续减载，假定执行前已获知最终需求。德国工厂与 SAPP 的信息顺序另见各自变体。'
  }),
  markers:p=>p.modeE1==='de'?[[DE_LOT*(p.D-p.tierE1),'预测换档']]:
    p.modeE1==='sapp'?[[p.D-25,'缺额边界'],[p.D+25,'余量边界']]:
    [[p.D-30,'减载触顶'],...(p.modeE1==='linear'?[[p.D-p.tierE1,'换档']]:[]),[p.D,'需求']],
  solve:(q,p)=>p.modeE1==='de'?forecast(q,p):p.modeE1==='sapp'?reserve(q,p):curtail(q,p)
}

// E2. Demand distribution and capacity use 100-tonne lots. Cash uses tonnes.
const J_LOT = 100
const E2 = {
  title:'补购、留用与转售',
  params:[
    'a','dist','K',range('keepE2','留用净值 w',50,21,79,'元/吨'),
    range('feeE2','接收净费 g',5,0,30,'元/吨')
  ],
  initial:10000,
  grid:()=>scaleGrid(J_LOT,'吨'),
  aux:'期望留用量（吨）',
  intuition:'多接一手焦炭，钢厂先少补购，再增加留给下一炉的库存。堆场满后，只能按更低的价格转售。每吨都要支付接收净费。',
  timeline:['关市，锁定接收净费','仓单交收','知道高炉需求','补购或留用、转售'],
  info:['接收净费、留用容量、三档吨价','钢厂耗焦量','余量中留用多少、转售多少'],
  scenarios:'每手 100 吨。需求均值 100 手，半宽与容量 K 均按手设置，横轴及账单数量换算为吨。',
  math:String.raw`以下 $D,q,K$ 均已换成吨，$X=(q-D)_+$。不足部分补购，剩余量中可选留用量 $0\le r\le\min(X,K)$，余下转售。补价 $a_B=80$、留用净值 $w$、售价 $b_0=20$，单位元/吨。
$$C(q)=gq+\mathbb E[a_B(D-q)_+-w\min(X,K)-b_0(X-K)_+].$$
在可微处，按吨数的尾概率 $G$ 有
$$v(q)=b_0-g+(w-b_0)G(q-K)+(a_B-w)G(q).$$`,
  algorithm:'留用价值已扣仓储费且高于转售价，故留用量取上界。按需求等于仓位、需求等于仓位减去库容两处切开积分。一手总价值按前后相差 100 吨计算。',
  theory:'理论上满足弱 DMR。逐情景的边际依次为补购价、留用净值、转售价，各减相同的接收净费。三者有序，期望保留次序。',
  shape:'固定需求时，两处换档在需求与需求加库容。增大库容只推迟转售，增大接收净费使整条边际下移。库容为零时中段消失。',
  random:'给定吨价和容量，需求波动同步移动两处折点，边际曲线可按需求平移后取平均。接收净费若随配库结果变化，则要重新建模。',
  limits:'大商所焦炭 J 的钢厂算例。假定物流合同锁定每吨接收费，余缺可立即处理。吨价和容量用于教学，已扣除盯市与交割款的重复部分。',
  markers:p=>[[J_LOT*p.D,'需求'],...(p.K?[[J_LOT*(p.D+p.K),'留用已满']]:[])],
  solve(q,p) {
    const h=q/J_LOT, w=p.keepE2
    const keep=d=>Math.min(pos(h-d),p.K)*J_LOT
    const x=mean(p,d=>({
      buy:pos(d-h)*J_LOT, keep:keep(d), sell:pos(h-d-p.K)*J_LOT
    }),[h-p.K,h])
    return {
      parts:{接收净费:p.feeE2*q, 补购款:p.b*x.buy, 留用价值:-w*x.keep, 转售收入:-p.s*x.sell},
      actions:{期望补购吨数:x.buy, 期望留用吨数:x.keep, 期望转售吨数:x.sell,
        ['若需求为'+J_LOT*sampleD(p)+'吨，留用吨数']:keep(sampleD(p))},
      aux:x.keep,
      ...slopes(p,p.s-p.feeE2,[[w-p.s,h-p.K],[p.b-w,h]])
    }
  }
}

// E3. One first-period injection t for all second-period outcomes. Quantities
// in the optimizer are 10,000 MMBtu. The objective uses USD per MMBtu.
const NG_LOT = 10000
function storage(q,p) {
  const a = p.a, pipe = p.pipeE3, stock = p.K/2, r = Math.min(stock,p.rateE3)
  const eta = p.etaE3/100, h = q/NG_LOT, flow = (1+eta)*h/2
  const x = p.D/2-flow
  // First-period net spot purchase x+t. Second-period x+(D-D0)-t.
  // Both directions of the spot pipeline must work even at the support edges.
  const lo = Math.max(-r,-pipe-x,x+a-pipe)
  const hi = Math.min(r,pipe-x,x-a+pipe)
  if (lo>hi+1e-10) return null
  const choices = [lo,hi,-x]
  if (!a || p.dist==='two') {
    choices.push(x-a,x+a)
  } else {
    // For each first-period price c, solve Pr(D > D0-x+t) = (c+2-s)/(b-s).
    for(const c of [p.s,p.p]) {
      const tail = (c+2-p.s)/(p.b-p.s)
      if (tail<0 || tail>1) continue
      const z = tail<.5 ? 1-Math.sqrt(2*tail) : Math.sqrt(2-2*tail)-1
      choices.push(x+a*z)
    }
  }
  let best, cost=Infinity
  for (const t of new Set(choices.map(y=>clip(y,lo,hi)).sort((a,b)=>a-b))) {
    const y1=x+t, y2=x-t
    const e=mean(p,d=>({
      buy:pos(y2+(d-p.D)), sell:pos(-y2-(d-p.D))
    }),[p.D-y2])
    const v=p.p*pos(y1)-p.s*pos(-y1)+2*(stock+t)+p.b*e.buy-p.s*e.sell
    if(v>=cost-1e-10) continue
    cost=v
    best={
      parts:{
        实交量差调款:50*eta*q, 一期买入:p.p*pos(y1)*NG_LOT, 一期卖出:-p.s*pos(-y1)*NG_LOT,
        跨期储气费:2*(stock+t)*NG_LOT, 二期期望买入:p.b*e.buy*NG_LOT, 二期期望卖出:-p.s*e.sell*NG_LOT
      },
      actions:{
        每期实交:flow*NG_LOT, 期初库存:stock*NG_LOT, 一期共同净购:y1*NG_LOT, 一期共同期末库存:(stock+t)*NG_LOT,
        二期最低需求时净购:(y2-a)*NG_LOT, 二期最高需求时净购:(y2+a)*NG_LOT, 二期期望净购:y2*NG_LOT,
        二期期末库存:stock*NG_LOT
      },
      aux:(stock+t)*NG_LOT
    }
  }
  return best
}
const E3 = {
  title:'多期库存与运输',
  params:[
    'a','dist','K',
    range('rateE3','每期注采上限 R',8,0,20,'万 MMBtu'),
    range('pipeE3','每期现货管容 L',55,40,90,'万 MMBtu'),
    range('p','一期现货买价',50,20,80,'美元/MMBtu'),
    range('etaE3','实交量差 η',0,-2,2,'%')
  ],
  initial:800000,
  grid:()=>scaleGrid(NG_LOT,'MMBtu','美元'),
  aux:'一期共同期末库存（MMBtu）',
  intuition:'多拿一手天然气，两期都增加到气量。第一期能否存气、第二期管道能否补足高峰，决定这一手能省下多少现货款。',
  timeline:['月合约关市','一期购售并存气','二期需求揭晓','按情景购售，恢复库存'],
  info:['两期到气、首期需求、价格、管容与注采上限','第二期需求','一期共用库存决策，二期分情景净购'],
  scenarios:'一手及滑块的数量单位为 1 万 MMBtu，图与账单用 MMBtu。第一期需求 50 手，第二期为总需求减 50 手。固定线两期各 50 手，随机线只改变第二期。',
  math:String.raw`以下数量用万 MMBtu，$h=q/10000$。两期各交 $Q_t=(1+\eta)h/2$。$D_1=50$，$D_2=D-50$。$y_t$ 为现货净购，卖出取负。令 $J_c(y)=cy_+-20(-y)_+$。
$$I_t=I_{t-1}+Q_t+y_t-D_t,\qquad I_0=I_2=K/2.$$
$$0\le I_t\le K,\quad |I_t-I_{t-1}|\le R,\quad |y_t|\le L.$$
$$\frac{C(q)}{10000}=50\eta h+\min_{I_1,y_1,y_2(D)}\{J_p(y_1)+2I_1+\mathbb E[J_{80}(y_2(D))]\}.$$
$y_1,I_1$ 对全部分支相同，$y_2$ 可依需求调整。每 MMBtu 计美元。量差仅按 50 调整一次，每步比较相邻两手的最优美元成本。`,
  algorithm:String.raw`设净注入 $t=I_1-K/2$、$x=50-Q_1$，则 $y_1=x+t$，$y_2=x+D-100-t$。联立 $|t|\le\min(R,K/2)$、$|x+t|\le L$ 和 $|x-t|+a\le L$。无共同解就留空。有解时比较可行端点、买卖切换点与内部驻点。三角分布下驻点满足 $60G(100-x+t)=c+2-20$，其中一期边际价 $c$ 取 20 或 $p$。并列取较小库存。`,
  theory:'连续库容和注采约束下满足弱 DMR。可逐节点混合两套可行方案，分叉前的共同决策仍然共同。现货买价不低于卖价，线性约束与凸费用使最优成本凸。',
  shape:'一期期末库存曲线变平时，核对库容、注采或现货边界。过小的管容可能令两端仓位无解。提高实交比例会改变补购点，还会增加线性量差款。',
  random:'二期需求波动同时改变预计现货款和所有分支都可行的库存区间。固定一期策略后才可平均二期账单，逐情景预先选最优库存会低估成本。',
  limits:'Henry Hub 供气商的两期缩略示例。无关联头寸交换，假定月度气量均分、实交比例事先锁定、交割管容已落实，另限现货管容。实际逐日实测和价格联动需更多分支。售气收入与仓位无关，已略去。',
  markers(p) {
    const B=Math.min(p.pipeE3-p.a/2,p.pipeE3-p.a+Math.min(p.K/2,p.rateE3))
    const q=x=>2*(50+x)*NG_LOT/(1+p.etaE3/100)
    return [[q(-B),'管容下界'],[q(0),'平均到气平衡'],[q(B),'管容上界']]
  },
  solve:storage
}

// E4. JM assignment is a counterfactual experiment, not a reconstruction.
const JM_LOT = 60, ZC_BATCH = 20000
const onlyJM = p=>p.modeE4==='allocation'
function coalAssignment(q,p) {
  const limit = p.nearE4*JM_LOT
  const near = p.routeE4==='all' && q>limit ? 0 : Math.min(limit,q)
  const far = q-near
  const x=mean(p,d=>({buy:pos(JM_LOT*d-q),sell:pos(q-JM_LOT*d)}),[q/JM_LOT])
  return {
    parts:{近库运费:5*near, 远库运费:(5+p.extraE4)*far, 补购款:p.b*x.buy, 转售收入:-p.s*x.sell},
    actions:{最优意向:'先近后远', 近库吨数:near, 远库吨数:far, 期望补购吨数:x.buy, 期望转售吨数:x.sell},
    aux:far
  }
}
function thermal(q,p) {
  const unrestricted=p.modeE4==='quality'
  const batches=p.modeE4==='lot'?1:p.batchesE4
  if (!unrestricted && (q%ZC_BATCH!==0 || q<0 || q>batches*ZC_BATCH)) return null
  // Decimal half-up rounding for positive integer P, H. A tonne of baseline
  // demand in the illustrative extension represents 200 t in the ZC panels.
  const factor=p.heatE4/5000
  const adjust=Math.floor((p.p*p.heatE4+25)/50)/100-p.p
  const unit=unrestricted?1:200
  const z=q*factor/unit
  const x=mean(p,d=>({buy:unit*pos(d-z),sell:unit*pos(z-d)}),[z])
  return {
    parts:{接收费用:p.feeE4*q, 质量差额:adjust*q, 补购款:p.b*x.buy, 转售收入:-p.s*x.sell},
    actions:{
      ...(unrestricted?{}:{合规交割批数:q/ZC_BATCH}),
      每吨质量差额:adjust, 折合基准热值吨数:q*factor, 期望补购吨数:x.buy, 期望转售吨数:x.sell
    },
    ...unrestricted?{
      aux:x.buy,
      ...slopes(p,p.s*factor-p.feeE4-adjust,[[factor*(p.b-p.s),z]])
    }:{}
  }
}
const E4 = {
  title:'配库、交割批次与质量',
  params:[
    select('modeE4','交收条件',[
      ['lot','动力煤 · 逐手检查'],['batch','动力煤 · 整批价值'],
      ['quality','热值折算 · 无批量示例'],['allocation','焦煤 · 配库假设']
    ]),
    select('routeE4','超出近库容量后',[
      ['all','全部改配远库'],['extra','仅增量配远库']
    ],onlyJM),
    range('nearE4','近库容量',80,50,130,'手',onlyJM),
    range('extraE4','远库每吨加收',5,0,15,'元/吨',onlyJM),
    range('batchesE4','假定可交割额度',5,1,8,'批',p=>p.modeE4==='batch'),
    range('heatE4','实测热值 H',5000,4800,5290,'千卡/千克',p=>!onlyJM(p),10),
    range('p','交割结算价 P',50,20,80,'元/吨',p=>!onlyJM(p)),
    range('feeE4','接收费用 f',5,0,30,'元/吨',p=>!onlyJM(p)),
    'a','dist'
  ],
  initial:e4({lot:0,batch:20000,quality:100,allocation:4800}),
  grid:p=>p.modeE4==='lot'?{lo:0,hi:ZC_BATCH,step:100,unit:'吨',money:'元'}:
    p.modeE4==='batch'?{lo:0,hi:p.batchesE4*ZC_BATCH,step:ZC_BATCH,unit:'吨',money:'元'}:
    onlyJM(p)?scaleGrid(JM_LOT,'吨'):scaleGrid(1,'示意吨'),
  aux:e4({allocation:'分到远库的数量（吨）',quality:'期望补购量（基准热值吨）',other:''}),
  intuition:e4({
    lot:'动力煤每手 100 吨，交割须凑足 200 手。普通投机仓只有零和一批两个合规终仓，任何合规点再加一手都不能交割。边际图因此留空。',
    batch:'每步增加一整批，新增煤炭先替代补购，再增加余量。这里比较相隔 20,000 吨的成本，只有在额度足够时才有相邻两次增量。',
    quality:'暂时移除批量限制，观察同样吨数能替代多少基准热量。热值上升会更早满足需求，也会改变每吨质量款。',
    allocation:'多接一手可能改变老仓单的去向。对照只给新增量安排远库与全部改派远库，观察一次性增加的运费如何改变下一手的价值。'
  }),
  timeline:p=>onlyJM(p)?['关市，冻结手数','报接货意向','按假设分配仓单','现货补差或转售']:
    ['关市，检查终仓','确定交割价','按实测热值折算','补足或卖出余量'],
  info:p=>onlyJM(p)?['两库费用、容量与假想分配规则','焦化需求','报近库优先或只报远库，按余缺交易']:
    ['交割条件、运费、给定热值与价格情景','基准热值需求','按实物折算后补购或转售'],
  scenarios:e4({
    allocation:'每手 60 吨，需求均值 100 手，半宽按手计。两线采用相同分配假设，仅改变焦化需求。',
    quality:'教学需求均值 100 基准热值吨，半宽按基准热值吨计。该连续延拓无批量约束，不可用来读动力煤逐手价值。',
    other:'两线都固定同一热值和价格。需求均值 20,000 基准热值吨，需求半宽每格为 200 基准热值吨。'
  }),
  math:e4({
    allocation:String.raw`$q$ 是 60 吨的整数倍。近库每吨 5 元，远库加收 $d$。容量 $B$ 以吨计。只报远库时 $n=0$，先近后远时，增量分配取 $n=\min(q,B)$，全量重配取 $n=q\mathbf1_{\{q\le B\}}$。
$$C(q)=\min_{u}\{5q+d(q-n(q,u))\}+\mathbb E[\Phi(D-q)].$$
$n$ 为近库吨数，$u$ 是上述两种意向。补购与转售单价取每吨 80、20 元。`,
    other:String.raw`以吨计仓位，以基准热值吨计需求。给定一组检验与定价情景，$\rho=H/5000$，每吨质量差额 $A=\operatorname{round}(P\rho,2)-P$。已计盯市，后续只计每吨接收费 $f$ 与质量差额。
$$C(q)=(f+A)q+\mathbb E[\Phi(D-\rho q)].$$
缺口按每基准热值吨 80 元补购，余量按 20 元转售。动力煤交割可行域为 $q\in20000\mathbb Z_{\ge0}$ 且不超额度。单独的无批量示例移除该约束，在可微处 $v(q)=\rho[20+60G(\rho q)]-f-A$。`
  }),
  algorithm:e4({
    allocation:'近库不贵于远库，优先填近库弱占优。按选定分配规则逐手重新计算全部仓单运费，再按需求算余缺。切换分配规则可隔离旧仓单改派的影响。',
    lot:'按 100 吨步长检查整批与限额，只对 0 和 20,000 吨算账。两个孤立点之间没有可行的一手差分，切换至整批价值可另算一次增量。',
    batch:'先按 20,000 吨枚举合规终仓，逐点算质量款和期望余缺款。以相邻两批的成本差作为整批价值，除以 20,000 得每吨平均值。',
    quality:'移除整数交割约束。按热值折算物理供应，在折合供应恰等于需求处分段积分。按一个示意吨计算成本差。'
  }),
  theory:e4({
    lot:'动力煤一手 DMR 待核实。所有合规点的下一手都不可行，无法定义一手价值，也没有连续三个合法的一手格点。',
    batch:'若额度允许至少两批且同质同价，整批格点上的弱 DMR 成立。只有零和一批时无法比较两次增量，逐手问题仍无定义。',
    quality:'无批量的假设下，正比例折算和线性质量款保留凸性，示例满足弱 DMR。此结论不能补全不可交割的点。',
    allocation:'仅增量去远库时运费凸，示例满足弱 DMR。全量重配可以出现反例，真实焦煤买方仍待逐仓配对数据核实。'
  }),
  shape:e4({
    lot:'实物合规带来空白。成本仅显示两个独立点，没有连接线，也不把空缺的价值填成零。',
    batch:'一个整批可能同时跨过补购区和转售区。该步的每吨价值是整批平均，无法由它推出某一手的价值。',
    quality:'固定需求时折点在需求除以热值比例处。提高热值将折点左移。只改变交割价会改变质量差额，基准热值下差额始终为零。',
    allocation:'恰好占满近库后再增一手，全量重配会一次支付老仓的额外运费。下一步只需付新增运费，边际可能回升。将远库加收调至零可消除重配影响。'
  }),
  random:e4({
    allocation:'需求移动补购折点，固定的配库容量不随需求平移。余缺款可按需求做卷积，配库突变可能保留。',
    other:'需求变化移动热量供需相等的位置。热值若也随机，会同时改动斜率、质量款及折点，不能只平移同一条曲线。需求波动不改变合规批次。'
  }),
  limits:e4({
    lot:'郑商所动力煤 ZC 2712 普通投机仓示例。交割月单边上限 200 手，当日开仓另有限制。只核对合规终仓，不推断盘中可一次买足，不模拟违约尾仓。',
    batch:'多批只是假设获批足够套保额度的实验。普通投机仓按一批看待。假设同一港口、无溢短、其他指标合格，后续余缺可按给定价格交易。',
    quality:'独立热量示例。借用原文热值区间和质量调整式，忽略交割批量。真实检验和最终定价在关市后完成，此处逐个指定情景。',
    allocation:'焦煤 JM 的两种假设对照。原文允许申报至多两个库点意向，真实分配还涉及平均持仓时间等。没有逐仓数据，不能把示意跳变当作交易所规则。'
  }),
  markers:p=>onlyJM(p)?[[JM_LOT*p.nearE4,'近库上限'],[JM_LOT*p.D,'需求']]:
    p.modeE4==='quality'?[[5000*p.D/p.heatE4,'热量平衡']]:[[ZC_BATCH,'一批']],
  solve:(q,p)=>onlyJM(p)?coalAssignment(q,p):thermal(q,p)
}

export const models={E1,E2,E3,E4}
