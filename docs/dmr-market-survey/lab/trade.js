import { G } from './core.js'

const pos = x => Math.max(0, x)
const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x))
const sum = parts => Object.values(parts).reduce((a, v) => a + v, 0)
const tex = String.raw

// For a symmetric triangle the upper tail integrates to a cubic. Use the
// smaller tail directly so that remote strikes also have exact zero cost.
function shortage({ D, dist, a }, z) {
  if (!a) return pos(D - z)
  if (dist === 'two') return (pos(D - a - z) + pos(D + a - z)) / 2
  return pos(D - z) + pos(a - Math.abs(D - z)) ** 3 / (6 * a * a)
}
const surplus = (p, z) => shortage(p, 2 * p.D - z)

// Continuous q, with an atom at D or one of the endpoints. G uses strict >.
function marginal(p, formula) {
  const mass = z => p.a === 0 ? +(z === p.D)
    : p.dist === 'two' && Math.abs(z - p.D) === p.a ? 0.5 : 0
  const left = formula(z => G(p, z) + mass(z))
  const right = formula(z => G(p, z))
  return Math.abs(left - right) < 1e-10 ? { v: right } : { limits: [left, right] }
}

const bilateral = p => p.otc === 'nbp'
const sellDepth = p => bilateral(p) && p.p - p.otcGap > p.s ? p.sellK : 0
const buyAfter = (p, q, d) => p.p < p.s ? p.K
  : p.p > p.b ? 0 : clamp(d - q, -sellDepth(p), p.K)

function observed(q, p) {
  const { p: price, b, s, K, D, a } = p
  const J = sellDepth(p)
  const y = price < s ? K : price > b ? 0 : shortage(p, q) - shortage(p, q + K)
  const t = surplus(p, q) - surplus(p, q - J)
  const low = price < s ? K : -J
  const high = price > b ? 0 : K
  const parts = {
    '补购支出': price * y,
    '剩余缺额': b * shortage(p, q + high),
    '余量收入': -s * surplus(p, q + low)
  }
  const actions = { '期望补买量': y }
  if (bilateral(p)) {
    parts['场外卖出收入'] = -(price - p.otcGap) * t
    actions['期望场外卖量'] = t
  }
  if (a) {
    actions['需求下界时净买量'] = buyAfter(p, q, D - a)
    actions['需求上界时净买量'] = buyAfter(p, q, D + a)
  } else actions['实际净买量'] = buyAfter(p, q, D)
  const r = clamp(price, s, b)
  const bid = J ? price - p.otcGap : s
  return {
    parts, actions, aux: y - t,
    ...marginal(p, g => s + (bid - s) * g(q - J) + (r - bid) * g(q) + (b - r) * g(q + K))
  }
}

function target(p) {
  const { a, D, b, s, p: price, dist } = p
  if (!a || b === s) return D
  // The whole interval between two atoms minimizes cost at the median.
  const t = clamp((b - price) / (b - s), 0, 1)
  if (dist === 'two') return D + a * Math.sign(t - 0.5)
  return t <= 0.5 ? D - a * (1 - Math.sqrt(2 * t))
    : D + a * (1 - Math.sqrt(2 * (1 - t)))
}

function precommitted(q, p) {
  const { p: price, b, s, K } = p
  const z = target(p)
  const y = price < s ? K : price > b || b === s ? 0 : clamp(z - q, 0, K)
  const J = sellDepth(p), bid = J ? price - p.otcGap : s
  const upper = target({ ...p, p: bid })
  const t = clamp(q - upper, 0, J)
  const parts = {
    '补购支出': price * y,
    '剩余缺额': b * shortage(p, q + y - t),
    '余量收入': -s * surplus(p, q + y - t)
  }
  const actions = { '买入目标仓位': z, '统一补买量': y, '调整后仓位': q + y - t }
  if (bilateral(p)) {
    parts['场外卖出收入'] = -(price - p.otcGap) * t
    actions['统一场外卖量'] = t
    if (J) actions['卖出目标仓位'] = upper
  }
  return {
    parts, actions, aux: y - t,
    ...marginal(p, g => {
      const h = x => s + (b - s) * g(x)
      return clamp(price, h(q + K), h(q)) + clamp(bid, h(q), h(q - J)) - h(q)
    })
  }
}

// With a fair high/low sign and W=|D-D0|, observing a noisy sign changes
// only the mixing weights. This integrates the conditional distribution
// exactly, including an uninformative signal or a two-point demand.
function conditionalVolumes(p, z, highWeight) {
  const { a, dist, D } = p
  const t = z - D
  const avg = dist === 'two' ? a : a / 3
  const call = k => k <= 0 ? avg - k : k >= a ? 0
    : dist === 'two' ? a - k : (a - k) ** 3 / (3 * a * a)
  const highShort = call(t), lowSurplus = call(-t)
  const lowShort = t >= 0 ? 0 : pos(lowSurplus - t - avg)
  const highSurplus = t <= 0 ? 0 : pos(highShort + t - avg)
  return {
    short: highWeight * highShort + (1 - highWeight) * lowShort,
    extra: highWeight * highSurplus + (1 - highWeight) * lowSurplus
  }
}

// In a tie prefer the smallest absolute trade. For a single sign, all
// orders sweep the best quote before the next level. Units of q,n are lots.
function orderBook(q, p, high) {
  const coffee = p.book === 'coffee'
  const lot = coffee ? 100 : 0.025
  const w = high ? p.accuracy / 100 : 1 - p.accuracy / 100
  const reduced = pos(p.K - p.depthLoss)
  const ask = coffee ? 210 - q : high ? reduced : p.K
  const bid = p.resell === 'off' ? 0 : coffee ? q : Math.min(q, high ? p.K : reduced)
  const firstAsk = coffee ? ask : Math.ceil(ask / 2)
  // Split each displayed book before applying the no-short-sale limit.
  const firstBid = coffee ? bid : Math.min(bid, Math.ceil((high ? p.K : reduced) / 2))
  let best
  for (let n = bid ? -bid : 0; n <= ask; n++) {
    const buy = pos(n), sell = pos(-n)
    const { short, extra } = conditionalVolumes(p, q + n, w)
    const parts = {
      '买入首档': lot * (p.p + p.halfSpread) * Math.min(buy, firstAsk),
      '卖出首档': -lot * (p.p - p.halfSpread) * Math.min(sell, firstBid),
      '缺额补购': lot * p.b * short,
      '盈余转售': -lot * p.s * extra
    }
    if (coffee) parts['提货净调整'] = lot * (q + n) * p.carry
    else {
      parts['买入次档'] = lot * (p.p + 3 * p.halfSpread) * pos(buy - firstAsk)
      parts['卖出次档'] = -lot * (p.p - 3 * p.halfSpread) * pos(sell - firstBid)
    }
    const cost = sum(parts)
    if (!best || cost < best.cost - 1e-9 ||
        (Math.abs(cost - best.cost) <= 1e-9 && Math.abs(n) < Math.abs(best.n))) {
      best = { n, parts, cost, bid, ask }
    }
  }
  return best
}

function signalTrade(q, p) {
  if (!Number.isInteger(q) || q < 0 || (p.book === 'coffee' && q > 210)) return null
  const low = orderBook(q, p, false), high = orderBook(q, p, true)
  const parts = {}
  for (const k of Object.keys(low.parts)) parts[k] = (low.parts[k] + high.parts[k]) / 2
  const aux = (low.n + high.n) / 2
  return {
    parts, aux,
    actions: {
      '低信号可调手数': -low.bid + ' 至 ' + low.ask,
      '低信号净买手数': low.n,
      '低信号条件成本': low.cost,
      '高信号可调手数': -high.bid + ' 至 ' + high.ask,
      '高信号净买手数': high.n,
      '高信号条件成本': high.cost,
      '期望净买手数': aux
    }
  }
}

// CERC DSM 8(7), small buyer. Two frequency slices with nonnegative NR.
// Four statistically identical quarter-hours: 4 × 1/4 h = 1 h. A unit
// change in the hourly contract adds 1 MW to every quarter-hour plan.
function settlement(p, z) {
  const N = p.normalRate
  const [r1, r2, c1, c2] = p.hz === '49.99'
    ? [0.91 * N, 0.8 * N, 1.05 * N, 1.5 * N]
    : [0.9 * N, 0.8 * N, N, N]
  const band = Math.min(0.2 * z, 40)
  const debit = c1 * shortage(p, z)
  const credit = -r1 * surplus(p, z)
  const tier = (c2 - c1) * shortage(p, z + band) + (r1 - r2) * surplus(p, z - band)
  return { band, debit, credit, tier, total: debit + credit + tier }
}

function auction(q, p) {
  if (!Number.isInteger(q) || q <= 0 || q >= 400) return null
  const prob = p.fill / 100
  const miss = settlement(p, q)
  let best = miss.total, y = 0, win = miss
  // The offer is shared across win and miss outcomes. Never replace the
  // two ex-post plans by the expected plan when computing the tier charges.
  for (let k = 1; k <= p.K && q + k < 400; k++) {
    const plan = settlement(p, q + k)
    const cost = (1 - prob) * miss.total + prob * (p.p * k + plan.total)
    if (cost < best - 1e-9) {
      best = cost
      y = k
      win = plan
    }
  }
  const filled = prob * y
  const parts = {
    '实时购电': p.p * filled,
    '全成多取基价': prob * win.debit,
    '全成少取收入': prob * win.credit,
    '全成越档调整': prob * win.tier,
    '落标多取基价': (1 - prob) * miss.debit,
    '落标少取收入': (1 - prob) * miss.credit,
    '落标越档调整': (1 - prob) * miss.tier
  }
  return {
    parts, aux: filled,
    actions: {
      '各段申报 MW': y,
      '期望成交 MWh': filled,
      '全成计划 MW': q + y,
      '全成档宽 MW': win.band,
      '落标计划 MW': q,
      '落标档宽 MW': miss.band,
      '用平均成交量会少算': pos(best - p.p * filled - settlement(p, q + filled).total)
    }
  }
}

const bothParams = [
  { key: 'otc', label: '调整方式', value: 'buy', options: [['buy', '只补买'], ['nbp', 'NBP 双向场外']] },
  'a', 'dist', 'K', 'p',
  { key: 'sellK', label: '可卖深度 J', min: 0, max: 40, step: 1, value: 15, unit: '千 therm', show: bilateral },
  { key: 'otcGap', label: '场外价差', min: 0, max: 35, step: 1, value: 10, unit: '英镑/千 therm', show: bilateral }
]
const otcGrid = p => bilateral(p) ? { unit: '千 therm', money: '英镑' } : {}
const otcText = tex`英国 NBP 教学例。以千 therm 和英镑计，图中一步为原合约一手。后市场外净买量 $y\in[-J,K]$ 可连续调整，卖出取负。场外买价为 $p$，卖价 $r$ 等于买价减去场外价差。余缺按 $\Phi(x)=b x_+-s(-x)_+$ 结清，$s\le p\le b$。
$ L(q,y,D)=p y_+-r(-y)_++\Phi(D-q-y). $`
const otcLimits = '沿用 NBP 供气商的双向修正与气日余缺结算。固定示例报价、两侧深度与计量分布，省略不随合同头寸变化的费用及收入。场内最小委托四手，不套用到后续场外修正。'
const bothInfo = ['需求分布、补买价和容量、余缺两价', '最终需求', '在所选方向调整一次，连续数量不超过各侧容量']
const settlementText = tex`始末均按教学单位，单价为元／单位。$s\le p\le b$，只补买不卖出，余缺按 $\Phi(x)=b x_+-s(-x)_+$ 结清。记 $G(z)=\Pr(D>z\mid\mathcal F_T)$。`
const bounds = '教学对照。补买价与深度固定，假定所报量都能买到。英国天然气场外还可以卖出，德国天然气另计累计超限费，两者的完整账单见市场原文。'
const obsParams = p => p.K ? [[p.D - p.K, '用满容量'], [p.D, '无缺口']] : [[p.D, '无缺口']]
const preParams = p => p.K ? [[target(p) - p.K, '目标减容量'], [target(p), '目标']] : [[target(p), '目标']]

const bookChoice = {
  key: 'book', label: '调仓示例', value: 'plain',
  options: [['plain', '荷兰 · 两档'], ['coffee', '巴西 · 单档']]
}
const isPower = p => p.book !== 'coffee'
const tradeDirection = {
  key: 'resell', label: '能否卖出', value: 'on',
  options: [['on', '买卖双向'], ['off', '仅补买']]
}
const coffeeGrid = p => ({ unit: '手', money: isPower(p) ? '欧元' : '美元' })

export const models = {
  D1: {
    title: '需求已揭晓后补买',
    intuition: '先知道缺多少，再用便宜的后市电量或气量补缺。多买一手，先节省高价缺额款，再挤出补买量，最后只能增加余量收入。',
    timeline: ['关市锁定仓位', '得知最终需求', '按实际余缺调仓', '结清剩余缺额或盈余'],
    info: bothInfo,
    math: p => bilateral(p) ? otcText + tex`
$ C_{\rm obs}(q)=\mathbb E_T\left[\min_{-J\le y\le K}L(q,y,D)\right]. $
当 $r>s$ 时，$y^*=\min(K,(D-q)_+)-\min(J,(q-D)_+)$。若 $r\le s$，可直接保留盈余到日终，取卖量为零。` : settlementText + tex`
$$ C_{\rm obs}(q)=\mathbb E_T\!\left[\min_{0\le y\le K}\{p y+\Phi(D-q-y)\}\right]. $$
每个需求情景分别选择 $y^*=\min(K,(D-q)_+)$。令 $L(z)=\mathbb E_T[(D-z)_+]$，期望补买量为 $L(q)-L(q+K)$。
$$ C_{\rm obs}(q)=p[L(q)-L(q+K)]+b L(q+K)-s\mathbb E_T[(q-D)_+]. $$
在可导处，连续边际为
$$ v_{\rm obs}(q)=s+(p-s)G(q)+(b-p)G(q+K). $$`,
    algorithm: tex`按每个需求情景求最优买卖量再平均。对称三角需求下用 $\mathbb E[(D-z)_+]=(D_0-z)_+ +(a-|z-D_0|)_+^3/(6a^2)$ 精确积分，余量由对称性得到。两点各算一次，零宽度直接代入。`,
    theory: '理论上满足 DMR。每个情景的边际由缺额价降到补买价，允许双向时还可降到场外卖价，最终降到余量售价。按相同概率取期望后仍非增。',
    shape: p => bilateral(p) ? tex`固定需求下，场外买入容量用尽点在 $D-K$，余量从 $D$ 开始出现。若场外卖价高于日终余量价，再多一段卖出平台，直到 $D+J$。` : tex`固定需求下两处折点在 $D-K$ 与 $D$。扩大容量只把前一处向左推。默认三角需求下，$q=80$ 时有一半情景用满容量，连续边际为 65 元／单位。`,
    random: '需求变化让整条固定情景曲线水平平移。按需求分布对它做卷积可平滑折点，两点需求仍有台阶。相同机会下先获知需求能降低或维持成本，两条边际没有固定高低顺序。',
    limits: p => bilateral(p) ? otcLimits + ' 已知实际需求是信息对照，原文按计量尚未揭晓处理。' : bounds,
    params: bothParams, grid: otcGrid, solve: observed,
    markers: p => [...obsParams(p), ...(sellDepth(p) ? [[p.D + p.sellK, '卖量用尽']] : [])],
    aux: '期望净买量（横轴单位）', initial: 80
  },
  D2: {
    title: '需求未揭晓时补买',
    intuition: '所有需求情景共用一次补买决策。在能补到目标仓位的区间，关市时多一手就少补一手，节省额始终等于一手补买款。',
    timeline: ['关市锁定仓位', '凭分布确定调仓量', '需求揭晓', '按实际余缺结清'],
    info: bothInfo,
    math: p => bilateral(p) ? otcText + tex`
$ C_{\rm pre}(q)=\min_{-J\le y\le K}\mathbb E_T[L(q,y,D)]. $
令 $z(c)$ 为需求的 $(b-c)/(b-s)$ 分位数。若 $s<r\le p\le b$，
$y^*=\min(K,(z(p)-q)_+)-\min(J,(q-z(r))_+).$
卖价 $r\le s$ 时，可放弃场外卖出。所有需求情景共用同一净交易量。` : settlementText + tex`
$$ C_{\rm pre}(q)=\min_{0\le y\le K}\{p y+\mathbb E_T[\Phi(D-q-y)]\}. $$
令 $H(z)=s+(b-s)G(z)$。当 $b>s$ 时，选需求的 $(b-p)/(b-s)$ 分位数 $z^*$，再把目标限制在可补区间。
$$ y^*=\min\{K,(z^*-q)_+\},\quad v_{\rm pre}(q)=\max\{H(q+K),\min(p,H(q))\}. $$
边际公式适用于可导处。与需求揭晓后补买相比，先选同一数量约束更强，故 $C_{\rm obs}\le C_{\rm pre}$。`,
    algorithm: '按分布求分位数，再用同一个最优净买量算所有情景的缺额与盈余。两点需求在中位数不唯一时取两点中间值。三种价格相同则选零补买。',
    theory: '理论上满足 DMR。期望余缺成本与线性补买款之和对仓位、补买量联合凸，在线性约束下最小化后仍凸。',
    shape: p => bilateral(p) ? tex`买入目标以下可见补买价平台。若 $r>s$，卖出目标以上可见卖价平台，长度由可卖深度决定。两目标之间可以不交易。两侧深度都为零时仅剩双价结算。` : tex`默认 $z^*=100$，$K=20$。从 80 到 100 每多一手恰好少补一手，边际平台为 50 元／单位。再向左容量已满，向右无须补买。容量调到零，两种时序都退化为双价结算。`,
    random: '先取期望再优化，需求波动能改变目标分位数。对称需求取中位数时目标不动，平台两侧可变平滑。不能直接对先知道需求时的最优成本做平均。',
    limits: p => bilateral(p) ? otcLimits : bounds,
    params: bothParams, grid: otcGrid, solve: precommitted,
    markers: p => [...preParams(p), ...(sellDepth(p) ? [[target({ ...p, p: p.p - p.otcGap }) + p.sellK, '卖量用尽']] : [])],
    aux: '事前净买量（横轴单位）', initial: 80
  },
  D3: {
    title: '部分信号与整手订单簿调仓',
    intuition: '看到一条需求信号和可成交的买卖盘后，再按整手调整。多一手可能少吃一档卖盘，或让买方多卖一手。即使看见报价，需求仍可能未知。',
    timeline: ['关市锁定手数', '观察高低信号和盘口', '整手调仓一次', '按实需补缺或出售盈余'],
    info: ['信号精度、需求分布和计价单位', '需求、信号及对应的可成交盘口', '每个信号分别决定净买手数，卖出为负'],
    math: p => (isPower(p)
      ? tex`按荷兰交割后调仓举例。仓位和需求记手数，$\delta=1$ 手，$\ell=0.025$ MWh／手，单价用欧元／MWh，$g=0$。`
      : tex`按巴西咖啡交货通知前调仓举例。仓位和需求记手数，$\delta=1$ 手，$\ell=100$ 袋／手，单价用美元／袋。$g$ 为每袋提运费和交货调整净额。`) + tex`
令 $x=q+n$，$K_S(n)$ 为按各档价格乘实际数量后的净支出。$I(S)$ 是含零的可成交整数区间，限制 $x\ge0$。卖出记负，禁止卖出时再限 $n\ge0$。
$$ C(q)=\mathbb E_S\!\min_{n\in I(S)}\left\{K_S(n)+\ell\left[g x+\mathbb E[\Phi(D-x)\mid S]\right]\right\}. $$
高、低信号各占一半。给定高信号，需求在上半区的概率等于准确率，低信号下相反。每半区内部保留原分布，需求固定时两个信号都对应同一个需求值。`,
    algorithm: p => (isPower(p)
      ? tex`低信号可买 $K$ 手，可卖 $(K-L)_+$ 手，高信号两侧互换，$L$ 为薄侧减少量。每侧前一半手数向上取整。买入两档单价为 $p+d,p+3d$，卖出为 $p-d,p-3d$。`
      : tex`假设可在 0 至 210 手内任意调仓，买入和卖出价分别为 $p+d,p-d$。所有批次同质，单位提货调整相同。`) +
      ' 分别枚举每个信号下的整手交易，按条件需求算余缺，若并列优先少动仓。两个条件最低成本各乘一半，第三图为期望净买手数。',
    theory: '理论上满足 DMR。每个信号下，按档成交和终仓履约的逐手增量成本各自非减。合并两列增量取较低者，最优成本仍离散凸。再对信号求期望保序。',
    shape: '买入用尽首档后，另一手替代的是更贵的次档交易。反向卖出时可见对应的买盘价。价差和整手限制可保留平台。图上标的是需求中心，实际切换点由条件余缺价值与各档价格共同决定。',
    random: '准确率为 50% 时信号不提供需求信息。调高准确率会改变两种条件下的调仓手数。深度变化移动订单用尽的位置。先按信号优化，不能逐个真实需求挑选事后最优交易。',
    limits: p => isPower(p)
      ? '荷兰售电商的教学盘口。交割后只交易一次。原文两份文件对次日截止时间有差异，此处只采用交易顺序。'
      : '巴西 ICF 烘焙厂在分货前做最后一次调仓的假设仿真。取固定汇率与同质同库，略去利息和税差。仓位上限与报价均为教学数值。',
    scenarios: '固定线只固定需求，仍按两个盘口计算。随机线在观察信号后用条件分布定量。',
    params: [
      bookChoice, 'a', 'dist',
      { key: 'accuracy', label: '信号准确率', min: 50, max: 100, step: 5, value: 80, unit: '%' },
      { key: 'K', label: '厚侧深度 K', min: 0, max: 40, step: 1, value: 20, unit: '手', show: isPower },
      { key: 'depthLoss', label: '薄侧减少 L', min: 0, max: 40, step: 1, value: 6, unit: '手', show: isPower },
      { key: 'p', label: '盘口中间价 p', min: 20, max: 80, step: 1, value: 50 },
      { key: 'halfSpread', label: '首档半价差 d', min: 0, max: 20, step: 1, value: 5 },
      { key: 'carry', label: '提货净调整 g', min: -15, max: 15, step: 1, value: 0, unit: '美元/袋', show: p => !isPower(p) },
      tradeDirection
    ],
    grid: coffeeGrid, solve: signalTrade, markers: p => [[p.D, '需求中心']],
    aux: '期望净买量（手）', initial: 100
  },
  D4: {
    title: '实时拍卖与未成交风险',
    intuition: '先申报，后知道能否买到。只有实际成交才增加计划并改变偏差档宽。把成交量换成均值，会漏掉跨档或跨过零偏差的成本。',
    timeline: ['日内连续交易关市', '按已知分布申报实时购电', '全成或未成，更新计划', '按实取与实际计划分档结算'],
    info: ['申报上限、全成概率、示例费率与含费购价', '成交结果和实取量', '申报非负整数 MW，不允许反向卖出'],
    math: tex`印度区域小买方。小时仓位 $q$ 用 MWh，四个 15 分钟段的实取 $D$ 与计划 $z$ 用 MW。每段申报 $y\in\{0,\dots,K\}$ MW，全成指示 $A\in\{0,1\}$，$z=q/(1\,\mathrm h)+Ay$ 且 $0<z<400$。
$$ C(q)=\sum_{j=1}^{4}\tfrac14\min_{y_j}\mathbb E\!\left[p A_j y_j+\Phi(D_j-z_j,z_j)\right]. $$
设 $u=D-z$，首档宽度 $B=\min(0.2z,40)$。多取按 $c$ 付，少取按 $r$ 收，超档部分调整价差。
$$\begin{aligned}
\Phi(u,z)={}&c_1u_+-r_1(-u)_+\\
&+(c_2-c_1)(u-B)_++(r_1-r_2)(-u-B)_+.
\end{aligned}$$
以卢比／MWh 计。按原文偏差规则第 8(7) 条，$(r_1,r_2,c_1,c_2)$ 在 50 Hz 取 $(0.9,0.8,1,1)N$，49.99 Hz 取 $(0.91,0.8,1.05,1.5)N$。`,
    algorithm: '假设四段同分布，申报时没有新增需求信息。对每个整数申报量分别算全成、落标两套计划及账单，按成交概率加权再找最低值。四段各乘 0.25 小时合计，等价于一个代表段乘一小时。账单中的两组分项已经加权。',
    theory: '原文假设下满足 DMR。档宽是计划的凹函数，越档系数非负，因此偏差净成本对计划凸。落标成本只看初仓，全成分支在对齐的整数网格上优化，非减的增量成本合并后仍有序。',
    shape: tex`以固定需求 100 为例，计划为 100 时余缺换向。比例档宽下，计划低于 $100/1.2$ 才会多取越档，高于 $100/0.8$ 才会少取越档。图标按落标计划定位，全成时要把成交量算入计划。50 Hz 下多取跨档不加价。`,
    random: '落标分支的折点留在原位，全成分支的折点跟着实际调仓移动。只改独立的全成概率，会改变两条曲线的权重。只要概率正，且无申报费，最优申报量不随该概率改变。需求连续时偏差折点可以分散。',
    limits: '假设仿真。仅取计划小于 400 MW 的普通区域买方，网损系数取一，申报步长 1 MW。含费购价和基准价独立设定为教学输入。成交事件与需求独立。部分成交、网格错位及其他主体须另验。',
    scenarios: '固定线只固定实取量，两条线都保留所选的落标风险。将全成概率调为 0% 即无后续交易。',
    params: [
      'a', 'dist', 'K', 'p',
      { key: 'fill', label: '全成概率', min: 0, max: 100, step: 5, value: 65, unit: '%' },
      { key: 'normalRate', label: '偏差基准价 N', min: 0, max: 100, step: 1, value: 50, unit: '卢比/MWh' },
      { key: 'hz', label: '频率取值', value: '49.99', options: [['49.99', '49.99 Hz'], ['50.00', '50.00 Hz']] }
    ],
    grid: () => ({ unit: 'MWh', money: '卢比' }),
    solve: auction, markers: p => [
      ...(p.hz === '49.99' ? [[p.D / 1.2, '多取越档']] : []),
      [p.D, '余缺换向'], [p.D / 0.8, '少取越档']
    ],
    aux: '期望成交量（MWh）', initial: 85
  }
}
