"use strict";
const $ = id => document.getElementById(id);
const {start, runs} = JSON.parse($("data").textContent);
const names = ["Binance", "Bybit"], colors = ["#245ad7", "#c0610d"];
const books = names.map(name => runs[name]);
const last = books[0].curve.length - 1;
const canvas = $("graph"), ctx = canvas.getContext("2d");
const data = names.map(() => ({}));
const size = 8;
let cursor = last, page = 0, grossOnly = false, drawdown = false;
let fee = 5, slippage = 1, frame = 0, hover = null, geometry, visible = [];
const ts = i => start + i * 60000;
const idx = ms => (ms - start) / 60000;
const price = n => n.toLocaleString("en-US", {minimumFractionDigits: 1, maximumFractionDigits: 3});
function stamp(ms) {
  const d = new Date(ms);
  return d.getUTCDate() + " Nov " + d.toISOString().slice(11, 16);
}
const fmt = (n, precision = 2) => (Math.abs(n) < .5 * 10**(-precision) ? "" : n > 0 ? "+" : "−")
  + Math.abs(n).toFixed(precision) + "R";
const sign = n => Math.abs(n) < .005 ? "" : n > 0 ? "gain" : "loss";
const label = i => '<span class="venue ' + (i ? "by" : "bin") + '">' + names[i] + '</span>';
const position = s => ["Short","Flat","Long"][s+1];
const icon = name => '<svg aria-hidden="true"><use href="#' + name + '"/></svg>';
// Fees give the notional in R of one basis point. The extra stop cost stays fixed.
function costs(baseFee, baseSlip, funding) {
  const perBp = baseFee / 5;
  const commission = perBp * fee, slip = Math.max(0, baseSlip + perBp * (slippage - 1));
  return {commission, slip, total:commission + slip + funding};
}
const netTrade = t => t.gross - costs(t.fees, t.slip, t.funding).total;
const active = d => drawdown ? (grossOnly ? d.gdd : d.ndd) : (grossOnly ? d.gross : d.net);
function compute() {
  fee = +$("fee").value;
  slippage = +$("slip").value;
  $("fo").textContent = fee.toFixed(1) + " bps";
  $("so").textContent = slippage.toFixed(1) + " bps";
  $("resetCosts").disabled = fee === 5 && slippage === 1;
  for (const id of ["fee","slip"]) progress($(id));
  books.forEach((book, v) => {
    let high = 0, gHigh = 0, worst = 0;
    data[v] = book.curve.map(([gross, baseFee, baseSlip, funding, side, signal]) => {
      const {commission,slip,total} = costs(baseFee, baseSlip, funding);
      const net = gross - total;
      high = Math.max(high, net);
      gHigh = Math.max(gHigh, gross);
      worst = Math.max(worst, high - net);
      return {net, gross, commission, slip, funding, side, signal,
              budget: baseFee ? 5 * (gross - funding) / baseFee : null, ndd: net - high, gdd: gross - gHigh, worst};
    });
  });
}
function progress(el) {
  el.style.setProperty("--progress", 100 * el.value / el.max + "%");
}
function recalc() {
  const values = data.map(d => d[cursor]);
  for (const i of [0,1]) $(i ? "byP" : "binP").textContent = fmt(active(values[i]));
  $("units").textContent = (grossOnly ? "Gross" : "Net") + (drawdown ? " drawdown" : " return") + " in R";
  const rows = [
    ["Gross P&L", d => fmt(d.gross), d => sign(d.gross)],
    ["Fees", d => fmt(-d.commission)],
    ["Slippage", d => fmt(-d.slip)],
    ["Funding", d => fmt(-d.funding, 3)],
    ["Net P&L", d => fmt(d.net), d => sign(d.net)],
    ["Max net drawdown", d => d.worst.toFixed(2) + "R"],
    ["Closed trades", (_, i) => books[i].trades.filter(t => t.end <= ts(cursor)).length],
    ["Position", d => position(d.side)],
    ["Break-even / fill", d => d.budget === null ? "—" : d.budget.toFixed(2) + " bps"]
  ];
  $("metrics").innerHTML = rows.map(([name,render,cls],i) =>
    '<tr class="' + (i === 4 ? "net" : "") + '"><td>' + name + '</td>' +
      values.map((v,j) => '<td class="' + (cls ? cls(v) : "") + '">' + render(v,j) + '</td>').join("") + '</tr>'
  ).join("");
  $("clock").textContent = stamp(ts(cursor)) + " UTC";
  $("scrub").value = cursor;
  $("scrub").setAttribute("aria-valuetext", $("clock").textContent);
  $("end").disabled = cursor === last;
  progress($("scrub"));
}
function draw() {
  const {width:w, height:h} = canvas.getBoundingClientRect();
  if (!w || !h) return;
  const scale = window.devicePixelRatio || 1, small = w < 520;
  if (canvas.width !== Math.round(w * scale) || canvas.height !== Math.round(h * scale)) {
    canvas.width = Math.round(w * scale);
    canvas.height = Math.round(h * scale);
  }
  ctx.setTransform(scale,0,0,scale,0,0);
  ctx.clearRect(0,0,w,h);
  const x0 = small ? 44 : 52, x1 = w - 9, y0 = 14, y1 = h - 69;
  const x = i => x0 + i / last * (x1 - x0);
  geometry = {x0,x1};
  let min = 0, max = 0;
  for (const arr of data) for (let i=0; i<=cursor; i++) {
    const n = active(arr[i]);
    min = Math.min(min,n);
    max = Math.max(max,n);
  }
  if (max - min < 2) { min = Math.min(-1,min); max = Math.max(1,max); }
  const gap = [0.5,1,2,3,4,5,6,8,10,15,20].find(n => n >= (max-min)/(small?5:6)) || 25;
  min = Math.floor(min/gap)*gap;
  max = Math.ceil(max/gap)*gap;
  const y = n => y0 + (max-n)/(max-min)*(y1-y0);
  function stroke(xa,ya,xb,yb,color,dashed=false) {
    ctx.beginPath(); ctx.strokeStyle=color; ctx.lineWidth=1;
    ctx.setLineDash(dashed ? [3,4] : []); ctx.moveTo(xa,ya); ctx.lineTo(xb,yb); ctx.stroke(); ctx.setLineDash([]);
  }
  ctx.font = (small ? 10 : 11) + "px -apple-system, BlinkMacSystemFont, Arial, sans-serif";
  ctx.textBaseline = "middle"; ctx.textAlign = "right";
  for (let n=min; n<=max; n+=gap) {
    const ty = Math.round(y(n))+.5;
    stroke(x0,ty,x1,ty,n===0 ? "#9aaac1" : "#e4e9f1",n===0);
    ctx.fillStyle = "#52677e";
    ctx.fillText((n<0 ? "−" : "") + Math.abs(n) + "R",x0-10,ty);
  }
  for(let day=0; day<7; day++){
    const tx = x(day*1440);
    if(day) stroke(tx,y0,tx,y1,"#eef1f7",true);
    ctx.textAlign = "center"; ctx.fillStyle = "#52677e";
    ctx.fillText((day+2) + (small && day ? "" : " Nov"), x(day*1440+720), y1+18);
  }
  for (const v of [1,0]) {
    const arr = data[v];
    const py = i => y(active(arr[i]));
    ctx.beginPath(); ctx.moveTo(x0,py(0));
    // Preserve each pixel column's extrema and their temporal order.
    const step = Math.max(1,Math.floor(last/(x1-x0)));
    for(let i=1;i<=cursor;i+=step) {
      let lo=i,hi=i, end=Math.min(i+step-1,cursor);
      for(let j=i+1;j<=end;j++) {
        if(active(arr[j]) < active(arr[lo])) lo=j;
        if(active(arr[j]) > active(arr[hi])) hi=j;
      }
      for(const j of [Math.min(lo,hi),Math.max(lo,hi),end]) ctx.lineTo(x(j),py(j));
    }
    ctx.lineJoin="round"; ctx.lineCap="round"; ctx.strokeStyle=colors[v];
    ctx.lineWidth=small?1.35:1.75; ctx.stroke();
    ctx.beginPath();ctx.arc(x(cursor),py(cursor),4.4,0,2*Math.PI);
    ctx.fillStyle=colors[v];ctx.fill();ctx.strokeStyle="white";ctx.lineWidth=1.5;ctx.stroke();
    const ty=h-29+v*17;
    ctx.textAlign="right";ctx.fillStyle="#51647b";ctx.fillText(names[v],x0-7,ty+5);
    ctx.fillStyle="#e9eef5";ctx.fillRect(x0,ty,x1-x0,10);
    for(let i=0;i<=cursor;) {
      const side=arr[i].side;
      let j=i+1;
      while(j<=cursor && arr[j].side===side) j++;
      if(side){
        ctx.fillStyle=side>0 ? "#36a78f":"#e67c76";
        ctx.fillRect(x(i),ty,Math.max(1,x(j)-x(i)),10);
      }
      i=j;
    }
  }
  if(cursor<last) stroke(x(cursor),y0,x(cursor),h-1,"#7187a6",true);
  const tip=$("tip");
  tip.hidden=hover===null || hover>cursor;
  if(!tip.hidden){
    const t=hover, tx=x(t);
    stroke(tx,y0,tx,h-1,"#40516c",true);
    tip.innerHTML="<b>"+stamp(ts(t))+" UTC</b>"+data.map((arr,v)=>{
      const d=arr[t];
      ctx.beginPath();ctx.arc(tx,y(active(d)),3.6,0,Math.PI*2);ctx.fillStyle=colors[v];ctx.fill();
      return "<div>"+label(v)+" · "+position(d.side)+"<strong>"+fmt(active(d))+"</strong></div>"+
        (d.signal ? "<div>Queued · "+(d.side ? "Exit" : position(d.signal))+" at next open</div>" : "");
    }).join("");
    tip.style.left = Math.max(0,Math.min(w-210,tx+224<w ? tx+12 : tx-222))+"px";
    tip.style.top = (y(active(data[0][t])) < (y0+y1)/2 ? y1-148 : y0+1)+"px";
  }
}
function minute(e){
  const px=e.clientX-canvas.getBoundingClientRect().left;
  return Math.min(last,Math.max(0,Math.round((px-geometry.x0)*last/(geometry.x1-geometry.x0))));
}
canvas.onpointermove = e => { if (!frame && e.pointerType!=="touch") { hover=minute(e); draw(); } };
canvas.onpointerleave = () => {hover=null;draw();};
canvas.onclick = e => {pause(); seek(minute(e));};
const all = books.flatMap((book,v)=>book.trades.map(t=>({...t,v}))).sort((a,b)=>b.end-a.end || a.v-b.v);
function ledger(){
  visible=all.filter(t=>t.end<=ts(cursor) && (!$("filter").value || names[t.v]===$("filter").value));
  const n=visible.length;
  page=Math.min(page,Math.max(0,Math.ceil(n/size)-1));
  const offset=page*size;
  $("counts").textContent=n ? (offset+1)+"–"+Math.min(n,offset+size)+" of "+n : "0 closed trades";
  $("prev").disabled=!page;$("next").disabled=offset+size>=n;$("export").disabled=!n;
  $("trades").innerHTML=visible.slice(offset,offset+size).map((t,j)=>{
    const net=netTrade(t);
    return '<tr data-index="'+(offset+j)+'"><td>'+label(t.v)+'</td><td><span class="tag '+(t.side<0?"short":"")+'">'+
      position(t.side)+'</span></td><td>'+stamp(t.start)+'</td><td>'+price(t.entry)+'</td><td>'+price(t.exit)+
      '</td><td>'+t.reason+'</td><td>'+fmt(t.gross)+'</td><td class="'+sign(net)+'">'+fmt(net)+
      '</td><td><button class="icon" aria-label="Inspect '+names[t.v]+' trade at '+stamp(t.start)+'">'+icon("more")+'</button></td></tr>';
  }).join("") || '<tr><td colspan="9">No trades closed by this minute.</td></tr>';
}
function seek(i){
  cursor=i; hover=null; page=0;
  recalc();draw();ledger();
}
function pause(){
  cancelAnimationFrame(frame);frame=0;
  $("start").innerHTML=icon("play")+(cursor===last?"Replay":"Play");
}
$("start").onclick=()=>{
  if(frame){pause();return;}
  if(cursor===last) seek(0);
  $("start").innerHTML=icon("pause")+"Pause";
  let before=performance.now(),t=cursor;
  function play(now){
    t+=Math.max(0,Math.min(now-before,300))*0.06*(+$("speed").value);
    before=now;
    const i=Math.min(last,Math.floor(t));
    if(i!==cursor) seek(i);
    if(cursor===last) pause();else frame=requestAnimationFrame(play);
  }
  frame=requestAnimationFrame(play);
};
$("scrub").max=last;
$("scrub").oninput=()=>{seek(+$("scrub").value);pause();};
$("end").onclick=()=>{seek(last);pause();};
$("prev").onclick=()=>{pause();page--;ledger();};
$("next").onclick=()=>{pause();page++;ledger();};
$("filter").onchange=()=>{page=0;ledger();};
function chartMode(id){
  if(id==="dd" || id==="pnl") drawdown=id==="dd";
  if(id==="net" || id==="gross") grossOnly=id==="gross";
  const states={dd:drawdown,pnl:!drawdown,net:!grossOnly,gross:grossOnly};
  for(const key in states) $(key).setAttribute("aria-pressed",states[key]);
  hover=null;recalc();draw();
}
for(const id of ["dd","pnl","net","gross"]) $(id).onclick=()=>chartMode(id);
function updateCosts(){
  compute();chartMode("net");ledger();
}
$("fee").oninput=$("slip").oninput=updateCosts;
$("resetCosts").onclick=()=>{$("fee").value=5;$("slip").value=1;updateCosts();};
$("export").onclick=()=>{
  const header="venue,side,signal_bar_utc,entry_bar_utc,exit_bar_utc,qty_btc,entry,stop,exit,reason,gross_R,fee_bp,slippage_bp,fee_R,slippage_R,funding_cost_R,net_R";
  const rows=visible.map(t=>{
    const c=costs(t.fees,t.slip,t.funding);
    return [names[t.v],position(t.side),...[t.signal,t.start,t.end].map(m=>new Date(m).toISOString()),
            t.qty,t.entry,t.stop,t.exit,t.reason,t.gross,fee,slippage,c.commission,c.slip,t.funding,netTrade(t)].join(",");
  });
  const a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob([[header,...rows].join("\r\n")+"\r\n"],{type:"text/csv"}));
  a.download="paper-"+($("filter").value||"trades")+"-"+cursor+".csv";
  a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000);
};
function modal(title,html){
  pause();$("modalTitle").textContent=title;$("content").innerHTML=html;$("info").showModal();$("info").scrollTop=0;
}
$("dismiss").onclick=()=>$("info").close();
$("info").onclick=e=>{if(e.target!==$("info")) return;
  const box=$("info").getBoundingClientRect();
  if(e.clientX<box.left||e.clientX>box.right||e.clientY<box.top||e.clientY>box.bottom) $("info").close();
};
function jumpTo(ms){
  $("info").close();
  seek(idx(ms)); pause();
  document.querySelector(".plot").scrollIntoView();
  $("start").focus({preventScroll:true});
}
$("compare").onclick=()=>{
  const [a,b]=books.map(book=>book.sample);
  const trade=books[0].trades.find(t=>t.signal===a.signal);
  const delta=s=>(s.close>s.prior_high?"+":"−")+price(Math.abs(s.close-s.prior_high));
  const rows=[
    ["Prior 120m high",price(a.prior_high),price(b.prior_high)],
    ["Close",price(a.close),price(b.close)],
    ["Difference",delta(a),delta(b)],
    ["Next open","Long","Flat"],
    ["Trade P&L",fmt(netTrade(trade)),"No trade"]
  ];
  modal("Why signals differ",
    "<h3>"+stamp(a.signal)+" UTC</h3>"+
    "<p>Both books were flat. Only Binance closed above its own two-hour high. Prices are in USDT.</p>"+
    "<table><tr><th></th><th>"+label(0)+"</th><th>"+label(1)+"</th></tr>"+
    rows.map(row=>"<tr><td>"+row.join("</td><td>")+"</td></tr>").join("")+"</table>"+
    "<p>Binance entered at "+price(trade.entry)+" at "+stamp(trade.start).slice(-5)+
    " and hit its stop at "+stamp(trade.end).slice(-5)+". Bybit stayed flat throughout.</p>"+
    "<p>Would you require both venues to confirm the breakout before entering?</p>"+
    '<div class="moments"><button id="atSignal">View signal</button><button id="atEntry">View entry</button><button id="atExit">View stop</button></div>');
  $("atSignal").onclick=()=>jumpTo(trade.signal);
  $("atEntry").onclick=()=>jumpTo(trade.start);
  $("atExit").onclick=()=>jumpTo(trade.end);
};
$("trades").onclick=e=>{
  const tr=e.target.closest("[data-index]");if(!tr)return;
  const t=visible[+tr.dataset.index], c=costs(t.fees,t.slip,t.funding);
  const rows=[["Signal bar",stamp(t.signal)],["Entry",stamp(t.start)+" · "+price(t.entry)],
    ["Quantity",t.qty.toFixed(8)+" BTC"],["Stop level",price(t.stop)],
    [t.reason+" exit",stamp(t.end)+" · "+price(t.exit)],["Gross P&L",fmt(t.gross,4)],
    ["Fees",fmt(-c.commission,4)],["Slippage",fmt(-c.slip,4)],["Funding",fmt(-t.funding,4)],
    ["Net P&L",fmt(netTrade(t),4)]];
  modal(names[t.v]+" · "+position(t.side)+" BTC/USDT",
    "<table>"+rows.map(([k,v])=>"<tr><td>"+k+"</td><td>"+v+"</td></tr>").join("")+
    "</table><p>Times identify UTC minute bars. Fill prices are in USDT before costs.</p>"+
    '<button class="primary" id="jump">Jump to entry</button>');
  $("jump").onclick=()=>jumpTo(t.start);
};
$("sources").onclick=()=>modal("Data & rules",
  '<h3>Two separate paper books</h3><p>One week of BTC/USDT linear perpetuals, 2–8 November 2026 UTC. Each exchange runs the same rule with its own prices and funding. Returns are never added together.</p>'+
  '<h3>What triggers a trade?</h3><p>A close above the high of the prior 120 minutes or below their low queues a long or short at the next open. An opposite 60-minute breakout exits at the following open. Only one position can be open per venue.</p>'+
  '<p>A 0.5% stop applies from entry, including the entry bar. A gap through the stop fills at the worse open. The initial stop distance sets 1R of risk before costs. Quantity is fixed for the trade.</p>'+
  '<h3>From gross to net</h3><p>Fees and slippage are assumptions per fill. One basis point is 0.01% of fill value. Stops add 2 bps. Funding applies to the incoming position before fills, using Binance’s reported mark and Bybit’s hourly mark open as a proxy.</p>'+
  '<p>Break-even per fill divides gross P&amp;L after funding by total fill value. It is the average all-in cost that would bring the book to zero, including stop slippage. A negative number means a loss even at zero execution cost.</p>'+
  '<p>Equity includes open positions at each minute’s last trade. Drawdown measures the drop from the highest prior equity, starting at zero. The chart shows the selected cost basis. The table always shows both.</p>'+
  '<h3>Verified replay</h3><p>Both Parquet inputs passed native CPU mock replay. Trade decisions use the original double-precision bars independently of model output.</p>'+
  '<table><tr><th>Venue</th><th>Minutes</th><th>Fingerprint</th></tr>'+
  books.map((b,i)=>'<tr><td>'+names[i]+'</td><td>'+b.native.replayed_rows.toLocaleString("en-US")+'</td><td><code>'+b.native.fingerprint+'</code></td></tr>').join("")+'</table>'+
  '<p>Use the timeline or click the chart to seek. At 1×, one second plays one hour. Select a trade to inspect its fills.</p>'+
  '<small>Historical simulation only. This small sample excludes queue depth, liquidation and market impact. No orders are routed.</small>'+
  '<small>Historical bars adapted from <a href="https://github.com/binance/binance-public-data/blob/master/TERMS_AND_CONDITIONS.md" target="_blank" rel="noopener noreferrer">Binance Vision</a> for non-commercial research under <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/" target="_blank" rel="noopener noreferrer">CC BY-NC-SA 4.0</a>. Bybit <a href="https://bybit-exchange.github.io/docs/v5/market/kline" target="_blank" rel="noopener noreferrer">linear candles</a> and <a href="https://bybit-exchange.github.io/docs/v5/market/history-fund-rate" target="_blank" rel="noopener noreferrer">funding history</a>.</small>');
compute();seek(last);
new ResizeObserver(draw).observe(canvas);
