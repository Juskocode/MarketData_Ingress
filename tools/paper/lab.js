"use strict";
const $ = id => document.getElementById(id);
const {days,stress,checks,months} = JSON.parse($("data").textContent);
const count = n => Number(n).toLocaleString("en-US");
const signed = (n,p=3) => (n<0 ? "−" : n>0 ? "+" : "") + Math.abs(n).toFixed(p);
const risk = n => signed(n,2) + "R";
const tint = n => n<0 ? "neg" : n>0 ? "pos" : "";
const percent = (n,d) => (100*n/d).toFixed(1)+"%";
const duration=ns=>ns===0?"0 ns":ns%1e6===0?ns/1e6+" ms":ns%1e3===0?ns/1e3+" µs":ns+" ns";
const symmetric=days[0].scenarios.filter(x=>x.clock==="event" && x.binance_ns===x.bybit_ns);
let day=0, venue="Binance", index=symmetric.findIndex(r=>r.binance_ns===100e6);
function table(id,head,rows){
  const grid=document.createElement("table");
  for(const [i,row] of [head,...rows].entries()){
    const tr=grid.insertRow();
    for(const text of row){
      const cell=document.createElement(i?"td":"th");
      cell.textContent=text;tr.append(cell);
    }
  }
  $(id).replaceChildren(grid);
}
function list(id,rows){
  $(id).replaceChildren();
  for(const [key,val,highlight] of rows){
    const row=document.createElement("div"),value=document.createElement("b");
    row.className=highlight?"row strong":"row";
    row.textContent=key;
    value.textContent=val;
    row.append(value);
    $(id).append(row);
  }
}
function options(id,labels,selected){
  labels.forEach((v,i)=>$(id).add(new Option(v,i)));
  $(id).selectedIndex=selected;
}
function toggle(attr,fn){
  const group=document.querySelectorAll("[data-"+attr+"]");
  for(const el of group) el.onclick=()=>{
    for(const item of group) item.setAttribute("aria-pressed",item===el);
    fn(el.dataset[attr]);
  };
}
function choose(n){
  index=n;
  $("scenario").selectedIndex=index;
  cross();
}
function cross(){
  const {screen:s,scenarios:all}=days[day], r=all[index];
  const price=r.cost_curve[$("cost").selectedIndex];
  const hit=price.mean_bp;
  const total=s.signals;
  const measures=["Closed pairs","One leg only","Neither filled","Unresolved pairs"];
  const values=[r.closed,r.orphans,r.neither,r.unresolved_pairs];
  $("metrics").innerHTML=values.map((n,i)=>"<div><small>"+measures[i]+"</small><strong>"+count(n)+"</strong></div>").join("");
  $("stack").innerHTML=[r.paired,r.orphans,r.neither].map(n=>'<i style="width:'+(100*n/total)+'%"></i>').join("");
  $("sample").textContent=count(total)+" attempts from "+count(s.ticks)+" observations";
  $("exceptions").textContent=count(r.retry)+" attempts needed an exit retry. "+count(r.unresolved)+
    " stayed unresolved, including "+count(r.unresolved_orphans)+" single-leg positions. Unresolved returns are excluded.";
  const failureRows=Object.entries(r.failures).map(([v,f])=>[v,count(f.stale),count(f.thin),count(f.stale+f.thin)]);
  table("missed",["Entry leg","Stale","Too little size","Misses"],failureRows);
  $("recovery").textContent="At the default 6 bp cost, closing "+count(r.orphans-r.unresolved_orphans)+
    " single-leg positions produced "+signed(r.recovered_orphan_usdt,2)+" USDT in total. "+
    "Each failed entry leg is counted separately. Unresolved positions have no assigned return.";
  $("direction").textContent=count(total-s.buy_binance)+" of "+count(total)+" signals bought Bybit and sold Binance. The largest fresh, sufficiently sized gap was "+s.largest_bp.toFixed(2)+" bp.";
  $("cohort").textContent=count(r.matched)+" pairs also closed at zero delay. Their mean change was "+
    signed(r.delta_bp)+" bp at the default 6 bp cost. The bars use all completed pairs at each delay.";
  $("base").textContent="Mean of "+count(r.closed)+" closed pairs · basis points";
  list("attr",[
    ["Gap at decision",signed(r.closed_signal_bp)],
    ["Change by arrival",signed(r.closed_entry_bp-r.closed_signal_bp)],
    ["Cost of reversing the legs",signed(r.gross_bp-r.closed_entry_bp)],
    ["Gross round trip",signed(r.gross_bp),true],
    ["Costs on four fills",signed(hit-r.gross_bp)]
  ]);
  $("return").className="value "+tint(hit);
  $("return").textContent=signed(hit,2)+" bp";
  $("wins").textContent=count(price.wins)+" profitable";
  $("limit").textContent="Break-even cost per fill was "+r.break_even_bp.toFixed(4)+" bp. "+
    (price.bps===6?"Default costs include 5 bp fees and 1 bp slippage.":"Changing cost keeps fills fixed.");
  $("interpret").textContent="The gap at entry averaged "+signed(r.closed_entry_bp)+
    " bp. Closing the hedge gave back "+(r.closed_entry_bp-r.gross_bp).toFixed(3)+
    " bp before fees and slippage. "+percent(r.orphans,total)+" of attempts filled only one side.";
  for(const [i,button] of [...$("probes").children].entries()){
    const row=all[i];
    button.setAttribute("aria-pressed",i===index);
    const bar=(n,max,label)=>'<span class="pair"><span class="track"><i style="width:'+
      Math.min(100,Math.max(0,n*100/max))+'%"></i></span><b>'+label+'</b></span>';
    button.innerHTML='<span class="time">'+duration(row.binance_ns)+'</span>'+
      bar(row.gross_bp,0.2,row.gross_bp.toFixed(3))+bar(row.orphans/total,.14,percent(row.orphans,total));
    button.setAttribute("aria-label",duration(row.binance_ns)+", gross "+row.gross_bp.toFixed(3)+" basis points, "+
       percent(row.orphans,total)+" one-sided");
  }
}
function breakout(){
  const series=stress[venue],r=series[$("minutes").selectedIndex], m=r.totals;
  const best = r.dependence.gross;
  const limit=Math.max(...r.daily.map(d=>Math.abs(d.net)));
  $("trace").innerHTML=r.daily.map((d,i)=>{
    const pct=48*Math.abs(d.net)/limit;
    return '<div><b class="'+tint(d.net)+'">'+signed(d.net,2)+'</b><div class="stem"><i class="'+
      (d.net<0?"down":"")+'" style="top:'+(d.net<0?50:50-pct)+'%;height:'+pct+
      '%"></i></div><small>'+(2+i)+' Nov</small></div>';
  }).join("");
  $("depend").textContent="Without the strongest day ("+Number(best.best_day.slice(-2))+
    " Nov), gross falls to "+risk(best.excluding_best_day)+". Without the single best trade it is "+
    risk(best.excluding_best_trade)+".";
  list("week",[["Gross",risk(m.gross)],["Fees",risk(-m.fees)],["Slippage",risk(-m.slip)],
    ["Funding",signed(-m.funding,3)+"R"],["Net",risk(m.net),true],["Max drawdown",r.max_drawdown.toFixed(2)+"R"],
    ["Profitable trades",r.wins+" of "+r.closed]]);
  $("split").textContent="Gross was "+risk(r.split[0].gross)+" on 2–5 Nov and "+risk(r.split[1].gross)+" on 6–8 Nov.";
  table("matrix",["Extra delay",...r.costs.map(c=>c.fee_bps+" / "+c.slip_bps)],
    series.map(x=>[x.delay_bars+" min",...x.costs.map(c=>risk(c.net))]));
}
function health(){
  table("feed",["Day","Venue","Updates","Median lag","p99 lag","Longest gap","Gaps >250 ms"],
    days.flatMap((d,i)=>Object.entries(d.health).map(([v,h])=>[i?"1 Feb 2025":"1 Jan 2025",v,
      count(h.rows),h.p50_ms.toFixed(2)+" ms",h.p99_ms.toFixed(2)+" ms",
      (h.max_gap_ms/1000).toFixed(2)+" s",count(h.gaps_over_250ms)])));
  for(const c of checks){
    const row=document.createElement("div");row.className="verdict";
    const mark=document.createElement("em"),title=document.createElement("b"),detail=document.createElement("span");
    mark.textContent="✓";title.textContent=c.check;detail.textContent=c.detail;row.append(mark,title,detail);
    $("checks").append(row);
  }
}
toggle("page",name=>document.querySelectorAll("main>section").forEach(s=>s.hidden=s.id!==name));
toggle("day",d=>{day=+d;cross();});
toggle("venue",v=>{venue=v;breakout();});
options("scenario",days[0].scenarios.map(x=>x.clock==="receipt"?"100 ms · receipt clock":
  x.binance_ns===x.bybit_ns?duration(x.binance_ns)+" both":
    duration(x.binance_ns)+" / "+duration(x.bybit_ns)+" · Binance / Bybit"),index);
options("cost",days[0].scenarios[0].cost_curve.map(c=>c.bps+" bp / fill"),5);
options("minutes",stress.Binance.map(x=>"+"+x.delay_bars+" min to fill"),0);
$("scenario").onchange=e=>choose(e.target.selectedIndex);
$("cost").onchange=cross;
$("minutes").onchange=breakout;
for(let i=0;i<symmetric.length;i++){
  const el=document.createElement("button");
  el.className="probe";
  el.onclick=()=>choose(i);
  $("probes").append(el);
}
cross();breakout();health();
