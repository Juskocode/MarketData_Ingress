// Both axes are independent outbound delays. Each cell has the same decision set.
{
  let period=0, selectedDay=-1;
  const labels=["July","September"], delays=months[0].delays_ns;
  const money=(x,digits=2)=>x==null?"—":(x < 0 ? "−" : x>0?"+":"")+
    Math.abs(x).toLocaleString("en-US",{minimumFractionDigits:digits,maximumFractionDigits:digits});
  const solved=r=>r.orphans-r.unresolved_orphans;
  const atCost=(r,k)=>r.gross_usdt-k*r.cost_usdt;
  const meanCash=(r,k)=>solved(r)?atCost(r,k)/solved(r):null;
  const labelDelay=r=>duration(r.binance_ns)+" to Binance and "+duration(r.bybit_ns)+" to Bybit";
  const asUTC=t=>new Date(t).toISOString().slice(5,19).replace("T"," ");
  const buttons=[];
  const measure=(r,k,n)=>[atCost(r,k),100*r.orphans/n,meanCash(r,k),r.unresolved_orphans][$("measure").selectedIndex];
  function format(x,small=false){
    if(x===null)return "—";
    switch($("measure").selectedIndex){
      case 0:return small?(x<=-.5?"−":"")+Math.abs(x).toFixed(0):money(x)+" USDT";
      case 1:return x.toFixed(1)+"%";
      case 2:return money(x,small?2:3)+(small?"":" USDT");
      case 3:return count(x);
    }
  }
  function shade(fraction){
    const stops=[[241,245,255],[248,197,172],[237,132,110],[129,38,80]];
    const p=fraction*3, s=Math.min(2,Math.floor(p));
    const rgb=stops[s].map((c,i)=>Math.round(c+(p-s)*(stops[s+1][i]-c)));
    return ["rgb("+rgb.join(",")+")",fraction>.749?"white":"#142944"];
  }
  function drawMap(m,index,k){
    const values=m.scenarios.map(r=>measure(r,k,m.signals));
    const invert=[0,2].includes($("measure").selectedIndex);
    const valid=values.filter(x=>x!=null);
    const bounds=[Math.min(...valid),Math.max(...valid)];
    if(invert)bounds.reverse();
    $("light").textContent=format(bounds[0]);
    $("dark").textContent=format(bounds[1]);
    buttons.forEach((b,i)=>{
      const x=values[i],fraction=(x-bounds[0])/(bounds[1]-bounds[0]||1);
      const [bg,ink]=x==null?["#eee","#52647d"]:shade(fraction);
      b.style.background=bg;
      b.style.color=ink;
      b.textContent=format(x,true);
      b.tabIndex=i===index?0:-1;
      b.setAttribute("aria-pressed",i===index);
      b.title=labelDelay(m.scenarios[i])+" · "+format(x);
      b.setAttribute("aria-label",b.title);
    });
    const pane=$("heatWindow"), cell=buttons[index];
    const x=cell.offsetLeft-pane.scrollLeft;
    if(x<68 || x+cell.offsetWidth+6>pane.clientWidth){
      pane.scrollLeft=cell.offsetLeft-(pane.clientWidth-cell.offsetWidth)/2;
    }
  }
  function drawDays(m,r,days,k,gaps){
    const values=days.map(d=>atCost(d,k));
    const lower=Math.min(0,...values),upper=Math.max(0,...values),span=upper-lower||1;
    const base=96*upper/span;
    $("timelineLabel").textContent=labelDelay(r)+". Choose a day to inspect it."+
      (gaps.length?" Underlined days have an archive gap over a minute.":"");
    if(selectedDay<0)selectedDay=values.indexOf(Math.min(...values));
    const bars=$("dailyBars");
    bars.replaceChildren();
    function focusDay(i){
      selectedDay=i;
      [...bars.children].forEach((b,j)=>b.setAttribute("aria-pressed",j===i));
      const d=days[i];
      $("dailyDetail").textContent=(i+1)+" "+labels[period]+" · "+money(values[i])+" USDT · "+
        count(d.orphans)+" one-sided out of "+count(m.attempts[i])+" attempts · "+
        count(d.orphans-d.thin)+" stale · "+count(d.thin)+" too small · "+d.unresolved_orphans+" unresolved";
    }
    values.forEach((x,i)=>{
      const b=document.createElement("button"),bar=document.createElement("i"),label=document.createElement("span");
      b.title=(i+1)+" "+labels[period]+" · "+money(x)+" USDT";
      b.setAttribute("aria-label",b.title);
      const start=Date.parse(m.dates[i]+"T00:00:00Z");
      b.classList.toggle("gap",gaps.some(([a,z])=>a<start+86400000 && z>start));
      bar.style.height=96*Math.abs(x)/span+"px";
      bar.style.top=(x>0?base-96*x/span:base)+"px";
      bar.classList.toggle("up",x>0);
      label.textContent=i+1;
      b.append(bar,label);
      b.onclick=()=>focusDay(i);
      bars.append(b);
    });
    focusDay(selectedDay);
  }
  function saveCSV(name,rows){
    const csv=rows.map(r=>r.map(x=>typeof x==="number"?Number(x.toFixed(9)):x).join(",")).join("\r\n")+"\r\n";
    const a=document.createElement("a");
    a.href=URL.createObjectURL(new Blob([csv],{type:"text/csv;charset=utf-8"}));
    a.download=name+".csv";
    a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href),1000);
  }
  function drawMonth(){
    const m=months[period],a=$("lagA").selectedIndex,b=$("lagB").selectedIndex;
    const index=a*delays.length+b, r=m.scenarios[index], flipped=m.scenarios[b*delays.length+a];
    const c=r.costs[$("fee").selectedIndex], k=c.bp/m.cost_per_fill_bp;
    const net=atCost(r,k);
    const days=r.daily.map(arr=>Object.fromEntries(m.daily_fields.map((key,i)=>[key,arr[i]])));
    $("probesCount").textContent=count(m.signals)+" attempts per cell. Select a cell to inspect the fills.";
    drawMap(m,index,k);
    $("cash").textContent=money(net);
    $("cash").className="value "+tint(net);
    $("recovered").textContent=count(solved(r))+" closed · "+count(r.unresolved_orphans)+
      " unresolved · "+percent(r.orphans,m.signals)+" filled one leg";
    list("cashDetails",[
      ["Price movement",money(r.gross_usdt)],
      ["Entry and exit costs",money(-r.cost_usdt*k)],
      ["Average per recovery",money(meanCash(r,k),3),true],
      ["Worst recovery",money(c.worst_usdt,3)]
    ]);
    const tick=m.source_tick_ns;
    const below=[r.binance_ns,r.bybit_ns].some(ns=>ns>0 && ns<tick);
    $("tickLabel").textContent="Quote timestamps · "+duration(tick);
    $("resolution").textContent=below
      ? "Delays below 1 ms can cross the 250 ms age limit. The archive cannot resolve price changes within a millisecond."
      : "Simulated arrivals use exact nanoseconds. Each fill uses the last available quote at or before arrival.";
    $("exportGrid").textContent="All "+m.scenarios.length+" scenarios ↓";
    $("feeNote").textContent=(c.bp===6?"Each fill assumes 5 bp fees and 1 bp slippage. ":"Repricing keeps the fills fixed. ")+
      "Unresolved exits and paired trades are excluded from P&L.";
    const same=r.binance_ns>0 && r.bybit_ns>0 && Math.max(r.binance_ns,r.bybit_ns)<tick &&
      solved(r)===solved(flipped) && r.orphans===flipped.orphans && net===atCost(flipped,k);
    $("comparison").textContent=a!==b && same
      ? "Swapping these delays gives the same "+count(r.orphans)+" one-sided entries and "+money(net)+
        " USDT net on recoveries. Both delays use the same recorded quote times."
      : a===b
      ? "Equal delays left "+count(r.orphans)+" one-sided entries. Change one venue’s delay to compare the two routes."
      : "Swapping the delays gives "+labelDelay(flipped)+". One-sided entries change from "+count(r.orphans)+
        " to "+count(flipped.orphans)+". Net P&L becomes "+money(atCost(flipped,k))+
        " USDT with "+flipped.unresolved_orphans+" unresolved.";
    table("onlySide",["Filled venue","One leg","Unresolved","Net USDT"],
      Object.entries(r.by_venue).map(([v,f])=>[v,count(f.orphans),count(f.unresolved_orphans),money(atCost(f,k))]));
    $("reason").textContent="At the other venue, "+count(r.orphans-r.thin)+
      " quotes exceeded the age limit and "+count(r.thin)+" showed less than 0.01 BTC.";
    $("edgetime").textContent="Mean exposure was "+(r.mean_ns/1e6).toFixed(3)+" ms among recoveries. "+
      count(r.retries)+" closed after a retry. The longest took "+count(r.max_ns)+" ns.";
    list("tailRisk",[
      [count(c.losses)+" losing recoveries",money(c.loss_usdt)+" USDT"],
      ["Gains on the rest",money(c.gain_usdt)+" USDT"],
      ["5th percentile per recovery",money(c.p05_usdt,3)+" USDT",true]
    ]);
    $("exitCount").textContent="Separately, "+count(r.paired)+" attempts filled both legs ("+
      count(r.unresolved_pairs)+" unresolved exits) and "+count(r.neither)+" filled neither.";
    const holes=Object.entries(m.health).flatMap(([v,h])=>h.holes.map(([x,y])=>[x,y,v]));
    const changes=Object.values(m.health).reduce((s,h)=>s+h.changes,0);
    $("coverage").textContent=m.dates.length+" UTC dates · "+count(changes)+" best-quote updates · "+
      percent(m.fresh,m.ticks)+" of decision times had two fresh quotes. "+
      (holes.length?holes.length+" archive gaps exceeded one minute. No prices were interpolated.":"Neither venue had an archive gap over one minute.");
    $("outages").hidden=!holes.length;
    table("gapList",["Venue","From UTC","To UTC","Minutes"],holes.map(([x,y,v])=>[v,asUTC(x),asUTC(y),((y-x)/60000).toFixed(2)]));
    drawDays(m,r,days,k,holes);
    const fields=["utc","binance_ns","bybit_ns","cost_bp_per_fill","size_btc","attempts","one_leg","unresolved","stale","thin","gross_usdt","cost_usdt","net_usdt","mean_net_usdt","source_tick_ns"];
    const row=(d,date,s,n)=>[date,s.binance_ns,s.bybit_ns,c.bp,m.size_btc,n,d.orphans,d.unresolved_orphans,
      d.orphans-d.thin,d.thin,d.gross_usdt,d.cost_usdt*k,atCost(d,k),meanCash(d,k),tick];
    const file="one-leg-"+m.month+"-"+c.bp+"bp";
    $("exportDays").onclick=()=>saveCSV(file+"-"+r.binance_ns+"ns-"+r.bybit_ns+"ns",
      [fields,...days.map((d,i)=>row(d,m.dates[i],r,m.attempts[i]))]);
    $("exportGrid").onclick=()=>saveCSV(file+"-matrix-ns",[
      [...fields,"mean_exposure_ns","max_exposure_ns"],
      ...m.scenarios.map(d=>[...row(d,m.month,d,m.signals),d.mean_ns,d.max_ns])
    ]);
  }
  function setPair(a,b){
    $("lagA").selectedIndex=a;
    $("lagB").selectedIndex=b;
    selectedDay=-1;
    drawMonth();
  }
  for(const id of ["lagA","lagB"]){
    options(id,delays.map(duration),0);
    $(id).onchange=()=>{selectedDay=-1;drawMonth();};
  }
  options("fee",months[0].scenarios[0].costs.map(c=>c.bp+" bp / fill"),5);
  $("fee").onchange=()=>{selectedDay=-1;drawMonth();};
  $("measure").onchange=drawMonth;
  $("swap").onclick=()=>setPair($("lagB").selectedIndex,$("lagA").selectedIndex);
  toggle("period",i=>{period=+i;selectedDay=-1;drawMonth();});
  function axis(text,rowLabel=false){
    const el=document.createElement("span");
    el.textContent=text;
    el.classList.toggle("row-label",rowLabel);
    $("heat").append(el);
  }
  $("heat").style.setProperty("--columns",delays.length);
  axis("",true);delays.forEach(d=>axis(duration(d)));
  delays.forEach((d,i)=>{
    axis(duration(d),true);
    delays.forEach((_,j)=>{
      const b=document.createElement("button");
      b.onclick=()=>setPair(i,j);
      b.onkeydown=e=>{
        const step={ArrowLeft:[0,-1],ArrowRight:[0,1],ArrowUp:[-1,0],ArrowDown:[1,0]}[e.key];
        if(!step)return;
        e.preventDefault();
        const clamp=x=>Math.min(delays.length-1,Math.max(0,x));
        const a=clamp(i+step[0]),b=clamp(j+step[1]);
        setPair(a,b);
        buttons[a*delays.length+b].focus({preventScroll:true});
      };
      $("heat").append(b);
      buttons.push(b);
    });
  });
  setPair(delays.indexOf(1e6),delays.indexOf(10e6));
}
