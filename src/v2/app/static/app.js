"use strict";
const $ = id => document.getElementById(id);
let domain = "engine", events = [], selectedEvent = null, answerVersion = 0;
const notice = message => { $("notice").textContent = message; };
async function api(path, options={}) {
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) throw Error(typeof result.detail === "string" ? result.detail : "Request rejected ("+response.status+")");
  return result;
}
function buttonBusy(id,busy){ $(id).disabled=busy; }
function format(e){return e.value == null ? "—" : Number(e.value).toFixed(2)+" "+e.unit;}
async function health(){
  const h=await api("/api/health");
  $("connection").textContent=h.database_ready?"Connected · local":"Database unavailable";
  $("connection").className="status "+(h.database_ready?"ready":"");
  $("engineReady").textContent=h.engine_rul_ready?"Ready":"Unavailable";
  $("batteryReady").textContent=h.battery_soh_ready?"Ready":"Unavailable";
  $("anomalyReady").textContent=h.engine_anomaly_ready?"Ready":"Unavailable";
  $("dbReady").textContent=h.database==="postgresql"?"PostgreSQL":"SQLite";
  $("runLabel").textContent="Session "+h.run_id.slice(0,8);
  $("online").disabled=!h.online_enabled;
}
function renderAssets(preferred){
  const items=events.filter(e=>e.domain===domain);
  const ids=[...new Set(items.map(e=>e.asset_id))];
  const prior=preferred||$("asset").value;
  $("asset").replaceChildren();
  if(!ids.length){const o=new Option("No recorded assets","");$("asset").add(o);}
  else {ids.forEach(id=>$("asset").add(new Option(id,id)));if(ids.includes(prior))$("asset").value=prior;}
  const filtered=items.filter(e=>e.asset_id===$("asset").value);
  selectEvent(filtered[0]||null);
  chart(filtered);
}
function setDomain(d,preferred){
  domain=d;["engine","battery"].forEach(x=>{const b=$(x+"Tab");b.classList.toggle("active",x===d);b.setAttribute("aria-pressed",String(x===d));});
  renderAssets(preferred);
}
function selectEvent(e){
  if(selectedEvent?.event_id!==e?.event_id){
    answerVersion++;
    $("answer").textContent="Selected observation changed. Ask again for its evidence.";
    $("citations").replaceChildren();
  }
  selectedEvent=e;
  $("assistantContext").textContent=e?"Selected: "+e.asset_id+" · cycle "+e.cycle+" · "+e.state:"No event selected · general project questions";
  $("metric").textContent=e?format(e):"—";
  $("state").textContent=e?e.state:"—";
  $("state").className="state "+(e?e.state:"");
  $("reason").textContent=e?[...e.reason_codes,e.disposition,"Source: "+e.source].join(" · "):"No observation selected.";
}
function chart(rows){
  const canvas=$("chart"), rect=canvas.getBoundingClientRect(), dpr=window.devicePixelRatio||1;
  canvas.width=Math.max(1,Math.round(rect.width*dpr));canvas.height=Math.max(1,Math.round(rect.height*dpr));
  const ctx=canvas.getContext("2d");ctx.scale(dpr,dpr);
  // A process restart creates a distinct diagnostic run; never join across it.
  const run=rows[0]?.run_id;
  const points=rows.filter(e=>e.run_id===run&&e.value!==null&&Number.isFinite(e.value)).sort((a,b)=>a.cycle-b.cycle);
  $("empty").hidden=points.length>0;
  if(!points.length)return;
  const W=rect.width,H=rect.height,p={l:49,r:15,t:24,b:35},w=W-p.l-p.r,h=H-p.t-p.b;
  const ys=points.map(e=>e.value),xs=points.map(e=>e.cycle);
  let min=Math.min(...ys),max=Math.max(...ys);if(max===min){min-=1;max+=1;}else{let pad=(max-min)*.12;min-=pad;max+=pad;}
  const xmin=Math.min(...xs),xmax=Math.max(...xs),x=e=>p.l+(e.cycle-xmin)/Math.max(1,xmax-xmin)*w,y=e=>p.t+(max-e.value)/(max-min)*h;
  ctx.font="11px Segoe UI";ctx.fillStyle="#9aa9ba";ctx.strokeStyle="#2c3948";ctx.lineWidth=1;
  for(let i=0;i<=4;i++){let yy=p.t+h*i/4;ctx.beginPath();ctx.moveTo(p.l,yy);ctx.lineTo(W-p.r,yy);ctx.stroke();ctx.fillText((max-(max-min)*i/4).toFixed(1),3,yy+4);}
  ctx.fillText("Cycle "+xmin,p.l,H-10);ctx.textAlign="right";ctx.fillText(String(xmax),W-p.r,H-10);ctx.textAlign="left";
  ctx.fillText(domain==="engine"?"Estimated RUL (cycles)":"Estimated SOH (%)",p.l,13);
  ctx.strokeStyle="#6ee0c5";ctx.lineWidth=2;ctx.beginPath();points.forEach((e,i)=>i?ctx.lineTo(x(e),y(e)):ctx.moveTo(x(e),y(e)));ctx.stroke();
  points.forEach(e=>{ctx.beginPath();ctx.arc(x(e),y(e),3,0,2*Math.PI);ctx.fillStyle="#6ee0c5";ctx.fill();});
}
function table(){
  const body=$("history");body.replaceChildren();
  if(!events.length){const tr=body.insertRow();const td=tr.insertCell();td.colSpan=8;td.textContent="No recorded events. Run a development replay.";return;}
  for(const e of events.slice(0,60)){
    const tr=body.insertRow();tr.tabIndex=0;
    const cells=[new Date(e.received_at*1000).toLocaleTimeString(),e.asset_id,e.domain,e.cycle,format(e),e.state,e.source,e.disposition];
    cells.forEach((v,i)=>{const td=tr.insertCell();if(i===5){const span=document.createElement("span");span.className="pill "+e.state;span.textContent=v;td.append(span);}else td.textContent=v;});
    function inspect(){setDomain(e.domain,e.asset_id);selectEvent(e);}
    tr.addEventListener("click",inspect);tr.addEventListener("keydown",ev=>{if(ev.key==="Enter")inspect();});
  }
}
async function refresh(preferred){
  try{await health();events=await api("/api/history?limit=500");renderAssets(preferred);table();}
  catch(e){notice(e.message);$("connection").textContent="Unavailable";}
}
async function demo(d){
  buttonBusy("engineDemo",true);buttonBusy("batteryDemo",true);notice("Replaying development observations…");
  try{const rows=await api("/api/demo/"+d,{method:"POST"});notice("Recorded "+rows.length+" development observations.");await refresh();setDomain(d,rows[0]?.asset_id);}
  catch(e){notice(e.message);}
  finally{buttonBusy("engineDemo",false);buttonBusy("batteryDemo",false);}
}
$("engineDemo").onclick=()=>demo("engine");$("batteryDemo").onclick=()=>demo("battery");
$("engineTab").onclick=()=>setDomain("engine");$("batteryTab").onclick=()=>setDomain("battery");
$("asset").onchange=()=>renderAssets();$("refresh").onclick=()=>refresh();
window.addEventListener("resize",()=>chart(events.filter(e=>e.domain===domain&&e.asset_id===$("asset").value)));
document.querySelectorAll("[data-question]").forEach(b=>b.onclick=()=>{$("question").value=b.dataset.question;$("question").focus();});
$("askForm").onsubmit=async ev=>{
  ev.preventDefault();const button=ev.target.querySelector("button[type=submit]");button.disabled=true;
  const requestVersion=++answerVersion, requestedEvent=selectedEvent;
  $("answer").textContent="Retrieving evidence…";$("citations").replaceChildren();
  try{const r=await api("/api/assistant",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({question:$("question").value,event_id:requestedEvent?.event_id||null,online:$("online").checked})});
    if(requestVersion!==answerVersion)return;
    $("answer").textContent=(r.context?"Selected event: "+r.context.domain+" · "+r.context.state+"\n\n":"")+r.answer+"\n\n"+r.mode+" · "+r.latency_ms.toFixed(1)+" ms"+(r.warning?" · "+r.warning:"");
    for(const e of r.evidence){const el=document.createElement("div");el.className="citation";el.textContent="["+e.id+"] "+e.title+" — "+e.source;$("citations").append(el);}
  }catch(e){if(requestVersion===answerVersion)$("answer").textContent=e.message;}finally{button.disabled=false;}
};
refresh();
