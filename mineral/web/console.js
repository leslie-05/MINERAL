"use strict";
const $ = id => document.getElementById(id);
const state = { setup: null, frames: 0, generation: 0, playback:0, play: false, packets: {}, basemap: null, texture: null };
const colors = { truth:"#efbb78", dense:"#84dcc3", orb:"#a5b9ee", failed:"#f29d92" };
const names = {MI:"Multiband Imager",TC:"Terrain Camera",original:"Original",motion_blur:"Motion blur",
  clahe:"CLAHE",lost:"Lost in space",tracking:"Trajectory tracking",dense:"Dense",orb:"ORB",both:"Compare both"};
const degrees = a => a*Math.PI/180;
const latitudeLabel = (value, precision=1) => Math.abs(value).toFixed(precision) + "°" +
  (value > 0 ? "N" : value < 0 ? "S" : "");
const wrap = a => ((a%360)+360)%360;
const relative = (a,b) => wrap(a-b+180)-180;
const option = (id, values, title = v => names[v] ?? v) => {
  const old = $(id).value;
  $(id).replaceChildren(...values.map(v => new Option(title(v),v)));
  if (values.map(String).includes(old)) $(id).value = old;
};
async function api(path, params = {}, signal) {
  const response = await fetch(path+"?"+new URLSearchParams(params), {signal});
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error ?? "Request failed");
  return payload;
}
const img = url => new Promise((resolve,reject) => {
  const image = new Image();
  image.onload = () => resolve(image);
  image.onerror = reject;
  image.src = url;
});
async function basemap(source) {
  try {
    const image = await img("/api/basemap?source="+source);
    if ($("source").value !== source) return;
    state.basemap = image;
    const temp = document.createElement("canvas");
    temp.width = image.width; temp.height = image.height;
    const ctx = temp.getContext("2d",{willReadFrequently:true});
    ctx.drawImage(image,0,0);
    state.texture = ctx.getImageData(0,0,image.width,image.height);
    draw();
  } catch { state.basemap = null; state.texture = null; draw(); }
}
function trajectoryChoices() {
  const available = state.setup.trajectories.filter(t => t.source === $("source").value);
  option("altitude",[...new Set(available.map(t=>t.altitude))], v=>v+" km");
  chooseTrajectory();
}
function chooseTrajectory() {
  const available = state.setup.trajectories.filter(t => t.source === $("source").value && t.altitude === +$("altitude").value);
  option("trajectory",available.map(t=>t.id), id=>{
    const track=available.find(item=>item.id===id);
    return latitudeLabel(track.start_latitude)+" to "+latitudeLabel(track.end_latitude);
  });
  const item = available.find(t=>t.id === $("trajectory").value);
  state.frames = item?.frames ?? 0;
  $("frame").max = Math.max(0,state.frames-1);
  $("frame").value = 0;
}
function params(method) {
  return {source:$("source").value,trajectory:$("trajectory").value,variant:$("variant").value,
    mode:$("mode").value,frame:$("frame").value,method};
}
function plotLine(ctx, values, project, color, dash = []) {
  ctx.strokeStyle=color; ctx.lineWidth=2; ctx.setLineDash(dash); ctx.beginPath();
  let last;
  for (const row of values) {
    const p= row ? project(row.lon,row.lat) : null;
    if (!p || (last && Math.abs(p[0]-last[0])>ctx.canvas.width*.43)) last=null;
    if (p) { if (last) ctx.lineTo(...p); else ctx.moveTo(...p); last=p; }
  }
  ctx.stroke(); ctx.setLineDash([]);
}
function dot(ctx,p,color,r=5) {
  if (!p) return;
  ctx.fillStyle=color;ctx.beginPath();ctx.arc(...p,r,0,2*Math.PI);ctx.fill();
}
function astrolabe(ctx,x,y,r) {
  const {width,height}=ctx.canvas;
  const background=ctx.createRadialGradient(x,y,18,x,y,width*.46);
  background.addColorStop(0,"#263944");background.addColorStop(.65,"#142232");background.addColorStop(1,"#0c1420");
  ctx.fillStyle=background;ctx.fillRect(0,0,width,height);
  for(let i=0;i<174;i++) {
    ctx.globalAlpha=.13+(i%7)/25;
    dot(ctx,[(i*193.172+17)%width,(i*71.113+19)%height],i%7===0?"#ebb27a":"#d6e3f0",i%19===0?1.5:.63);
  }
  ctx.globalAlpha=1;
  for(const [radius,ink] of [[r+7,"#9d80626b"],[r+18,"#bc946bb7"],[r+23,"#7a634e70"]]) {
    ctx.strokeStyle=ink;ctx.lineWidth=1;ctx.beginPath();ctx.arc(x,y,radius,0,2*Math.PI);ctx.stroke();
  }
  for(let i=0;i<72;i++){
    const a=i*Math.PI/36, inside=r+(i%6===0?13:17), outside=r+22;
    ctx.strokeStyle=i%6===0?"#ddb582db":"#bc9c776c";
    ctx.beginPath();ctx.moveTo(x+inside*Math.cos(a),y+inside*Math.sin(a));
    ctx.lineTo(x+outside*Math.cos(a),y+outside*Math.sin(a));ctx.stroke();
  }
  ctx.strokeStyle="#9c79565c";ctx.setLineDash([6,6]);ctx.beginPath();
  ctx.moveTo(x-r-40,y);ctx.lineTo(x+r+40,y);ctx.moveTo(x,y-r-30);ctx.lineTo(x,y+r+30);ctx.stroke();ctx.setLineDash([]);
  ctx.fillStyle="#d8b082";ctx.font="11px monospace";ctx.textAlign="center";ctx.fillText("N",x,y-r-29);ctx.textAlign="left";
}
function draw() {
  const entries = Object.entries(state.packets);
  const packet = entries[0]?.[1];
  const truth = packet?.truth;
  const centre = truth?.lon ?? 0;
  const moon=$("moon"), ctx=moon.getContext("2d"), w=moon.width,h=moon.height;
  const x0=w*.5,y0=h*.51,r=Math.min(h*.394,w*.29);
  astrolabe(ctx,x0,y0,r);
  const project=(lon,lat)=>{
    const dl=degrees(relative(lon,centre)), phi=degrees(lat);
    return Math.cos(dl)<0 ? null : [x0+r*Math.cos(phi)*Math.sin(dl),y0-r*Math.sin(phi)];
  };
  const disk=document.createElement("canvas");
  disk.width=disk.height=Math.ceil(2*r);
  const dc=disk.getContext("2d"), pixels=dc.createImageData(disk.width,disk.height);
  const tex=state.texture;
  for(let j=0;j<disk.height;j++) for(let i=0;i<disk.width;i++){
    const u=(i-r)/r,v=(r-j)/r,d=u*u+v*v, k=(j*disk.width+i)*4;
    if(d>1) continue;
    const phi=Math.asin(v)*180/Math.PI;
    const lon=wrap(centre+Math.atan2(u,Math.sqrt(1-d))*180/Math.PI);
    const sy=tex ? Math.floor((10-phi)*tex.height/20) : -1;
    const source=tex && sy>=0 && sy<tex.height ? tex.data[(sy*tex.width+Math.floor(lon*tex.width/360))*4] : null;
    const light=.62+.38*Math.sqrt(1-d);
    pixels.data[k]=(source ?? 35)*light;
    pixels.data[k+1]=(source ?? 49)*light;
    pixels.data[k+2]=(source ?? 67)*light;
    pixels.data[k+3]=255;
  }
  dc.putImageData(pixels,0,0);ctx.drawImage(disk,x0-r,y0-r);
  ctx.strokeStyle="#78939e";ctx.lineWidth=1;ctx.beginPath();ctx.arc(x0,y0,r,0,2*Math.PI);ctx.stroke();
  for(const lat of [-60,-30,-10,0,10,30,60]){
    const line=Array.from({length:61},(_,i)=>({lon:centre-90+i*3,lat}));
    const corridor=Math.abs(lat)===10;
    plotLine(ctx,line,project,corridor?"#d9b485a2":"#86a4a958",corridor?[4,4]:[2,7]);
  }
  for(const offset of [-60,-30,0,30,60]){
    const line=Array.from({length:59},(_,i)=>({lon:centre+offset,lat:-87+i*3}));
    plotLine(ctx,line,project,"#86a4a954",[2,7]);
  }
  ctx.fillStyle="#d7b283";ctx.font="11px monospace";
  ctx.fillText("ORTHOGRAPHIC",21,27);
  ctx.fillStyle="#a9bbbd";ctx.fillText("NORTH UP",21,44);
  ctx.fillText("GROUND TRACK & FOOTPRINT",21,h-22);
  const strip=$("strip"), sc=strip.getContext("2d");
  sc.fillStyle="#121c26";sc.fillRect(0,0,strip.width,strip.height);
  if(state.basemap){sc.globalAlpha=.72;sc.drawImage(state.basemap,0,19,strip.width,strip.height-37);sc.globalAlpha=1;}
  sc.fillStyle="#e3b786";sc.font="11px monospace";
  sc.fillText("0–360° E  /  EQUATORIAL CORRIDOR",7,13);
  for(let lon=0;lon<360;lon+=60) sc.fillText(lon+"°",lon/360*strip.width+4,strip.height-5);
  const grid=(lon,lat)=>[wrap(lon)/360*strip.width,19+(10-lat)/20*(strip.height-37)];
  if(!packet) return;
  const frame=truth.frame;
  for(const [c,projection] of [[ctx,project],[sc,grid]]) {
    plotLine(c,packet.track.slice(0,frame+1),projection,colors.truth);
    plotLine(c,packet.track.slice(frame),projection,colors.truth,[4,6]);
    plotLine(c,truth.footprint.map(([lon,lat])=>({lon,lat})),projection,colors.truth);
    for(const [method,data] of entries){
      plotLine(c,data.track.map(t=>t.pose),projection,colors[method]);
      data.track.slice(0,frame+1).filter(t=>t.status === "rejected").forEach(t=>dot(c,projection(t.lon,t.lat),colors.failed,3));
      if(data.result.pose) {
        const position=projection(data.result.pose.lon,data.result.pose.lat);
        if(position){
          c.strokeStyle=colors[method];c.lineWidth=1.25;c.beginPath();
          c.arc(...position,4,0,2*Math.PI);c.stroke();
        }
      }
    }
    const target=projection(truth.lon,truth.lat);
    if(target) {
      c.strokeStyle=colors.truth;c.lineWidth=1;c.beginPath();c.arc(...target,8,0,2*Math.PI);c.stroke();
      dot(c,target,colors.truth,2);
    }
  }
}
function imageView(label,url,overlays=[]) {
  const fig=document.createElement("figure"), square=document.createElement("div"), caption=document.createElement("figcaption");
  caption.textContent=label;
  if(url) {
    const image=new Image();image.src=url;image.alt=label;square.append(image);
    const canvas=document.createElement("canvas");canvas.width=canvas.height=300;square.append(canvas);
    const ctx=canvas.getContext("2d");
    for(const [points,color] of overlays) points.forEach(([x,y])=>dot(ctx,[x*300,y*300],color,3));
  } else { const fallback=document.createElement("span");fallback.textContent="Candidate unavailable";square.append(fallback); }
  fig.append(square,caption);return fig;
}
const number=(v,suffix="",dp=2)=>v==null ? "—" : v.toFixed(dp)+suffix;
const memory=v=>v==null ? "—" : number(v/1e6," MB",1);
function render() {
  draw();
  const entries=Object.entries(state.packets), current=entries[0]?.[1];
  if(!current) return;
  const {truth}=current;
  $("coordinate").textContent=number(truth.lon,"° E",3)+"  /  "+latitudeLabel(truth.lat,3);
  $("frame-name").textContent=truth.id;
  const w=state.setup.processing_width;
  $("views").replaceChildren(imageView("Observation","/api/image?"+new URLSearchParams(params(entries[0][0])),
    entries.map(([key,p])=>[p.result.matched_xy.map(([x,y])=>[x/w,y/w]),colors[key]])));
  for(const [key,p] of entries) $("views").append(imageView(names[key]+" reference",
    p.reference_available ? "/api/reference?"+new URLSearchParams(params(key)):null,[[p.reference_xy,colors[key]]]));
  const lines = [
    ["Outcome",p=>p.result.status==="successful" ? "Accepted" : "Rejected"],
    ["Search",p=>p.result.method==="local" ? "Four panels" : p.result.method==="reacquisition" ? "Reacquisition" : "Global"],
    ["Estimated longitude",p=>number(p.result.pose?.lon,"° E",4)],
    ["Estimated latitude",p=>number(p.result.pose?.lat,"°",4)],
    ["Estimated altitude",p=>number(p.result.pose?.altitude_km," km",2)],
    ["Top match score",p=>number(p.result.candidates[0]?.score)],
    ["Confidence / inliers",p=>number(p.result.confidence)],
    ["Surface error",p=>number(p.error_km," km",4)],
    ["Query elapsed",p=>number(p.result.metrics.total_ms/1000," s")],
    ["Engine peak RSS",p=>memory(p.result.metrics.peak_rss_bytes)],
  ];
  const table=document.createElement("table");
  const head=table.createTHead().insertRow();
  [["","Telemetry"],...entries.map(([key])=>[key,names[key]])].forEach(([kind,text])=>{
    const th=document.createElement("th");th.textContent=text;th.className=kind;head.append(th);
  });
  const body=table.createTBody();
  for(const [label,value] of lines){
    const tr=body.insertRow();tr.insertCell().textContent=label;
    entries.forEach(([,p])=>{tr.insertCell().textContent=value(p);});
  }
  $("telemetry").replaceChildren(table);
}
let controller;
async function load() {
  if(!state.frames) return;
  const generation=++state.generation;
  controller?.abort();controller=new AbortController();
  $("error").hidden=true;
  $("frame-label").textContent="Frame "+(1+Number($("frame").value))+" of "+state.frames;
  $("status").textContent="Solving optical navigation";
  const selected=$("method").value, methods=selected==="both"?["dense","orb"]:[selected];
  try {
    const values=await Promise.all(methods.map(async key=>[key,await api("/api/frame",params(key),controller.signal)]));
    if(generation!==state.generation) return;
    state.packets=Object.fromEntries(values);render();
    $("status").textContent=values.every(([,p])=>p.origin==="recorded") ? "Recorded benchmark" : "Navigation complete";
  } catch(error) {
    if(error.name==="AbortError" || generation!==state.generation) return;
    $("error").textContent=error.message;$("error").hidden=false;$("status").textContent="Navigation unavailable";
    stop();
  }
}
function stop(){state.play=false;state.playback++;$("play").textContent="Play";}
function shift(n){$("frame").value=Math.max(0,Math.min(state.frames-1,+$("frame").value+n));return load();}
async function play(){
  const run=++state.playback;
  state.play=true;$("play").textContent="Pause";
  while(state.playback===run && state.play && +$("frame").value < state.frames-1){
    await shift(1);
    await new Promise(resolve=>setTimeout(resolve,500/Number($("speed").value)));
  }
  if(state.playback===run) stop();
}
async function init() {
  draw();state.setup=await api("/api/setup");
  option("source",state.setup.sources);option("variant",state.setup.variants);
  option("mode",state.setup.modes);option("method",[...state.setup.methods,"both"]);
  $("method").value="both";$("mode").value="tracking";
  trajectoryChoices();if(state.frames) basemap($("source").value);
  $("source").onchange=()=>{stop();trajectoryChoices();basemap($("source").value);load();};
  $("altitude").onchange=()=>{stop();chooseTrajectory();load();};
  $("trajectory").onchange=()=>{stop();$("frame").value=0;load();};
  for(const id of ["mode","method","variant","frame"]) $(id).onchange=()=>{stop();load();};
  $("prev").onclick=()=>{stop();shift(-1);};$("next").onclick=()=>{stop();shift(1);};
  $("play").onclick=()=>state.play?stop():play();
  if(state.frames) await load();
  else $("status").textContent="Install the observation subset to start";
}
init().catch(error=>{$("status").textContent=error.message;});
