"use strict";
const FRAME_HOLD_MS = 2500;
const $ = id => document.getElementById(id);
const state = { setup: null, frames: 0, generation: 0, playback:0, play: false, packets: {},
  basemap: null, texture: null, run:"", camera:{lon:null,lat:0,zoom:1} };
const colors = { truth:"#efbb78", dense:"#84dcc3", orb:"#a5b9ee", failed:"#f29d92" };
const names = {MI:"Multiband Imager",TC:"Terrain Camera",original:"Original",motion_blur:"Motion blur",
  clahe:"CLAHE",lost:"Lost in space",tracking:"Trajectory tracking",dense:"Dense",orb:"ORB",both:"Compare both",
  south:"South",north:"North",equatorial:"Equatorial"};
const degrees = a => a*Math.PI/180;
const latitudeLabel = (value, precision=1) => Math.abs(value).toFixed(precision) + "°" +
  (value > 0 ? "N" : value < 0 ? "S" : "");
const wrap = a => ((a%360)+360)%360;
const relative = (a,b) => wrap(a-b+180)-180;
const clamp = (value,low,high) => Math.max(low,Math.min(high,value));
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
function availableScenarios() {
  return state.setup.trajectories.filter(t=>t.source===$("source").value && t.modes.includes($("mode").value));
}
function trajectoryChoices() {
  const available = availableScenarios();
  option("altitude",[...new Set(available.map(t=>t.altitude))], v=>v+" km");
  chooseTrajectory();
}
function chooseTrajectory() {
  const available = availableScenarios().filter(t=>t.altitude===+$("altitude").value);
  option("trajectory",available.map(t=>t.id), id=>{
    const track=available.find(item=>item.id===id);
    const span=latitudeLabel(track.start_latitude)+" to "+latitudeLabel(track.end_latitude);
    if (!track.region) return span;
    return names[track.region]+" · "+(track.modes[0]==="lost"?track.frames+" sites":span);
  });
  selectScenario();
}
function scenario() {
  return availableScenarios().find(t=>t.id===$("trajectory").value);
}
function selectScenario() {
  const item = scenario();
  state.frames = item?.frames ?? 0;
  $("frame").max = Math.max(0,state.frames-1);
  $("frame").value = 0;
  $("run").disabled = !state.frames;
  const native = item?.camera_width ?? 2048;
  const widths = state.setup.processing_widths.filter(w=>native>=w && native%w===0);
  const previous = $("binning").value;
  option("binning",widths,w=>`${native/w}×${native/w} · ${w} px`);
  if (!widths.map(String).includes(previous)) {
    $("binning").value=widths.includes(state.setup.processing_width)?state.setup.processing_width:widths[0];
  }
  updateExecution();
  state.packets={};
  recenter();
}
function updateExecution() {
  const playback = scenario()?.recorded && state.setup.replay_widths.includes(+$("binning").value);
  $("execution").querySelector('[value="replay"]').disabled=!playback;
  if(!playback) $("execution").value="live";
}
function params(method) {
  return {source:$("source").value,trajectory:$("trajectory").value,variant:$("variant").value,
    mode:$("mode").value,frame:$("frame").value,width:$("binning").value,
    execution:$("execution").value,run:state.run,method};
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
function mapMarker(ctx,position,kind) {
  if(!position) return;
  const [x,y]=position;
  ctx.beginPath();
  if(kind==="dense") {
    ctx.arc(x,y,15,0,2*Math.PI);
  } else if(kind==="orb") {
    ctx.moveTo(x,y-10);ctx.lineTo(x+10,y);ctx.lineTo(x,y+10);ctx.lineTo(x-10,y);
    ctx.closePath();
  } else {
    ctx.moveTo(x-4,y);ctx.lineTo(x+4,y);
    ctx.moveTo(x,y-4);ctx.lineTo(x,y+4);
  }
  ctx.strokeStyle="#0e1720";ctx.lineWidth=5;ctx.stroke();
  ctx.strokeStyle=colors[kind];ctx.lineWidth=2.2;ctx.stroke();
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
function mapPosition(truth) {
  const {lon,lat,zoom}=state.camera;
  return {lon:lon??truth?.lon??0, lat:lon===null?(zoom>1?truth?.lat??0:0):lat};
}
function corridor(truth) {
  const {zoom,lon}=state.camera, centre=mapPosition(truth);
  const span=360/zoom, height=20/zoom;
  return {west:(lon===null&&zoom===1?180:centre.lon)-span/2, span, height,
    north:clamp(centre.lat,-10+height/2,10-height/2)+height/2};
}
const disk=document.createElement("canvas");
function globe(ctx, centre, x0, y0, r) {
  const {width:w,height:h}=ctx.canvas;
  const tilt=degrees(centre.lat), sinTilt=Math.sin(tilt), cosTilt=Math.cos(tilt);
  const project=(lon,lat)=>{
    const dl=degrees(relative(lon,centre.lon)), phi=degrees(lat);
    const z=Math.cos(phi)*Math.cos(dl), s=Math.sin(phi);
    return cosTilt*z+sinTilt*s<0 ? null :
      [x0+r*Math.cos(phi)*Math.sin(dl),y0-r*(cosTilt*s-sinTilt*z)];
  };
  const left=Math.max(0,Math.floor(x0-r)), top=Math.max(0,Math.floor(y0-r));
  disk.width=Math.min(w,Math.ceil(x0+r))-left;
  disk.height=Math.min(h,Math.ceil(y0+r))-top;
  const dc=disk.getContext("2d"), pixels=dc.createImageData(disk.width,disk.height);
  const tex=state.texture;
  for(let j=0;j<disk.height;j++) for(let i=0;i<disk.width;i++){
    const u=(left+i-x0)/r,v=(y0-top-j)/r,d=u*u+v*v,k=(j*disk.width+i)*4;
    if(d>1) continue;
    const z=Math.sqrt(1-d);
    const phi=Math.asin(clamp(v*cosTilt+z*sinTilt,-1,1))*180/Math.PI;
    const lon=wrap(centre.lon+Math.atan2(u,z*cosTilt-v*sinTilt)*180/Math.PI);
    const sy=tex ? Math.floor((10-phi)*tex.height/20) : -1;
    const source=tex && sy>=0 && sy<tex.height ? tex.data[(sy*tex.width+Math.floor(lon*tex.width/360))*4] : null;
    const light=.62+.38*z;
    pixels.data[k]=(source ?? 35)*light;
    pixels.data[k+1]=(source ?? 49)*light;
    pixels.data[k+2]=(source ?? 67)*light;
    pixels.data[k+3]=255;
  }
  dc.putImageData(pixels,0,0);ctx.drawImage(disk,left,top);
  ctx.strokeStyle="#78939e";ctx.lineWidth=1;ctx.beginPath();ctx.arc(x0,y0,r,0,2*Math.PI);ctx.stroke();
  return project;
}
function corridorMap(sc, truth) {
  const strip=sc.canvas, plotHeight=strip.height-37;
  const {west,span,north,height}=corridor(truth);
  sc.fillStyle="#121c26";sc.fillRect(0,0,strip.width,strip.height);
  if(state.basemap){
    const image=state.basemap;
    sc.globalAlpha=.72;
    for(let turn=Math.floor(west/360);turn<=Math.floor((west+span)/360);turn++){
      const start=Math.max(west,turn*360), end=Math.min(west+span,(turn+1)*360);
      if(end<=start) continue;
      sc.drawImage(image,(start-turn*360)*image.width/360,(10-north)*image.height/20,
        (end-start)*image.width/360,height*image.height/20,
        (start-west)*strip.width/span,19,(end-start)*strip.width/span,plotHeight);
    }
    sc.globalAlpha=1;
  }
  sc.fillStyle="#e3b786";sc.font="11px monospace";
  sc.fillText("EQUATORIAL CORRIDOR   /   "+state.camera.zoom.toFixed(1)+"×",7,13);
  const step=span>180?60:span>90?30:span>45?15:span>22?10:5;
  for(let lon=Math.ceil(west/step)*step;lon<west+span;lon+=step) {
    sc.fillText(wrap(lon)+"°",Math.min(strip.width-32,(lon-west)/span*strip.width+4),strip.height-5);
  }
  const centre=west+span/2;
  return (lon,lat)=>[(.5+relative(lon,centre)/span)*strip.width,19+(north-lat)/height*plotHeight];
}
function draw() {
  const entries = Object.entries(state.packets);
  const packet = entries[0]?.[1];
  const truth = packet?.truth;
  const centre=mapPosition(truth);
  const moon=$("moon"), ctx=moon.getContext("2d"), w=moon.width,h=moon.height;
  const x0=w*.5,y0=h*.51,r=Math.min(h*.394,w*.29)*state.camera.zoom;
  astrolabe(ctx,x0,y0,r);
  const project=globe(ctx,centre,x0,y0,r);
  for(const lat of [-60,-30,-10,0,10,30,60]){
    const line=Array.from({length:61},(_,i)=>({lon:centre.lon-90+i*3,lat}));
    const corridor=Math.abs(lat)===10;
    plotLine(ctx,line,project,corridor?"#d9b485a2":"#86a4a958",corridor?[4,4]:[2,7]);
  }
  for(const offset of [-60,-30,0,30,60]){
    const line=Array.from({length:59},(_,i)=>({lon:centre.lon+offset,lat:-87+i*3}));
    plotLine(ctx,line,project,"#86a4a954",[2,7]);
  }
  ctx.fillStyle="#d7b283";ctx.font="11px monospace";
  ctx.fillText("ORTHOGRAPHIC",21,27);
  ctx.fillStyle="#a9bbbd";ctx.fillText("NORTH UP",21,44);
  ctx.fillText("GROUND TRACK & FOOTPRINT",21,h-22);
  const sc=$("strip").getContext("2d"), grid=corridorMap(sc,truth);
  if(!packet) return;
  const frame=packet.frame_index, tracking=$("mode").value==="tracking";
  for(const [c,projection] of [[ctx,project],[sc,grid]]) {
    if(c===sc) {
      c.save();c.beginPath();c.rect(0,19,c.canvas.width,c.canvas.height-37);c.clip();
    }
    if(tracking) {
      plotLine(c,packet.track.slice(0,frame+1),projection,colors.truth);
      plotLine(c,packet.track.slice(frame),projection,colors.truth,[4,6]);
    } else {
      packet.track.forEach(site=>dot(c,projection(site.lon,site.lat),colors.truth,2));
    }
    plotLine(c,truth.footprint.map(([lon,lat])=>({lon,lat})),projection,colors.truth);
    for(const [method,data] of entries){
      if(tracking) plotLine(c,data.track.map(t=>t.pose),projection,colors[method]);
      data.track.slice(0,frame+1).filter(t=>t.status === "rejected").forEach(t=>dot(c,projection(t.lon,t.lat),colors.failed,3));
    }
    for(const [method,{result}] of entries) {
      if(result.pose) mapMarker(c,projection(result.pose.lon,result.pose.lat),method);
    }
    mapMarker(c,projection(truth.lon,truth.lat),"truth");
    if(c===sc) c.restore();
  }
}
let drawRequest;
function requestDraw(){
  if(drawRequest!==undefined) return;
  drawRequest=requestAnimationFrame(()=>{drawRequest=undefined;draw();});
}
function zoom(factor){
  state.camera.zoom=clamp(state.camera.zoom*factor,1,12);
  requestDraw();
}
function recenter(){
  state.camera={lon:null,lat:0,zoom:1};
  requestDraw();
}
function mapControls(){
  $("zoom-in").onclick=()=>zoom(1.5);
  $("zoom-out").onclick=()=>zoom(1/1.5);
  $("recenter").onclick=recenter;
  const currentTruth=()=>Object.values(state.packets)[0]?.truth;
  for(const canvas of [$("moon"),$("strip")]){
    let drag;
    function move(dx,dy){
      const {width,height}=canvas.getBoundingClientRect();
      const truth=currentTruth(), view=mapPosition(truth), strip=canvas.id==="strip";
      const {west,span,height:latitudeSpan}=corridor(truth);
      const lon=strip ? west+span/2 : view.lon;
      const lat=strip ? clamp(view.lat,-10+latitudeSpan/2,10-latitudeSpan/2) : view.lat;
      state.camera.lon=wrap(lon-dx/width*(strip?span:270/state.camera.zoom));
      state.camera.lat=clamp(lat+dy/height*(strip?latitudeSpan*1.42:140/state.camera.zoom),-10,10);
      requestDraw();
    }
    canvas.addEventListener("wheel",event=>{
      event.preventDefault();zoom(event.deltaY<0?1.18:1/1.18);
    },{passive:false});
    canvas.addEventListener("pointerdown",event=>{
      if(event.button!==0 || drag) return;
      drag={id:event.pointerId,x:event.clientX,y:event.clientY};
      canvas.setPointerCapture(drag.id);
    });
    canvas.addEventListener("pointermove",event=>{
      if(drag?.id!==event.pointerId) return;
      move(event.clientX-drag.x,event.clientY-drag.y);
      drag.x=event.clientX;drag.y=event.clientY;
    });
    canvas.addEventListener("lostpointercapture",()=>{drag=undefined;});
    canvas.addEventListener("keydown",event=>{
      const offsets={ArrowLeft:[24,0],ArrowRight:[-24,0],ArrowUp:[0,24],ArrowDown:[0,-24]};
      if(event.key in offsets) move(...offsets[event.key]);
      else if(event.key==="+" || event.key==="=") zoom(1.5);
      else if(event.key==="-") zoom(1/1.5);
      else if(event.key==="Home") recenter();
      else return;
      event.preventDefault();
    });
  }
}
function imageView(label,url,overlays=[],dimensions=null) {
  const fig=document.createElement("figure"), square=document.createElement("div"), caption=document.createElement("figcaption");
  caption.textContent=label;
  if(dimensions) {
    const size=document.createElement("small");
    size.textContent=dimensions.join(" × ")+" px";
    caption.append(size);
  }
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
function updateFixLegend(methods, pending=false) {
  for(const method of ["dense","orb"]) {
    const label=$(method+"-fix"), result=state.packets[method]?.result;
    label.hidden=!methods.includes(method);
    label.textContent=names[method]+" · "+(result ? (result.pose ? "fix" : "no fix") :
      pending ? "waiting" : "unavailable");
  }
}
function render() {
  draw();
  const entries=Object.entries(state.packets), current=entries[0]?.[1];
  if(!current) return;
  const {truth}=current;
  $("coordinate").textContent=number(truth.lon,"° E",3)+"  /  "+latitudeLabel(truth.lat,3);
  $("frame-name").textContent=truth.id;
  const w=current.processing_width;
  $("views").replaceChildren(imageView("Observation","/api/image?"+new URLSearchParams(params(entries[0][0])),
    entries.map(([key,p])=>[p.result.matched_xy.map(([x,y])=>[x/w,y/w]),colors[key]]),[w,w]));
  for(const [key,p] of entries) $("views").append(imageView(names[key]+" reference",
    p.reference_available ? "/api/reference?"+new URLSearchParams(params(key)):null,
    [[p.reference_xy,colors[key]]],p.reference_size));
  const lines = [
    ["Outcome",p=>p.result.status==="successful" ? "Accepted" : "Rejected"],
    ["Search",p=>p.result.method==="local" ? "Four panels" : p.result.method==="reacquisition" ? "Reacquisition" : "Global"],
    ["Estimated longitude",p=>number(p.result.pose?.lon,"° E",4)],
    ["Estimated latitude",p=>number(p.result.pose?.lat,"°",4)],
    ["Estimated altitude",p=>number(p.result.pose?.altitude_km," km",2)],
    ["Surface error",p=>number(p.error_km," km",4)],
    ["Query elapsed",p=>number(p.result.metrics.total_ms/1000," s")],
    ["Peak RAM",p=>memory(p.result.metrics.peak_rss_bytes)],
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
let controller, frameReady;
function load(runLive=false) {
  frameReady=loadFrame(runLive);
  return frameReady;
}
async function loadFrame(runLive) {
  const generation=++state.generation;
  controller?.abort();
  if(!state.frames) {
    updateFixLegend([]);
    return;
  }
  controller=new AbortController();
  $("error").hidden=true;
  $("frame-label").textContent="Frame "+(1+Number($("frame").value))+" of "+state.frames;
  const live=$("execution").value==="live";
  const waiting=live && $("mode").value==="lost" && !runLive;
  $("status").textContent=waiting?"Click Run live to match this frame":
    live?"Running matchers…":"Loading recorded benchmark…";
  const selected=$("method").value, methods=selected==="both"?["dense","orb"]:[selected];
  const width=+$("binning").value;
  state.packets={};
  updateFixLegend(waiting?[]:methods,true);
  $("frame-name").textContent="—";
  $("telemetry").replaceChildren();
  $("views").replaceChildren(imageView("Observation","/api/image?"+new URLSearchParams(params(methods[0])),[],[width,width]));
  if(waiting){
    requestDraw();
    return;
  }
  const results=await Promise.allSettled(methods.map(async key=>{
    const packet=await api("/api/frame",params(key),controller.signal);
    if(generation!==state.generation) return;
    state.packets[key]=packet;
    state.packets=Object.fromEntries(methods.filter(method=>state.packets[method]).map(method=>[method,state.packets[method]]));
    updateFixLegend(methods,true);
    render();
  }));
  if(generation!==state.generation) return;
  updateFixLegend(methods);
  const failures=results.filter(result=>result.status==="rejected" && result.reason.name!=="AbortError");
  if(failures.length){
    $("error").textContent=failures.map(result=>result.reason.message).join(" · ");
    $("error").hidden=false;
    $("status").textContent=Object.keys(state.packets).length?"Some matchers unavailable":"Navigation unavailable";
    stop();
  } else {
    $("status").textContent=live?"Live run complete":"Recorded benchmark";
  }
}
function stop(){state.play=false;state.playback++;$("play").textContent="Play";}
function shift(n){$("frame").value=Math.max(0,Math.min(state.frames-1,+$("frame").value+n));return load();}
async function play(){
  const run=++state.playback;
  state.play=true;$("play").textContent="Pause";
  await frameReady;
  while(state.playback===run && state.play && +$("frame").value < state.frames-1){
    await new Promise(resolve=>setTimeout(resolve,FRAME_HOLD_MS/Number($("speed").value)));
    if(state.playback!==run || !state.play) break;
    await shift(1);
  }
  if(state.playback===run) stop();
}
async function init() {
  draw();mapControls();state.setup=await api("/api/setup");
  option("source",state.setup.sources);option("variant",state.setup.variants);
  option("mode",state.setup.modes);option("method",[...state.setup.methods,"both"]);
  if(state.setup.sources.includes("TC")) $("source").value="TC";
  $("method").value="both";$("mode").value="lost";
  state.run=newRun();
  trajectoryChoices();if(state.frames) basemap($("source").value);
  $("source").onchange=()=>{stop();trajectoryChoices();basemap($("source").value);load();};
  $("mode").onchange=()=>{stop();trajectoryChoices();load();};
  $("altitude").onchange=()=>{stop();chooseTrajectory();load();};
  $("trajectory").onchange=()=>{stop();selectScenario();load();};
  $("binning").onchange=()=>{stop();updateExecution();load();};
  $("run").onclick=()=>{stop();$("execution").value="live";state.run=newRun();load(true);};
  for(const id of ["execution","method","variant","frame"]) $(id).onchange=()=>{stop();load();};
  $("prev").onclick=()=>{stop();shift(-1);};$("next").onclick=()=>{stop();shift(1);};
  $("play").onclick=()=>state.play?stop():play();
  if(state.frames) await load();
  else $("status").textContent="Install the observation subset to start";
}
const newRun=()=>Date.now().toString(36)+"-"+Math.random().toString(36).slice(2);
init().catch(error=>{$("status").textContent=error.message;});
