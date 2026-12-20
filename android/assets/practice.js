const $=s=>document.querySelector(s);
const video=$('video'),canvas=$('canvas'),ctx=canvas.getContext('2d');
const message=text=>$('#live').hidden?$('#intro').textContent=text:$('#status').textContent=text;
const hint=$('#intro').textContent;
try{if(localStorage.getItem('racketHand')==='left')$('#hand').value='left'}catch{}
function live(on){
  $('#live').hidden=!on;$('#home').hidden=on;video.hidden=true;
  $('#elapsed').textContent='0:00';$('#stop').textContent='Cancel';
}
const net=new StrokeNet(window.strokeWeights);
const lock=new PlayerLock();
let detail;
let match=null,until=-1,estimateUntil=-1;
const now=()=>performance.now()/1000;
function resetMotion(samePlayer=false){
  net.clear();detector.reset(samePlayer);personal.samples=[];lastEvent='';until=-1;
  $('#personal').hidden=true;
}
function pauseTracking(t){
  // A dropped frame must not erase the half-second post-contact window.
  // Never bridge a lost identity or a gap longer than pose interpolation allows.
  if(!lock.target||t-lock.target.t>.2)resetMotion(!!(lock.area&&lock.target))
  else {
    if(lock.crossing)detector.clearFlight()
    $('#personal').hidden=true
  }
}
canvas.onclick=e=>{
  if(!stream||!video.videoWidth||canvas.width!==video.videoWidth||canvas.height!==video.videoHeight)return;
  const r=canvas.getBoundingClientRect(),aspect=canvas.width/canvas.height;
  const h=Math.min(r.height,r.width/aspect);
  const x=(e.clientX-r.left-r.width/2)/h+aspect/2;
  const y=(e.clientY-r.top-r.height/2)/h+.5;
  if(x<0||x>aspect||y<0||y>1)return;
  if(lock.area&&!lock.inFocus(x,y)){
    lock.clear();resetMotion();
  }else if(lock.select(x,y)){
    if(!match){match=new Match(now());window.replays.begin(match)}
    $('#stop').textContent='End match';
    resetMotion();
  }else if(!lock.target){
    lock.focusAt(x,y,canvas.width,canvas.height);
    detail??=document.createElement('canvas').getContext('2d',{willReadFrequently:true});
    detail.canvas.width=detail.canvas.height=lock.area.side;
    resetMotion();
  }
};
function trackFrame(engine,t){
  let input=video,pixels;
  if(lock.area){
    const {left,top,side}=lock.area;
    detail.drawImage(video,left,top,side,side,0,0,side,side);
    input=detail.canvas;
    pixels=detail.getImageData(0,0,side,side).data;
  }
  const poses=engine.detectForVideo(input,performance.now()).landmarks;
  const pose=lock.update(poses,t,canvas.width/canvas.height,pixels);
  // A jump between track segments must never become a swing.
  if(lock.recovered)resetMotion(true);
  return {pose,pixels};
}
const detector=new SwingDetector();
const personal=new PersonalTrainer(window.rallyModel);
$('#personal').hidden=true;
const edges=[[11,12],[11,13],[13,15],[12,14],[14,16],[11,23],[12,24],[23,24],[23,25],[25,27],[24,26],[26,28],[27,31],[28,32]];
const colors=['#b8fe73','#87dceb'];
let runner,loading,run=0,stream,url,loop,lastEvent;
const base='https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14';
const model='https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';

async function poseModel(){
  if(runner)return runner;
  const {FilesetResolver,PoseLandmarker}=await import(base+'/vision_bundle.mjs');
  const files=await FilesetResolver.forVisionTasks(base+'/wasm');
  runner=await PoseLandmarker.createFromOptions(files,{
    baseOptions:{modelAssetPath:model,delegate:'CPU'},runningMode:'VIDEO',numPoses:4
  });
  return runner;
}
function draw(pose){
  ctx.clearRect(0,0,canvas.width,canvas.height);
  if(lock.area){
    const {left,top,side}=lock.area;
    ctx.strokeStyle='#87dceb';ctx.lineWidth=3;ctx.strokeRect(left,top,side,side);
  }
  for(const [i,p] of lock.people.entries()){
    const selected=p.pose===pose,r=Math.max(13,canvas.height*.031);
    ctx.fillStyle=selected?'#d5fb72':'#17221add';
    ctx.strokeStyle=selected?'#102016':'white';ctx.lineWidth=2;
    ctx.beginPath();ctx.arc(p.x*canvas.height,p.y*canvas.height,r,0,Math.PI*2);ctx.fill();ctx.stroke();
    ctx.fillStyle=ctx.strokeStyle;ctx.textAlign='center';ctx.textBaseline='middle';
    ctx.font='bold '+Math.floor(r*1.15)+'px sans-serif';
    ctx.fillText(selected?'✓':String(i+1),p.x*canvas.height,p.y*canvas.height);
  }
  if(!pose)return;
  const x=p=>p.x*canvas.width,y=p=>p.y*canvas.height;
  ctx.lineWidth=Math.max(3,canvas.width/220);ctx.lineCap='round';
  for(const [a,b] of edges){
    if(Math.min(pose[a].visibility,pose[b].visibility)<.55)continue;
    ctx.strokeStyle=colors[a%2];ctx.beginPath();ctx.moveTo(x(pose[a]),y(pose[a]));ctx.lineTo(x(pose[b]),y(pose[b]));ctx.stroke();
  }
  for(const i of [0,11,12,13,14,15,16,23,24,25,26,27,28]){
    if(pose[i].visibility<.55)continue;
    ctx.fillStyle='#fff';ctx.beginPath();ctx.arc(x(pose[i]),y(pose[i]),ctx.lineWidth*1.1,0,2*Math.PI);ctx.fill();
  }
}
function drawShuttle(path){
  if(path.length<2)return;
  const h=canvas.height,last=path.at(-1);
  ctx.strokeStyle='#ffcb42';ctx.lineWidth=Math.max(2,h/300);
  ctx.beginPath();ctx.moveTo(path[0].x*h,path[0].y*h);
  for(let i=1;i<path.length;i++)ctx.lineTo(path[i].x*h,path[i].y*h);
  ctx.stroke();
  ctx.beginPath();ctx.arc(last.x*h,last.y*h,h*.014,0,2*Math.PI);ctx.stroke();
}
function stopPractice(){
  const completed=match?.finish(now());match=null;
  run++;cancelAnimationFrame(loop);video.onended=null;
  if(stream)stream.getTracks().forEach(t=>t.stop());stream=null;
  video.pause();video.srcObject=null;video.removeAttribute('src');video.load();
  if(url)URL.revokeObjectURL(url);url=null;
  detail=null;lock.clear();resetMotion();draw(null);live(false);message(hint);
  $('#historyBtn').hidden=!hasReports;
  if(completed){window.replays.finish(completed);hasReports=true;window.saveMatch(completed)}
}
let hasReports=!$('#historyBtn').hidden;
window.stopPractice=stopPractice;
function refresh(){ $('#stats').innerHTML=Object.entries({'Total swings':match?.events.length||0,...(match?.counts||Object.fromEntries(strokes.map(k=>[k,0])))}).map(([k,v])=>'<span>'+k+'</span><b>'+v+'</b>').join('') }
async function start(){
  stopPractice();const id=run;
  refresh();$('#historyBtn').hidden=true;
  live(true);
  let stage='model';
  try{
    message('Preparing camera…');
    if(!loading)loading=poseModel().finally(()=>{loading=null});
    const engine=await loading;
    if(id!==run)return;
    stage='camera';
    message('Opening rear camera…');
    const media=await navigator.mediaDevices.getUserMedia({audio:false,video:{facingMode:{ideal:'environment'},width:{ideal:1280},height:{ideal:720}}});
    if(id!==run){media.getTracks().forEach(t=>t.stop());return}
    stream=media;video.srcObject=stream;
    await video.play();if(id!==run)return;video.hidden=false;
    let previous=-1;
    function tick(){
      if(run!==id)return;
      if(video.readyState>=2 && video.currentTime!==previous){
        previous=video.currentTime;
        if(match)$('#elapsed').textContent=matchClock(now()-match.start);
        if(canvas.width!==video.videoWidth || canvas.height!==video.videoHeight){
          lock.clear();resetMotion();
          canvas.width=video.videoWidth;canvas.height=video.videoHeight;
        }
        try{
          if(match)window.replays.capture(video,previous);
          const {pose:p,pixels}=trackFrame(engine,previous);draw(p);
          if(!p){
            match?.frame(now(),false);
            pauseTracking(previous);
            message(lock.target?'Target obscured · Counting paused':
              lock.area?(lock.lost?'Lock lost · ':'')+'Tap a number to track or outside the box to reset':
              lock.lost?'Lock lost · Tap your player again':'Tap a number to track or an unmarked player to focus');
          }else{
          net.observe(previous,p,canvas.width/canvas.height)
          const pending=net.waiting[0]
          net.step(previous)
          if(previous>estimateUntil)$('#personal').hidden=true
          if(pending?.result.shot){
            estimateUntil=previous+1.3
            $('#personal').hidden=false
            $('#personal').textContent='#'+(pending.result.index+1)+' · '+(match.reviewFirst?'Review after play':pending.result.shot)
          }
          personal.observe(previous,p,$('#hand').value==='right'?'Right':'Left',canvas.width,canvas.height)
          const kind=detector.update(previous,p,$('#hand').value,canvas.width/canvas.height,lock.area,pixels);
          if(lock.area)drawShuttle(detector.trail);
          match.frame(now(),true,kind);
          if(kind){
            const guess=match.reviewFirst?undefined:personal.predict(previous)
            const gap=match.events.length<2?Infinity:match.events.at(-1)[0]-match.events.at(-2)[0]
            const result={index:match.events.length-1,gap,reviewFirst:match.reviewFirst,hand:$('#hand').value,version:net.model.version}
            match.results.push(result)
            net.waiting.push({t:previous,result})
            window.replays.mark(previous,match.events.at(-1)[0],detector,guess,result)
            if(guess){estimateUntil=previous+.5;$('#personal').hidden=false;$('#personal').textContent='Model estimate · '+guess}
            until=previous+.85;lastEvent=kind==='Smash attempts'?'Possible smash':kind==='Backhands'?'Possible backhand':'Swing';refresh()}
          if(previous>=until&&lastEvent){lastEvent=''}
          message((lock.redShoes?'Locked · Red shoes · ':'Locked · ')+(lastEvent?'#'+match.events.length+' '+lastEvent:
            p[$('#hand').value==='right'?16:15].visibility<.38?'Wrist hidden':'Ready · '+match.events.length+' swings'));
          }
        }catch(err){stopPractice();message('Pose tracking stopped: '+err.message);return}
      }
      loop=requestAnimationFrame(tick);
    }
    tick();
  }catch(err){
    if(run!==id)return;
    stopPractice();
    message(stage==='model'?'Pose model could not load. Check internet access, then tap Start camera again.':
      'Camera could not start. Allow camera access in Android settings, then retry.');
  }
}
$('#camera').onclick=window.replays.choose;
$('#stop').onclick=stopPractice;
$('#hand').onchange=()=>{
  try{localStorage.setItem('racketHand',$('#hand').value)}catch{}
  resetMotion();
};

if(window.WristSessions){
  $('#wristBtn').hidden=false
  $('#wristBtn').onclick=()=>window.WristSessions.open()
}
