const $=s=>document.querySelector(s);
const video=$('video'),canvas=$('canvas'),ctx=canvas.getContext('2d');
function message(text){
  const target=$('#live').hidden?$('#intro'):$('#status')
  if(target.textContent!==text)target.textContent=text
}
const hint=$('#intro').textContent;
try{if(localStorage.getItem('racketHand')==='left')$('#hand').value='left'}catch{}
function tracking(state){
  const label=$('#tracking')
  if(label.textContent!==state){
    label.textContent=state
    label.className=state.toLowerCase()
  }
}
function live(on,imported=false){
  tracking('Setup');$('#changePlayer').hidden=true
  if($('#live').hidden===on)window.DisplayMode?.cameraMode(on&&!imported);
  $('#live').hidden=!on;$('#home').hidden=on;video.hidden=true;
  $('#elapsed').textContent='0:00';$('#stop').textContent='Cancel';
}
const net=new StrokeNet(window.strokeWeights);
const lock=new PlayerLock();
const coach=new RecoveryCoach();
let detail,overview,retryCanvas,backupEngine,lastScan=-Infinity;
let match=null,until=-1,estimateUntil=-1;
// Match time follows the source. Pausing or watching at half speed never
// changes the real duration of a swing, interval or recovery window.
const now=()=>url?video.currentTime:performance.now()/1000;
let redraw=false,scaled=null,recordingBytes=0;
const seek=$('#seekVideo'),progress=$('#videoProgress'),toggle=$('#toggleVideo');
function position(){
  const t=video.currentTime
  $('#position').textContent=matchClock(t)+' / '+matchClock(video.duration)
  if(!match)seek.value=t
  progress.value=t
}
function playVideo(){
  const id=run
  video.play().catch(()=>{
    if(run===id&&url&&video.paused)message('Playback paused. Tap Play to continue.')
  })
}
function playbackState(){
  if(!url)return
  toggle.textContent=video.paused?'Play':'Pause'
  if(match&&video.paused)tracking('Paused')
}
toggle.onclick=()=>{if(video.paused)playVideo();else video.pause()}
const speed=$('#videoSpeed')
let intervals=0,span=0
speed.onchange=()=>{
  intervals=span=0
  if(url)video.playbackRate=speed.value==='auto' ? .5 : Number(speed.value)
}
// Measure the source time that elapsed during inference. Slow down before
// a busy phone starts skipping the entire racket motion between samples.
function pace(dt){
  if(speed.value!=='auto'||!match||video.paused||!(dt>0&&dt<1))return
  span+=dt
  if(++intervals<8)return
  if(span/intervals>.074&&video.playbackRate>.25)video.playbackRate=.25
  intervals=span=0
}
seek.oninput=()=>{
  if(!url||match)return
  video.pause()
  lock.clear();resetMotion();draw(null)
  video.currentTime=Math.min(Number(seek.value),Math.max(0,video.duration-.05))
  redraw=true
  position()
}
function openRecording(file,id){
  recordingBytes=file.size
  url=URL.createObjectURL(file)
  video.onplay=video.onpause=playbackState
  video.onerror=()=>{if(run===id)fail('Could not read this video. Try a locally saved H.264 MP4.')}
  video.onloadeddata=()=>{
    if(run!==id)return
    if(!video.videoWidth||!video.videoHeight||!Number.isFinite(video.duration)||video.duration<=0){
      fail('Choose a video with a playable picture and duration.');return
    }
    window.DisplayMode?.cameraMode(video.videoWidth>video.videoHeight)
    seek.max=progress.max=video.duration
    seek.hidden=false;progress.hidden=true
    speed.value='auto';speed.onchange()
    $('#transport').hidden=false
    video.hidden=false
    playbackState();position();redraw=true
  }
  video.onended=()=>{
    if(run!==id)return
    if(match)stopPractice()
    else {seek.value=0;seek.oninput()}
  }
  video.preload='auto'
  video.src=url
  video.load()
}
function fail(text){
  const partial=!!match
  stopPractice()
  if(partial)$('#saveNote').textContent='Analysis stopped early. '+text
  else {$('#homeTab').onclick();message(text)}
}

function resetMotion(samePlayer=false){
  coach.reset();
  net.clear();detector.reset(samePlayer);personal.samples=[];lastEvent='';until=-1;
  $('#personal').hidden=true;
}
function pauseTracking(t){
  // A dropped frame must not erase the half-second post-contact window.
  // Never bridge a lost identity or a gap longer than pose interpolation allows.
  if(!lock.target||t-lock.target.t>.2)resetMotion(!!lock.identity)
  else {
    if(lock.crossing){detector.clearFlight();coach.reset()}
    $('#personal').hidden=true
  }
}
$('#changePlayer').onclick=()=>{
  if(url){video.pause();redraw=true}
  lock.clear();resetMotion();$('#changePlayer').hidden=true
  message('Tap a player to track')
}
canvas.onclick=e=>{
  if(lock.identity)return
  if(!(stream||url)||video.hidden||video.seeking||!video.videoWidth)return;
  if(url){video.pause();redraw=true}
  else if(canvas.width!==video.videoWidth||canvas.height!==video.videoHeight)return;
  const r=canvas.getBoundingClientRect(),aspect=canvas.width/canvas.height;
  const h=Math.min(r.height,r.width/aspect);
  const x=(e.clientX-r.left-r.width/2)/h+aspect/2;
  const y=(e.clientY-r.top-r.height/2)/h+.5;
  if(x<0||x>aspect||y<0||y>1)return;
  if(lock.area&&!lock.inFocus(x,y)){
    lock.clear();resetMotion();
  }else if(lock.select(x,y)){
    coach.selection++;
    if(!match){
      match=new Match(now())
      window.replays.begin(match)
    }
    if(url){
      // No seeking mid-match. The replay buffer and classifier require increasing timestamps.
      seek.hidden=true;progress.hidden=false;playVideo()
    }
    $('#stop').textContent='End match';$('#changePlayer').hidden=false;
    resetMotion();
  }else if(!lock.target){
    lock.focusAt(x,y,canvas.width,canvas.height);
    detail??=document.createElement('canvas').getContext('2d',{willReadFrequently:true});
    detail.canvas.width=detail.canvas.height=lock.area.side;
    resetMotion();
  }
};
function trackFrame(engine,t,source=video){
  let input=source,pixels,thumbnail;
  const area=lock.area
  // Revisit the full court while the focus box is empty. One detector call per
  // frame. Keep sampling the same view through a possible three-frame return.
  const scan=area&&lock.lost&&(lock.returning?lock.returning.overview:t-lastScan>.55)
  if(area&&!scan){
    const {left,top,side}=area;
    detail??=document.createElement('canvas').getContext('2d',{willReadFrequently:true})
    if(detail.canvas.width!==side)detail.canvas.width=detail.canvas.height=side
    detail.drawImage(source,left,top,side,side,0,0,side,side);
    input=detail.canvas;
    pixels=detail.getImageData(0,0,side,side).data;
  }
  const poses=engine.detectForVideo(input,performance.now()).landmarks;
  if((!area||scan)&&(poses.length||url&&backupEngine&&lock.target)){
    overview??=document.createElement('canvas').getContext('2d',{willReadFrequently:true})
    const h=180,w=Math.round(h*canvas.width/canvas.height)
    if(overview.canvas.width!==w||overview.canvas.height!==h){
      overview.canvas.width=w;overview.canvas.height=h
    }
    overview.drawImage(source,0,0,w,h)
    thumbnail=overview.getImageData(0,0,w,h)
  }
  if(scan){lock.area=null;lastScan=t}
  let pose=lock.update(poses,t,canvas.width/canvas.height,pixels,thumbnail)
  // Only imported video has time for a second pass. Use an independent pose
  // engine so the moving crop cannot disturb the full-court motion history.
  if(!pose&&url&&backupEngine&&!scan&&lock.target&&!lock.crossing&&!lock.pending){
    // Short gaps in an existing zoom are usually one noisy wrist sample.
    // Avoid changing the crop for a single missed frame.
    const crop=(!area||t-lock.target.t>.145)&&lock.court?.search(t,canvas.width,canvas.height)
    if(crop){
      try{
        const {left,top,side}=crop
        retryCanvas??=document.createElement('canvas').getContext('2d')
        if(retryCanvas.canvas.width!==side)retryCanvas.canvas.width=retryCanvas.canvas.height=side
        retryCanvas.drawImage(source,left,top,side,side,0,0,side,side)
        const local=backupEngine.detectForVideo(retryCanvas.canvas,performance.now()).landmarks
        pose=lock.retry(local,crop,t,canvas.width,canvas.height,pixels,thumbnail)
      }catch{
        // A memory-constrained device can continue with the normal detector.
        backupEngine.close?.()
        backupEngine=null
      }
    }
  }
  if(scan){
    if(lock.returning)lock.returning.overview=true
    if(pose){
      if(lock.target.size<=.09)lock.moveFocus(lock.target.x,lock.target.y,canvas.width,canvas.height)
      resetMotion(true)
      // Resume swing detection only with pixels from the new crop.
      return {}
    }
    lock.area=area
  }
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

async function poseModel(backup=false){
  if(!backup&&runner)return runner;
  const {FilesetResolver,PoseLandmarker}=await import(base+'/vision_bundle.mjs');
  const files=await FilesetResolver.forVisionTasks(base+'/wasm');
  const modelRunner=await PoseLandmarker.createFromOptions(files,{
    baseOptions:{modelAssetPath:model,delegate:'CPU'},runningMode:'VIDEO',numPoses:backup?2:4
  });
  if(!backup)runner=modelRunner
  return modelRunner;
}
function draw(pose){
  ctx.clearRect(0,0,canvas.width,canvas.height);
  if(lock.area){
    const {left,top,side}=lock.area;
    ctx.strokeStyle='#87dceb';ctx.lineWidth=3;ctx.strokeRect(left,top,side,side);
  }
  for(const p of lock.people){
    if(lock.identity&&p.pose!==pose)continue;
    const selected=p.pose===pose,r=Math.max(13,canvas.height*.031);
    ctx.fillStyle=selected?'#54efbd':'#17221add';
    ctx.strokeStyle=selected?'#102016':'white';ctx.lineWidth=2;
    ctx.beginPath();ctx.arc(p.x*canvas.height,p.y*canvas.height,r,0,Math.PI*2);ctx.fill();ctx.stroke();
    ctx.fillStyle=ctx.strokeStyle;ctx.textAlign='center';ctx.textBaseline='middle';
    ctx.font='bold '+Math.floor(r*1.15)+'px sans-serif';
    ctx.fillText(String(p.number),p.x*canvas.height,p.y*canvas.height);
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
net.onResult=result=>{
  if(!match||match.results[result.index]!==result||result.selection!==coach.selection||!lock.target)return
  if(result.shot==='smash'&&match.suggestSmash(result))refresh()
  estimateUntil=video.currentTime+1.3
  $('#personal').hidden=false
  const estimate=match.reviewFirst?'Review after play':match.estimate(result)
  $('#personal').textContent='#'+(result.index+1)+' · '+estimate
}
function stopPractice(){
  net.drain()
  const completed=match?.finish(now());
  if(completed&&url){
    completed.videoStart=match.start
    if(!match.reviewFirst&&match.results.length&&match.results.every(r=>r.anchor)){
      if(match.results.some(r=>r.flightCue))completed.trails=match.results.map(r=>r.flightCue||null)
      completed.sourceBytes=recordingBytes
      completed.sourceDuration=video.duration
      completed.anchors=match.results.map(r=>[...r.anchor,r.top||null,!!r.serveMotion&&r.gap>=2.5])
    }
  }
  match=null;
  run++;cancelAnimationFrame(loop)
  video.onloadeddata=video.onended=video.onerror=video.onplay=video.onpause=null
  $('#transport').hidden=true;scaled=null;redraw=false
  video.playbackRate=1
  if(stream)stream.getTracks().forEach(t=>t.stop());stream=null;
  video.pause();video.srcObject=null;video.removeAttribute('src');video.load();
  if(url)URL.revokeObjectURL(url);url=null;
  backupEngine?.close?.();backupEngine=null
  detail=overview=retryCanvas=null;lastScan=-Infinity;lock.clear();resetMotion();draw(null);live(false);message(hint);
  $('#historyBtn').hidden=!hasReports;
  if(completed){window.replays.finish(completed);hasReports=true;window.saveMatch(completed)}
}
let hasReports=!$('#historyBtn').hidden;
window.stopPractice=stopPractice;
window.practiceBackground=()=>{
  if($('#live').hidden)return
  if(url)video.pause()
  else stopPractice()
}
function refresh(){ $('#stats').innerHTML=Object.entries({'Total swings':match?.events.length||0,...(match?.counts||Object.fromEntries(strokes.map(k=>[k,0])))}).map(([k,v])=>'<span>'+k+'</span><b>'+v+'</b>').join('') }
async function start(file=null){
  stopPractice();const id=run;
  detector.white=$('#trailColor').value==='white';
  refresh();$('#historyBtn').hidden=true;
  live(true,!!file);
  let stage='model';
  try{
    message(file?'Preparing video analysis…':'Preparing camera…');
    if(!loading)loading=poseModel().finally(()=>{loading=null});
    const engine=await loading;
    if(id!==run)return;
    net.background()
    if(file){
      stage='file'
      if(runner){
        message('Preparing player tracking…')
        const backup=await poseModel(true).catch(()=>null)
        if(id!==run){backup?.close?.();return}
        backupEngine=backup
      }
      message('Opening video…')
      openRecording(file,id)
    }else{
      stage='camera'
      message('Opening rear camera…')
      const media=await navigator.mediaDevices.getUserMedia({audio:false,video:{facingMode:{ideal:'environment'},width:{ideal:1280},height:{ideal:720}}})
      if(id!==run){media.getTracks().forEach(t=>t.stop());return}
      stream=media;video.srcObject=stream
      await video.play();if(id!==run)return;video.hidden=false
    }
    let previous=-1
    function tick(){
      if(run!==id)return
      if(!video.hidden&&!video.seeking&&video.readyState>=2&&(redraw||video.currentTime!==previous)){
        redraw=false
        if(url&&previous>=0)pace(video.currentTime-previous)
        previous=video.currentTime
        if(url)position()
        if(match)$('#elapsed').textContent=matchClock(now()-match.start)
        const scale=url?Math.min(1,1280/video.videoWidth,720/video.videoHeight):1
        const width=Math.round(video.videoWidth*scale),height=Math.round(video.videoHeight*scale)
        if(canvas.width!==width||canvas.height!==height){
          lock.resize(width,height);resetMotion()
          canvas.width=width;canvas.height=height
        }
        try{
          net.drain(previous);
          if(match)window.replays.capture(video,previous);
          // Match the live detector's working resolution even for 4K recordings.
          if(scale<1){
            scaled??=document.createElement('canvas').getContext('2d')
            if(scaled.canvas.width!==width||scaled.canvas.height!==height){
              scaled.canvas.width=width;scaled.canvas.height=height
            }
            scaled.drawImage(video,0,0,width,height)
          }
          const {pose:p,pixels}=trackFrame(engine,previous,scale<1?scaled.canvas:video);draw(p);
          tracking(!lock.identity?'Select player':url&&video.paused?'Paused':p?'Tracking':'Searching')
          if(!p){
            match?.frame(url?previous:now(),false);
            pauseTracking(previous);
            message(lock.identity?'Finding player '+lock.identity.number+' · Counting paused':
              lock.area?'Tap a number to track or outside the box to reset':
              url&&!match?'Choose a start time, then tap your player':'Tap a number to track or an unmarked player to focus');
          }else{
          net.observe(previous,p,canvas.width/canvas.height)
          net.step(previous)
          if(previous>estimateUntil)$('#personal').hidden=true
          personal.observe(previous,p,$('#hand').value==='right'?'Right':'Left',canvas.width,canvas.height)
          // A large change of scale between detectors can mimic a strike.
          // Let the main view confirm wrist movement after recovery.
          const kind=lock.retried?undefined:detector.update(previous,p,$('#hand').value,canvas.width/canvas.height,lock.area,pixels);
          if(url&&lock.area&&!lock.retried&&!match.reviewFirst)net.observeFlight(previous,detector,lock.target)
          if(lock.area)drawShuttle(detector.trail);
          match.frame(url?previous:now(),true,kind);
          if(kind){
            const guess=match.reviewFirst?undefined:personal.predict(previous)
            const gap=match.events.length<2?Infinity:match.events.at(-1)[0]-match.events.at(-2)[0]
            const result={index:match.events.length-1,selection:coach.selection,gap,reviewFirst:match.reviewFirst,hand:$('#hand').value,version:net.model.version}
            if(url&&!match.reviewFirst){
              const {x,y,size}=lock.target
              result.anchor=[x*canvas.height/canvas.width,y,size].map(v=>Math.round(v*10000)/10000)
            }
            result.serveMotion=detector.candidates.includes('Serves')
            match.results.push(result)
            if(detector.candidates.includes('Smash attempts'))match.suggestSmash(result)
            net.waiting.push({t:previous,result})
            window.replays.mark(previous,match.events.at(-1)[0],detector,guess,result)
            if(guess){estimateUntil=previous+.5;$('#personal').hidden=false;$('#personal').textContent='Model estimate · '+guess}
            until=previous+.85;lastEvent=result.possibleSmash?'Possible smash':kind==='Backhands'?'Possible backhand':'Swing';refresh()
          }else if(!lock.retried&&detector.followThrough&&match.suggestSmash(match.results.at(-1))){
            lastEvent='Possible smash';until=previous+.85;refresh()
          }
          if(!match.reviewFirst)
            coach.observe(previous,p,canvas.width/canvas.height,kind?match.results.at(-1):null);
          if(url&&lock.follow(canvas.width,canvas.height))detector.clearFlight()
          if(previous>=until&&lastEvent){lastEvent=''}
          message('Player '+lock.identity.number+(lock.redShoes?' · Red shoes · ':' · ')+(lastEvent?'#'+match.events.length+' '+lastEvent:
            p[$('#hand').value==='right'?16:15].visibility<.38?'Wrist hidden':'Ready · '+match.events.length+' swings'));
          }
        }catch(err){fail('Pose tracking stopped. '+err.message);return}
      }
      loop=requestAnimationFrame(tick);
    }
    tick();
  }catch(err){
    if(run!==id)return;
    fail(stage==='model'?'Pose model could not load. Check internet access and try again.':
      stage==='file'?'Could not open the recording. Choose another video.':
      'Camera could not start. Allow camera access in Android settings, then retry.');
  }
}
$('#camera').onclick=()=>window.replays.choose();
const videoFile=$('#videoFile')
$('#importVideo').onclick=()=>videoFile.click()
videoFile.onchange=()=>{
  const file=videoFile.files[0]
  videoFile.value=''
  if(!file)return
  if(file.size===0||file.type&&!file.type.startsWith('video/')){
    message('Choose a non-empty video file.');return
  }
  window.replays.choose(false,file)
}
$('#stop').onclick=stopPractice;
$('#hand').onchange=()=>{
  try{localStorage.setItem('racketHand',$('#hand').value)}catch{}
  resetMotion();
};

if(window.WristSessions){
  $('#wristBtn').hidden=false
  $('#wristBtn').onclick=()=>window.WristSessions.open()
}
