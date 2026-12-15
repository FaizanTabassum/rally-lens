const $=s=>document.querySelector(s);
const video=$('video'),canvas=$('canvas'),ctx=canvas.getContext('2d');
const message=text=>$('#status').textContent=text;
const detector=new SwingDetector();
const personal=new PersonalTrainer(window.rallyModel);
const modelInfo=window.rallyModel?'Experimental · '+window.rallyModel.version+' · '+window.rallyModel.examples+' examples':'No personal model';
$('#personal').textContent=modelInfo;
const edges=[[11,12],[11,13],[13,15],[12,14],[14,16],[11,23],[12,24],[23,24],[23,25],[25,27],[24,26],[26,28],[27,31],[28,32]];
const colors=['#b8fe73','#87dceb'];
let runner,loading,run=0,stream,url,loop,counts,lastEvent;
const base='https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14';
const model='https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';

async function poseModel(){
  if(runner)return runner;
  const {FilesetResolver,PoseLandmarker}=await import(base+'/vision_bundle.mjs');
  const files=await FilesetResolver.forVisionTasks(base+'/wasm');
  runner=await PoseLandmarker.createFromOptions(files,{
    baseOptions:{modelAssetPath:model,delegate:'CPU'},runningMode:'VIDEO',numPoses:1
  });
  return runner;
}
function draw(pose){
  ctx.clearRect(0,0,canvas.width,canvas.height);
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
function stopPractice(){
  run++;cancelAnimationFrame(loop);video.onended=null;
  if(stream)stream.getTracks().forEach(t=>t.stop());stream=null;
  video.pause();video.srcObject=null;video.removeAttribute('src');video.load();
  if(url)URL.revokeObjectURL(url);url=null;
  draw(null);$('#stop').style.display='none';message('Practice stopped.');
}
window.stopPractice=stopPractice;
function refresh(){ $('#stats').textContent=Object.entries(counts).map(([k,v])=>k+' · '+v).join('\n') }
async function start(file){
  stopPractice();const id=run;
  counts={'Smash attempts':0,'Backhands':0,'Other swings':0};refresh();
  personal.samples=[];$('#personal').textContent=modelInfo;detector.reset();lastEvent='';$('#stop').style.display='block';
  let stage='model';
  try{
    message('Loading pose model. Internet access is required for model assets.');
    if(!loading)loading=poseModel().finally(()=>{loading=null});
    const engine=await loading;
    if(id!==run)return;
    stage=file?'video':'camera';
    if(file){url=URL.createObjectURL(file);video.src=url}
    else{
      message('Opening rear camera…');
      const media=await navigator.mediaDevices.getUserMedia({audio:false,video:{facingMode:{ideal:'environment'},width:{ideal:960},height:{ideal:540}}});
      if(id!==run){media.getTracks().forEach(t=>t.stop());return}
      stream=media;video.srcObject=stream;
    }
    await video.play();if(id!==run)return;
    video.onended=()=>{stopPractice();message('Video complete. Final counts are shown.')};
    let previous=-1;
    function tick(){
      if(run!==id)return;
      if(video.readyState>=2 && video.currentTime!==previous){
        previous=video.currentTime;
        if(canvas.width!==video.videoWidth || canvas.height!==video.videoHeight){
          canvas.width=video.videoWidth;canvas.height=video.videoHeight;
        }
        try{
          const poses=engine.detectForVideo(video,performance.now()).landmarks;
          const p=poses[0];draw(p);
          personal.observe(previous,p,$('#hand').value==='right'?'Right':'Left',canvas.width,canvas.height)
          const kind=detector.update(previous,p,$('#hand').value,canvas.width/canvas.height);
          if(kind){
            const guess=personal.predict(previous)
            $('#personal').textContent=modelInfo+' · '+(guess?guess+'?':'Uncertain')
            counts[kind]++;lastEvent=kind==='Smash attempts'?'Possible smash':kind==='Backhands'?'Possible backhand':'Swing';refresh()}
          message(p?'Tracking player'+(lastEvent?' · '+lastEvent:''):'Looking for a player · Keep the racket arm in view.');
        }catch(err){stopPractice();message('Pose tracking stopped: '+err.message);return}
      }
      loop=requestAnimationFrame(tick);
    }
    tick();
  }catch(err){
    if(run!==id)return;
    stopPractice();
    message(stage==='model'?'Model could not load. Check internet access and tap Start camera or open the video again.':
      stage==='camera'?'Camera could not start. Allow camera access and retry.':'Could not play this video. Try an MP4.');
  }
}
$('#camera').onclick=()=>start(null);
$('#file').onchange=e=>{const file=e.target.files[0];e.target.value='';if(file)start(file)};
$('#stop').onclick=stopPractice;$('#stop').style.display='none';
$('#hand').onchange=()=>detector.reset();
