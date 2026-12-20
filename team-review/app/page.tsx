'use client'
import {useEffect,useState,useRef} from 'react'
type Job={video:string|null,total:number,last:number}
const choices=['Smash','Drop','Clear','Lift','Drive','Net shot','Push','Block','Net kill','Serve','Pickup','No hit','Hit']
const clock=(n:number)=>Math.floor(n/60)+':'+(n%60).toFixed(1).padStart(4,'0')
function Court(){return <svg viewBox="0 0 520 360" aria-hidden="true">
<defs><linearGradient id="floor" x2="0" y2="1"><stop stopColor="#0c736c"/><stop offset="1" stopColor="#104749"/></linearGradient><pattern id="mesh" width="7" height="7" patternUnits="userSpaceOnUse"><path d="M0 7V0H7" stroke="#82cfc1" fill="none"/></pattern></defs>
<path fill="url(#floor)" d="M155 38H365L498 327H22Z"/>
<g stroke="#96d5c6" strokeWidth="2" fill="none"><path d="M155 38H365L498 327H22ZM177 38 70 327M343 38 450 327M147 56H373M134 84H386M86 188H434M41 286H479M260 38V84M260 188V327"/></g>
<ellipse cx="198" cy="247" rx="36" ry="9" fill="#082a31"/><ellipse cx="302" cy="81" rx="22" ry="5" fill="#083334"/>
<g fill="none" strokeLinecap="round" strokeLinejoin="round"><g stroke="#c3e5e3" strokeWidth="7"><path d="m282 80 16-20 21 19m-21-19 5-22m-21 13 21-13 16 10"/><circle cx="305" cy="26" r="6" fill="#c3e5e3"/></g>
<path d="M90 140V108H430V140" stroke="#ecfff9" strokeWidth="4"/><path fill="url(#mesh)" d="M90 108H430V136H90Z"/>
<g stroke="#d8ff65" strokeWidth="12"><path d="m165 248 19-33 20-20 13 19 18 27m-31-46-10-40m-34 24 34-24 32 6 24-31"/><circle cx="190" cy="132" r="10" fill="#d8ff65"/></g>
<g stroke="#d8ff65" strokeWidth="4"><path d="m250 130 14-22"/><ellipse cx="273" cy="94" rx="11" ry="17" transform="rotate(35 273 94)"/></g>
<path d="M270 68Q206 6 87 68" stroke="#e6fbf9" strokeDasharray="4 8" strokeWidth="2"/>
</g><circle cx="270" cy="68" r="5" fill="white"/></svg>}
export default function Page(){
 const [job,setJob]=useState<Job>({video:null,total:0,last:0}),[busy,setBusy]=useState(false),[error,err]=useState(''),[loaded,ready]=useState(false),[stamp,mark]=useState<number|null>(null),[person,select]=useState(''),[hand,h]=useState('Unknown'),[view,v]=useState('Unknown'),[saved,note]=useState(''),[empty,end]=useState(false),[bad,blocked]=useState(false),[retry,setRetry]=useState(false)
 const key=useRef(''),player=useRef<any>(null),lock=useRef(false),box=useRef<HTMLDivElement>(null)
 async function send(action:string,fields:Record<string,unknown>={}){
  if(lock.current)return
  lock.current=true;setBusy(true);err('')
  try{
   const body={key:key.current,action,...fields}
   if(action==='save')localStorage.setItem('rl-pending',JSON.stringify(body))
   const res=await fetch('/api/review',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})
   const data=await res.json() as Job & {error?:string}
   if(!res.ok){if(res.status===409){localStorage.removeItem('rl-pending');setRetry(false)}throw Error(data.error||'Could not connect. Try again.')}
   setJob(data);end(action==='claim'&&!data.video)
   if(action==='save'){
    localStorage.removeItem('rl-pending');setRetry(false);note('Saved · '+fields.shot+' at '+clock(Number(fields.ms)/1000))
    mark(null);select('');player.current?.playVideo?.()
   }
   if(action==='claim'||action==='finish'||action==='blocked'){mark(null);select('');h('Unknown');v('Unknown');note('')}
  }catch(e){err(e instanceof Error?e.message:'Try again.');if(action==='save')setRetry(true)}
  finally{lock.current=false;setBusy(false)}
 }
 function again(){const b=localStorage.getItem('rl-pending');if(b)send('save',JSON.parse(b))}
 useEffect(()=>{
  try{
   key.current=localStorage.getItem('rl-key')||Array.from(crypto.getRandomValues(new Uint8Array(32)),x=>x.toString(16).padStart(2,'0')).join('')
   localStorage.setItem('rl-key',key.current)
   if(localStorage.getItem('rl-pending'))again();else send('status')
  }catch{err('Allow browser storage to keep your assignment.')}
 },[])
 useEffect(()=>{
  if(!job.video||!box.current)return
  ready(false);blocked(false)
  let live=true
  const root=box.current, node=document.createElement('div');root.replaceChildren(node)
  const win=window as any
  function open(){
   if(!live)return
   player.current=new win.YT.Player(node,{videoId:job.video,playerVars:{playsinline:1,start:Math.floor(job.last/1000),rel:0},events:{
    onReady:()=>{if(live)ready(true)},onError:()=>{if(live)blocked(true)},
    onStateChange:(e:any)=>{if(live&&e.data===0)note('Video ended. Finish when your last shot is saved.')}
   }})
  }
  if(win.YT?.Player)open()
  else{win.onYouTubeIframeAPIReady=open;const s=document.createElement('script');s.src='https://www.youtube.com/iframe_api';s.onerror=()=>blocked(true);document.head.appendChild(s)}
  const timer=setInterval(()=>{if(!document.hidden&&!localStorage.getItem('rl-pending'))send('pulse',{video:job.video})},240000)
  return ()=>{live=false;clearInterval(timer);player.current?.destroy?.();player.current=null}
 },[job.video])
 useEffect(()=>{const online=()=>{if(localStorage.getItem('rl-pending'))again()};window.addEventListener('online',online);return()=>window.removeEventListener('online',online)},[])
 function freeze(){player.current.pauseVideo();mark(Math.round(player.current.getCurrentTime()*10)*100);select('')}
 function step(d:number){const ms=Math.max(0,Math.min(player.current.getDuration()*1000,(stamp||0)+d));mark(Math.round(ms));player.current.seekTo(ms/1000,true);player.current.pauseVideo()}
 return <main><header><strong><i>◈</i> Rally Lens</strong><span>Team review</span><b>{job.total} saved</b></header>
 {error&&<p role="alert">{error} {retry&&<button disabled={busy} onClick={again}>Retry save</button>}</p>}
 {!job.video?<section className="hero"><article><small>BADMINTON · SINGLES</small><h1>Spot the shot.</h1><p>Help train Rally Lens. Claim a video, pause when the racket meets the shuttle and label the shot.</p>
 {empty?<h2>All videos are taken. Thanks for helping!</h2>:<button className="primary" disabled={busy||retry} onClick={()=>send('claim')}>{busy?'Checking queue…':'Get my video'}</button>}
 <p className="fine">Your labels save automatically. Return in this browser to continue. Unmarked videos are released after 30 minutes of inactivity.</p></article>
 <div className="art"><Court/></div></section>:
 <section className="desk"><article><small>YOUR VIDEO · SINGLES</small><h2>Pause at racket contact</h2>
 <div className="screen" ref={box}/>
 {bad&&<p>This video could not play here. Check your connection or choose another video.</p>}
 <div className="bar">{stamp===null?<button className="primary" disabled={!loaded||busy||retry} onClick={freeze}>Mark this moment</button>:<>
 <button disabled={busy||retry} onClick={()=>step(-100)}>−0.1 s</button><b>{clock(stamp/1000)}</b><button disabled={busy||retry} onClick={()=>step(100)}>+0.1 s</button><button disabled={busy||retry} onClick={()=>{mark(null);select('');player.current.playVideo()}}>Cancel</button></>}</div>
 <p role="status">{busy?'Connecting…':saved||'Play the video. Skip replays and unclear shots.'}</p>
 <button className="link" disabled={busy||retry} onClick={()=>{if(confirm('Close this video permanently? Only saved shots will be kept.'))send(bad?'blocked':'finish',{video:job.video})}}>{bad?'Retire unavailable video':'Finish video'}</button></article>
 <aside><h2>Who hit the shuttle?</h2><p className="fine">Select by screen position at the marked moment.</p>
 <fieldset disabled={stamp===null||busy||retry}><div className="pair">{['Near','Far','Left','Right'].map(p=><button key={p} aria-pressed={p===person} onClick={()=>select(p)}>{p}{p==='Near'?' · bottom':p==='Far'?' · top':''}</button>)}</div>
 <div className="pair"><label>Racket hand<select value={hand} onChange={e=>h(e.target.value)}>{['Unknown','Right','Left'].map(x=><option key={x}>{x}</option>)}</select></label><label>View<select value={view} onChange={e=>v(e.target.value)}>{['Unknown','Rear','Front','Side','Diagonal'].map(x=><option key={x}>{x}</option>)}</select></label></div>
 <h2>{person||'Player'} · shot type</h2><p className="fine">Tap to save and resume. Use Hit if unsure of the stroke.</p>
 <div className="shots">{choices.map(shot=><button key={shot} disabled={!person} onClick={()=>send('save',{video:job.video,ms:stamp,player:person,shot,hand,view})}>{shot}</button>)}</div></fieldset></aside></section>}
 <footer>No account needed. We store a browser identifier, video assignment and shot labels for training. Videos play on YouTube.</footer></main>
}
