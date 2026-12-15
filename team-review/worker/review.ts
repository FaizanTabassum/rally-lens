const videos=[
'40jzOMyTBo4','2TOi4ADVmf4','LeGoLVefOvg','s5zp6H4h0Nw','c5yv5fBfjoQ','oQDAPLN2pjQ','JOq9RMaLbjc','7a_9nAKxbzM','K_nBZakjsrY','vQT795-W8Vw','KTRRYSe4zew','xWfbR90XPQo','-Cr8Ia-10v8','LuB4l8TgDFo','je0OmiSClJY']
export const claimSQL = `INSERT OR IGNORE INTO jobs(video,owner,active,state,stamp)
 SELECT value,?,?, 'open',? FROM json_each(?) WHERE value NOT IN (SELECT video FROM jobs)
 AND NOT EXISTS (SELECT 1 FROM jobs WHERE active=?) LIMIT 1`
export const saveSQL = `INSERT OR IGNORE INTO labels(id,video,ms,shot,player,hand,view,saved)
 SELECT ?,?,?,?,?,?,?,? WHERE EXISTS(SELECT 1 FROM jobs WHERE active=? AND video=?)`
const json=(data:unknown,status=200)=>Response.json(data,{status,headers:{'Cache-Control':'no-store'}})
export async function review(request:Request,env:Cloudflare.Env){
 const db=env.DB!
 const url=new URL(request.url)
 if(url.pathname==='/api/training'){
  const secret=(env as Cloudflare.Env & {TRAINER_TOKEN?:string}).TRAINER_TOKEN
  if(!secret||request.headers.get('authorization')!=='Bearer '+secret)return json({},403)
  return json((await db.prepare('SELECT video,ms,shot,player,hand,view FROM labels ORDER BY saved').all()).results)
 }
 if(request.method!=='POST'||request.headers.get('origin')!==url.origin||!request.headers.get('content-type')?.startsWith('application/json'))return json({},403)
 const b=await request.json() as Record<string,string>
 if(!/^[a-f0-9]{64}$/.test(b.key))return json({},400)
 const key=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',new TextEncoder().encode(b.key))),x=>x.toString(16).padStart(2,'0')).join('')
 const now=Date.now(),sql=(s:string,...p:(string|number)[])=>db.prepare(s).bind(...p)
 if(b.action==='claim'){
  await db.batch([
   sql("DELETE FROM jobs WHERE state='open' AND stamp<? AND NOT EXISTS(SELECT 1 FROM labels WHERE labels.video=jobs.video)",now-1800000),
   sql(claimSQL,key,key,now,JSON.stringify(videos),key),
   sql('UPDATE jobs SET stamp=? WHERE active=?',now,key)])
 }else if(b.action==='save'){
  const ms=Number(b.ms)
  if(!Number.isInteger(ms)||ms<0||ms>14400000||!videos.includes(b.video)||!['Near','Far','Left','Right'].includes(b.player)||!['Left','Right','Unknown'].includes(b.hand)||!['Rear','Front','Side','Diagonal','Unknown'].includes(b.view)||!['Smash','Drop','Clear','Lift','Drive','Net shot','Push','Block','Net kill','Serve','Pickup','No hit','Hit'].includes(b.shot))return json({},400)
  const id=b.video+':'+ms+':'+b.player
  await db.batch([sql(saveSQL,id,b.video,ms,b.shot,b.player,b.hand,b.view,now,key,b.video),
   sql('UPDATE jobs SET stamp=? WHERE active=? AND video=?',now,key,b.video)])
  const label=await sql('SELECT shot,hand,view FROM labels JOIN jobs USING(video) WHERE id=? AND owner=?',id,key).first()
  if(!label||label.shot!==b.shot||label.hand!==b.hand||label.view!==b.view)return json({error:'Not saved. This moment is already labelled or the reservation ended.'},409)
 }else if(b.action==='finish'||b.action==='blocked'){
  await sql('UPDATE jobs SET active=NULL,state=?,stamp=? WHERE active=? AND video=?',b.action,now,key,b.video).run()
 }else if(b.action==='pulse'){
  await sql('UPDATE jobs SET stamp=? WHERE active=? AND video=?',now,key,b.video).run()
 }else if(b.action!=='status')return json({},400)
 const job=await sql('SELECT video FROM jobs WHERE active=?',key).first<{video:string}>()
 const counts=await sql('SELECT COUNT(*) AS total,COALESCE(MAX(CASE WHEN active=? THEN ms ELSE 0 END),0) AS last FROM labels JOIN jobs USING(video) WHERE owner=?',key,key).first()
 return json({video:job?.video??null,...counts})
}
