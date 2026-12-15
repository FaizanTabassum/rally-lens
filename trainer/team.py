"""Read team annotations without exposing the private key in browser code."""
import json, re, time, ssl
from urllib.request import HTTPSHandler
from urllib.request import Request, build_opener, HTTPRedirectHandler

URL='https://rally-lens-review-team.bubblyflea4096.chatgpt.site/api/training'

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args):
        return None

def fetch(root):
    token=(root/'team.key').read_text().strip()
    request=Request(URL,headers={'User-Agent':'RallyLens/1.0 (training sync)','Accept':'application/json','Authorization':'Bearer '+token})
    context=ssl.create_default_context()
    if not context.get_ca_certs():
        import certifi
        context.load_verify_locations(certifi.where())
    with build_opener(NoRedirect,HTTPSHandler(context=context)).open(request,timeout=20) as response:
        data=json.load(response)
    if not isinstance(data,list):
        raise ValueError('Invalid team response')
    return data

def merge(store,items):
    store.scan()
    db=store.db
    changed=False
    for item in items:
        source=item['video']
        if not re.fullmatch('[a-zA-Z0-9_-]{11}',source):continue
        row=dict(source=source,t=item['ms']/1000,player=item['player'],
                 hand=item['hand'],shot=item['shot'],view=item['view'])
        ident=json.dumps([source,row['player'],round(row['t']*10)])
        old=db.execute('SELECT answer FROM answers WHERE id=?',(ident,)).fetchone()
        if old:continue
        store.add([source])
        store.save(row,team=True)
        changed=True
    if changed:store.train()
    return changed

def watch(store,lock):
    previous={}
    while True:
        try:
            items=fetch(store.root)
            with lock:
                files={p:p.stat().st_mtime_ns for p in store.videos.glob('*.mp4')}
                if files!=previous:
                    store.api('refresh',{})
                    previous=files
                if merge(store,items):print('Team labels synced',flush=True)
        except Exception as exc:
            print('Team sync will retry:',type(exc).__name__,getattr(exc,'code',''),flush=True)
        time.sleep(60)
