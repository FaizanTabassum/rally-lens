"""Run from the repository root with python3 trainer/server.py."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from threading import Lock
lock=Lock()
from urllib.parse import urlencode,urlparse
from urllib.request import urlopen
import argparse,json,os,re,sqlite3,hashlib,subprocess,time
from pathlib import Path
from model import fit,sample_file,SHOTS,VIEWS

ROOT=Path(__file__).resolve().parent
SEEDS=['40jzOMyTBo4','xWfbR90XPQo','2TOi4ADVmf4']
QUERY='BWF TV best rallies professional badminton singles'
def search(key,page):
    params=dict(part='snippet',type='video',videoEmbeddable='true',videoSyndicated='true',
                q=QUERY,maxResults=25,key=key)
    if page:params['pageToken']=page
    with urlopen('https://www.googleapis.com/youtube/v3/search?'+urlencode(params),timeout=12) as response:
        result=json.load(response)
    return [r['id']['videoId'] for r in result['items']],result.get('nextPageToken','')


class Store:
    def __init__(self,root,task):
        self.root=root
        self.task=task
        self.videos=root/'videos'
        self.videos.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(root/'answers.sqlite',check_same_thread=False)
        self.db.execute('CREATE TABLE IF NOT EXISTS answers(id TEXT PRIMARY KEY, answer TEXT)')
        self.db.execute('CREATE TABLE IF NOT EXISTS queue(video TEXT PRIMARY KEY)')
        self.db.execute('CREATE TABLE IF NOT EXISTS state(k TEXT PRIMARY KEY,v TEXT)')
        self.add(SEEDS)
        self.paths={}
    def add(self,ids):
        with self.db:
            self.db.executemany('INSERT OR IGNORE INTO queue VALUES(?)',[(i,) for i in ids if re.fullmatch('[a-zA-Z0-9_-]{11}',i)])
    def discover(self):
        key=os.getenv('YOUTUBE_API_KEY')
        if not key:return 'Seed queue active. Set YOUTUBE_API_KEY to search more videos.'
        page=self.db.execute("SELECT v FROM state WHERE k='page'").fetchone()
        if page and not page[0]:return 'No more search results.'
        try:ids,token=search(key,page[0] if page else '')
        except Exception:return 'Search unavailable. Existing queue kept.'
        self.add(ids)
        with self.db:self.db.execute("INSERT OR REPLACE INTO state VALUES('page',?)",(token,))
        return 'Search complete.'
    def rows(self):
        return [json.loads(r[0]) for r in self.db.execute('SELECT answer FROM answers ORDER BY rowid')]
    def scan(self):
        self.paths={}
        for path in sorted(self.videos.glob('*.mp4')):
            if path.is_symlink():continue
            self.paths[path.stem]=path
        return list(self.paths)
    def extract(self,r):
        path=self.paths.get(r['source'])
        if path is None or r['hand']=='Unknown' or r['shot']=='Skip':return None
        try:return sample_file(path,r['t'],r['player'],r['hand'],self.task)
        except Exception as ex:
            print('Pose extraction failed:',type(ex).__name__,flush=True)
            return None
    def save(self,r,team=False):
        if r['source'] not in self.paths and not self.db.execute('SELECT 1 FROM queue WHERE video=?',(r['source'],)).fetchone():
            raise ValueError('Unknown source')
        if (r['shot'] not in SHOTS+['Skip'] or r['player'] not in ['Near','Far','Left','Right']
            or r['hand'] not in ['Left','Right','Unknown'] or r['view'] not in VIEWS or not 0<=r['t']<86400):
            raise ValueError('Invalid annotation')
        row={k:r[k] for k in ['source','t','shot','player','hand','view']}
        row['id']=json.dumps([r['source'],r['player'],round(r['t']*10)])
        row['x']=self.extract(row)
        if team:
            row['team']=True
            with self.db:self.db.execute('INSERT OR IGNORE INTO answers VALUES(?,?)',(row['id'],json.dumps(row)))
            return
        with self.db:self.db.execute('INSERT OR REPLACE INTO answers VALUES(?,?)',(row['id'],json.dumps(row)))
        return self.train()
    def train(self):
        rows=self.rows()
        version=hashlib.sha256(json.dumps([r for r in rows if r.get('x') is not None],sort_keys=True).encode()).hexdigest()[:12]
        m=fit(rows,version)
        dest=self.root/'model.json'
        if m:
            tmp=dest.with_suffix('.tmp')
            tmp.write_text(json.dumps(m,allow_nan=False))
            tmp.replace(dest)
        else:dest.unlink(missing_ok=True)
        return self.status()
    def status(self):
        rows=self.rows()
        valid=[r for r in rows if r['shot']!='Skip']
        dest=self.root/'model.json'
        m=json.loads(dest.read_text()) if dest.exists() else {}
        return dict(saved=len(valid),usable=sum(r['x'] is not None for r in valid),
                    version=m.get('version'),trained=m.get('examples',0),undo=any(not r.get("team") for r in rows))
    def api(self,action,r):
        if action=='answer':return self.save(r)
        if action=='undo':
            with self.db:self.db.execute('DELETE FROM answers WHERE rowid=(SELECT MAX(rowid) FROM answers WHERE json_extract(answer,"$.team") IS NULL)')
            return self.train()
        if action=='refresh':
            self.scan()
            with self.db:
                for row in self.rows():
                    if row['x'] is None and row['source'] in self.paths:
                        row['x']=self.extract(row)
                        self.db.execute('UPDATE answers SET answer=? WHERE id=?',(json.dumps(row),row['id']))
            return self.train()
        if action in ('queue','more'):
            note=self.discover() if action=='more' else ''
            files=self.scan()
            return dict(files=files,ids=[r[0] for r in self.db.execute('SELECT video FROM queue ORDER BY rowid')],
                        shots=SHOTS,stats=self.status(),note=note,search=bool(os.getenv('YOUTUBE_API_KEY')))
        raise ValueError('Unknown operation')


class Handler(BaseHTTPRequestHandler):
    def reply(self,data,mime='application/json',code=200):
        self.send_response(code)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store')
        self.end_headers()
        self.wfile.write(data)
    def do_POST(self):
        if self.headers.get('Origin')!=origin or self.headers.get('Host')!=origin[7:]:
            return self.send_error(403)
        try:
            body=json.loads(self.rfile.read(min(4096,int(self.headers['Content-Length']))))
            with lock:result=store.api(self.path[1:],body)
        except (ValueError,KeyError,TypeError):
            return self.send_error(400)
        self.reply(json.dumps(result).encode())
    def do_GET(self):
        if self.headers.get('Host')!=origin[7:]:return self.send_error(403)
        if self.path=='/':return self.reply((ROOT/'index.html').read_bytes(),'text/html; charset=utf-8')
        if self.path=='/model.json' and (store.root/'model.json').is_file():
            return self.reply((store.root/'model.json').read_bytes())
        if self.path=='/answers.json':
            return self.reply(json.dumps([{k:v for k,v in r.items() if k!='x'} for r in store.rows()]).encode())
        if re.fullmatch('/video/[0-9]+',self.path):
            idx=int(self.path.split('/')[-1])
            if idx>=len(store.paths):return self.send_error(404)
            path=list(store.paths.values())[idx]
            size=path.stat().st_size
            m=re.fullmatch('bytes=([0-9]+)-([0-9]*)',self.headers.get('Range',''))
            start=int(m[1]) if m else 0
            end=min(int(m[2]),size-1) if m and m[2] else size-1
            if start>end:return self.send_error(416)
            self.send_response(206 if m else 200)
            self.send_header('Content-Type','video/mp4')
            self.send_header('Accept-Ranges','bytes')
            if m:self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
            self.send_header('Content-Length',str(end-start+1))
            self.end_headers()
            with path.open('rb') as f:
                f.seek(start)
                while start<=end:
                    data=f.read(min(65536,end-start+1))
                    if not data:break
                    try:self.wfile.write(data)
                    except (BrokenPipeError,ConnectionResetError):break
                    start+=len(data)
            return
        self.send_error(404)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--port',type=int,default=8741)
    cli.add_argument('--task',default=ROOT/'private/pose.task')
    args=cli.parse_args()
    origin='http://127.0.0.1:'+str(args.port)
    store=Store(ROOT/'private',args.task)
    store.api('refresh',{})
    if (store.root/'team.key').exists():
        from threading import Thread
        from team import watch
        Thread(target=watch,args=(store,lock),daemon=True).start()
    print('Open',origin,flush=True)
    ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()
