"""Pull only reviewed skeletons. Refit locally and compare on recent, untouched matches."""
import argparse,json,os,subprocess,tempfile,shutil
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.metrics import f1_score,accuracy_score,confusion_matrix
from train_mobile import run,split,read_data,threadpool_limits
from predict import logits

PRIVATE=Path('trainer/private/mobile')
BASE=Path('artifacts/mobile.json')

def pull(dest,preview=False):
    adb=Path(os.environ['ANDROID_HOME'])/'platform-tools/adb' if 'ANDROID_HOME' in os.environ else 'adb'
    dest.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        package='dev.rallylens.preview' if preview else 'dev.rallylens'
        subprocess.run([str(adb),'pull',f'/sdcard/Android/data/{package}/files/reviews/.',tmp],check=True)
        for p in Path(tmp).rglob('*.json'):
            if p.is_file() and not p.is_symlink() and p.stat().st_size<=18000:
                shutil.copyfile(p,dest/p.name)

def load(directory,labels):
    rows={};counts=Counter()
    for p in sorted(directory.glob('*.json')):
        try:
            obj=json.loads(p.read_text())
            seq=np.asarray(obj['seq'],dtype=np.float32)
            if seq.shape!=(12,24) or not np.isfinite(seq).all() or abs(seq).max()>3:raise ValueError()
            group=int(obj['match'])
            if obj['id']!=p.stem or not p.stem.startswith(str(group)+'-'):raise ValueError()
            label=obj['shot']
            if label not in labels:
                counts['excluded / '+str(label)]+=1
                continue
            rows[p.stem]=(seq,label,group)
            counts[label]+=1
        except (ValueError,KeyError,TypeError,OverflowError):
            counts['invalid']+=1
    print(dict(counts))
    return rows

def partition(rows):
    if not rows:raise ValueError('No usable reviewed clips')
    x,y,g=map(np.asarray,zip(*rows.values()))
    matches=np.unique(g)
    if len(matches)<5:raise ValueError('Need five matches for a personal comparison')
    hold=np.isin(g,matches[-2:])
    if hold.sum()<20 or (~hold).sum()<30 or len(set(y[hold]))<2:
        raise ValueError('Need 30 earlier reviews and 20 reviews across at least two strokes in the latest two matches')
    return (x[~hold],y[~hold],g[~hold]),(x[hold],y[hold],g[hold])

def evaluate(model,test):
    x,y,g=test
    z=logits(model,x)
    labels=model['labels']
    pred=np.asarray(labels)[z.argmax(1)]
    return dict(accuracy=accuracy_score(y,pred),macro_f1=f1_score(y,pred,labels=np.unique(y),average='macro',zero_division=0),
                labels=labels,confusion=confusion_matrix(y,pred,labels=labels).tolist())

def personalize(directory,root,artifacts,dest):
    baseline=json.loads((artifacts/'mobile.json').read_text())
    original=json.loads((artifacts/'mobile_metrics.json').read_text())
    training,test=partition(load(directory,baseline['labels']))
    parts=split(read_data(root)[0],root)
    repeat=min(12,max(1,2000//len(training[0])))
    parts[0]=tuple(np.concatenate([a]+[b]*repeat) for a,b in zip(parts[0],training))
    candidate,metrics=run(parts,dest)
    before,after=evaluate(baseline,test),evaluate(candidate,test)
    passed=(after['macro_f1']>before['macro_f1'] and after['accuracy']>=before['accuracy']
            and metrics['validation'][metrics['selected']]['macro_f1']>=original['validation'][original['selected']]['macro_f1']-.01)
    report=dict(baseline=before,candidate=after,eligible=bool(passed),held_out_matches=np.unique(test[2]).tolist())
    (dest/'comparison.json').write_text(json.dumps(report,indent=2))
    print('Personal macro F1',before['macro_f1'],after['macro_f1'],'eligible',passed)
    return passed

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--pull',action='store_true')
    cli.add_argument('--preview',action='store_true',help='Pull from the separate preview package')
    cli.add_argument('--train',action='store_true')
    cli.add_argument('--build',action='store_true')
    cli.add_argument('--data',type=Path,default=Path('data'))
    args=cli.parse_args()
    directory=PRIVATE/'reviews'
    if args.pull:pull(directory,args.preview)
    if args.train or args.build:
        with threadpool_limits(2):
            passed=personalize(directory,args.data,BASE.parent,PRIVATE/'candidate')
        if passed and args.build:
            subprocess.run(['android/build-apk.sh',str((PRIVATE/'personal.apk').resolve())],check=True,
               env=dict(os.environ,RALLY_STROKES=str((PRIVATE/'candidate/mobile.json').resolve())))
    else:load(directory,json.loads(BASE.read_text())['labels'])
