"""Build an APK on model changes. --install explicitly enables USB updates."""
import argparse,json,os,subprocess,time
from pathlib import Path
root=Path(__file__).resolve().parents[1]
private=root/'trainer/private'
model=private/'model.json'

def deploy(install):
    version=json.loads(model.read_text())['version']
    apk=private/'Rally-Lens-Personal.apk'
    subprocess.run([str(root/'android/build-apk.sh'),str(apk)],check=True,
                   env=dict(os.environ,RALLY_MODEL=str(model)))
    if install:
        adb=Path(os.environ['ANDROID_HOME'])/'platform-tools/adb'
        subprocess.run([str(adb),'install','-r',str(apk)],check=True)
    print('Model',version,'installed' if install else 'built',apk,flush=True)
    return version

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--install',action='store_true')
    parser.add_argument('--watch',action='store_true')
    args=parser.parse_args()
    last=None
    while True:
        if model.exists() and json.loads(model.read_text())['version']!=last:
            try:last=deploy(args.install)
            except subprocess.CalledProcessError:
                if not args.watch:raise
                print('Build or USB update failed. Retrying in 30 seconds.',flush=True)
        if not args.watch:break
        time.sleep(30)
