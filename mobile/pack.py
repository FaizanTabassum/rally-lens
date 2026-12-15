"""Bundle a local, private practice demo. Do not commit generated HTML."""
from pathlib import Path
import argparse, base64, json

parser = argparse.ArgumentParser()
for name in ['clip','events','output']:
    parser.add_argument(name,type=Path)
args=parser.parse_args()
root=Path(__file__).parent
html=(root/'index.html').read_text()
demo=dict(video=base64.b64encode(args.clip.read_bytes()).decode(),
          csv=args.events.read_text(encoding='utf-8-sig'))
for name in ['core','app']:
    code=(root/(name+'.js')).read_text()
    if name=='app':
        code='window.demo='+json.dumps(demo).replace('<','\\u003c')+';\n'+code
    html=html.replace(f'<script src="{name}.js"></script>',f'<script>{code}</script>')
args.output.write_text(html)
