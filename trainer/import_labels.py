"""Import previous review CSVs, using the original clip time offset."""
import argparse,csv
from server import Store,ROOT
from model import SHOTS

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('source')
    ap.add_argument('csv')
    ap.add_argument('--offset',type=float,default=0)
    ap.add_argument('--hand',choices=['Left','Right'],required=True)
    args=ap.parse_args()
    db=Store(ROOT/'private',ROOT/'private/pose.task')
    if args.source not in db.scan():ap.error('No matching MP4')
    with open(args.csv,encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if row['review'] in SHOTS:
                db.save(dict(source=args.source,shot=row['review'],player='Near',hand=args.hand,
                             view='Rear',t=round(float(row['match_seconds'])-args.offset,3)))
    print(db.status())
