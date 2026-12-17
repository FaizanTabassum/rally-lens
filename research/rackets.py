"""Local RTMDet-M racket boxes and RTMPose-M racket landmarks, in image pixels."""
from pathlib import Path
import cv2
import numpy as np


def session(path, threads=2):
    import onnxruntime as rt
    rt.disable_telemetry_events()
    options=rt.SessionOptions()
    options.intra_op_num_threads=threads
    options.inter_op_num_threads=1
    options.add_session_config_entry('session.intra_op.allow_spinning','0')
    return rt.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])


def tensor(image):
    bgr=(image.astype('f')-np.array([103.53,116.28,123.675],'f'))/np.array([57.375,57.12,58.395],'f')
    return np.ascontiguousarray(bgr.transpose(2,0,1)[None])


def decode(outputs, scale, width, height, threshold):
    boxes,scores=[],[]
    for i,stride in enumerate([8,16,32]):
        heat=outputs[2*i][0,0]
        dist=outputs[2*i+1][0]
        for y,x in zip(*np.where(heat>=threshold)):
            left,top,right,bottom=dist[:,y,x]/scale
            cx,cy=x*stride/scale,y*stride/scale
            x1,y1=max(0.,cx-left),max(0.,cy-top)
            x2,y2=min(width,cx+right),min(height,cy+bottom)
            if min(x2-x1,y2-y1)<5 or max(x2-x1,y2-y1)>.58*height:
                continue
            boxes.append([float(x1),float(y1),float(x2-x1),float(y2-y1)])
            scores.append(float(heat[y,x]))
    keep=cv2.dnn.NMSBoxes(boxes,scores,threshold,.5)
    return [(boxes[j],scores[j]) for j in np.asarray(keep).flatten()[:8]]


class Rackets:
    def __init__(self, directory):
        self.det=session(Path(directory)/'racket-det.onnx')
        self.pose=session(Path(directory)/'racket-pose.onnx')

    def boxes(self, image, threshold=.27):
        h,w=image.shape[:2]
        scale=min(640/w,384/h)
        a,b=round(scale*w),round(scale*h)
        canvas=np.full((384,640,3),114,'uint8')
        canvas[:b,:a]=cv2.resize(image,(a,b))
        return decode(self.det.run(None,{'image':tensor(canvas)}),scale,w,h,threshold)

    def landmarks(self, image, box):
        x,y,w,h=box
        side=1.25*max(w,h)
        origin=np.array([x+(w-side)/2,y+(h-side)/2])
        factor=256/side
        m=np.column_stack((np.eye(2),-origin))*factor
        crop=cv2.warpAffine(image,m,(256,256))
        sx,sy=self.pose.run(None,{'image':np.ascontiguousarray(tensor(crop)[:,::-1])})
        points=np.column_stack([sx[0].argmax(1),sy[0].argmax(1)])*.5/factor+origin
        quality=np.minimum(sx[0].max(1),sy[0].max(1))
        return points,quality

    def detect(self,image,threshold=.27):
        for box,score in self.boxes(image,threshold):
            points,quality=self.landmarks(image,box)
            top,base,grip,left,right=points
            head=(top+base+left+right)*.25
            size=max(box[2:])
            length=np.linalg.norm(top-grip)
            # Foreshortened or unresolved handles cannot identify a hitter.
            if not (.37*size < length < 1.5*size and min(quality[:3])>.08):
                continue
            yield dict(box=box,score=score,head=head,grip=grip,points=points,
                       radius=max(3.,np.linalg.norm(base-top)/2,np.linalg.norm(left-right)/2),
                       length=length)


def paint(image,racket,color=(235,160,30)):
    top,base,grip,left,right=np.rint(racket['points']).astype('int32')
    cv2.line(image,grip,base,color,2,cv2.LINE_AA)
    hull=cv2.convexHull(np.array([top,left,base,right]))
    cv2.polylines(image,[hull],True,color,2,cv2.LINE_AA)
    cv2.circle(image,grip,3,color,-1)
