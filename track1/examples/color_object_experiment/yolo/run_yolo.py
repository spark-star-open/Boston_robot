from pathlib import Path
from ultralytics import YOLO
import torch, cv2, json
base=Path(__file__).resolve().parent.parent
out=base/'yolo'
model=YOLO(str(base / 'yolo11n-seg.pt') if (base / 'yolo11n-seg.pt').exists() else 'yolo11n-seg.pt')
records=[]
for image in sorted((base/'images').glob('*.png')):
 r=model.predict(source=str(image),conf=0.25,imgsz=640,device='cpu',verbose=False)[0]
 p=out/(image.stem+'_yolo.png')
 assert cv2.imwrite(str(p),r.plot())
 detections=[]
 for i,b in enumerate(r.boxes):
  item={'class_id':int(b.cls.item()),'class_name':r.names[int(b.cls.item())],'confidence':round(float(b.conf.item()),4),'box_xyxy':[round(float(x),2) for x in b.xyxy[0].tolist()]}
  if r.masks is not None: item['polygon_xy']=[[round(float(x),2),round(float(y),2)] for x,y in r.masks.xy[i].tolist()]
  detections.append(item)
 records.append({'image':image.name,'output':p.name,'detections':detections,'inference_ms':r.speed['inference']})
 print(image.name, [(d['class_name'],d['confidence']) for d in detections], flush=True)
(out/'detections.json').write_text(json.dumps({'model':'yolo11n-seg.pt','ultralytics':__import__('ultralytics').__version__,'torch':torch.__version__,'device':'cpu','conf':0.25,'imgsz':640,'images':records},indent=2))
