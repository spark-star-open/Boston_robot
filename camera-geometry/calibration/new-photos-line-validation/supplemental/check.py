import cv2, numpy as np, json
from pathlib import Path
D=Path('calibration/new-photos-line-validation/supplemental'); cam=json.loads(Path('calibration/ipad-camera.json').read_text()); K=np.array(cam['camera_matrix']); dist=np.array(cam['distortion_coefficients']); allout=[]
for n in (785,786):
 img=cv2.imread(f'/Users/spark/Downloads/IMG_{n:04d}.JPG', cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION); small=cv2.resize(img,(1600,1200)); gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY); lines=cv2.createLineSegmentDetector().detect(gray)[0].reshape(-1,4); rows=[]
 for x1,y1,x2,y2 in lines:
  v=np.array([x2-x1,y2-y1]); length=np.linalg.norm(v)
  if length<120: continue
  unit=v/length; perp=np.array([-unit[1],unit[0]]); points=[]
  for t in np.arange(6,length-6,5):
   xy=np.array([x1,y1])+t*unit; offsets=np.arange(-7.,8.); coords=xy+offsets[:,None]*perp
   if np.any(coords[:,0]<2) or np.any(coords[:,0]>=1598) or np.any(coords[:,1]<2) or np.any(coords[:,1]>=1198): continue
   vals=cv2.remap(gray,coords[:,0].astype(np.float32).reshape(1,-1),coords[:,1].astype(np.float32).reshape(1,-1),cv2.INTER_LINEAR).ravel(); idx=int(np.argmin(vals))
   if idx<2 or idx>12: continue
   # Require a dark, narrow stripe on a yellow-green board; avoid crossings and background.
   xx,yy=np.round(xy).astype(int); b,g,r=small[yy,xx].astype(int)
   if max(b,g,r)<65 or g<r*0.8 or g<b*1.05: continue
   contrast=min(float(vals[0]),float(vals[-1]))-float(vals[idx]);
   if contrast<20 or vals[idx]>145: continue
   weights=np.maximum(0,float(vals[idx])+contrast*.55-vals); inds=np.arange(len(vals)); use=np.abs(inds-idx)<=2; weights*=use
   if weights.sum()==0: continue
   p=xy+perp*((offsets*weights).sum()/weights.sum()); points.append(p*4032/1600)
  if len(points)<12: continue
  p=np.array(points,dtype=np.float64).reshape(-1,1,2)
  und=cv2.undistortPointsIter(p,K,dist,None,K,(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,100,1e-12)).reshape(-1,2)
  norm=(und-np.array([K[0,2],K[1,2]]))/np.array([K[0,0],K[1,1]])
  back,_=cv2.projectPoints(np.c_[norm,np.ones(len(norm))],np.zeros(3),np.zeros(3),K,dist); back=back.reshape(-1,2); error=np.linalg.norm(back-p.reshape(-1,2),axis=1)
  good=np.isfinite(und).all(axis=1)&(error<.1)
  if good.sum()<12 or good.sum()<.9*len(p): continue
  raw=p.reshape(-1,2)[good]; und=und[good]
  def rms(a):
   centered=a-a.mean(axis=0); _,_,vt=np.linalg.svd(centered,full_matrices=False); return float(np.sqrt(np.mean((centered@vt[-1])**2)))
  rawr,undr=rms(raw),rms(und)
  rows.append({'endpoints':np.array([x1,y1,x2,y2]).round(2).tolist(),'length_px':float(length*4032/1600),'n':len(raw),'raw_rms_px':rawr,'corrected_rms_px':undr,'roundtrip_max_px':float(error[good].max()),'radius_norm_mean':float(np.mean(np.linalg.norm((raw-[K[0,2],K[1,2]])/[K[0,0],K[1,1]],axis=1)))})
 allout.append({'image':n,'lines':rows});
 if rows:
  a=np.array([[x['raw_rms_px'],x['corrected_rms_px']] for x in rows]); print(n, 'lines',len(rows),'median',np.median(a,axis=0).round(2),'mean',np.mean(a,axis=0).round(2),'improved',sum(a[:,1]<a[:,0]))
 else: print(n,'no usable lines')
(D/'results.json').write_text(json.dumps(allout,indent=2)+'\n')
