"""Camera path of one frozen shot by structure-from-motion.  sfm.py NAME TAG f0 f1 step  -> work/sfm/TAG"""
import os; REF=os.environ.get("REFDIR","ref"); WK=os.environ.get("REFWORK","work")   # videos as REF/NAME.mp4, results in WK
import sys,os,subprocess,shutil,numpy as np,cv2,pycolmap,time
n,tag=sys.argv[1:3]; f0,f1,st=[int(v) for v in sys.argv[3:6]]; O=f"{WK}/sfm/{tag}"; shutil.rmtree(O,ignore_errors=True); os.makedirs(O+"/im"); os.makedirs(O+"/mask"); t=time.time()
raw=subprocess.run(["ffmpeg","-v","error","-i",f"{REF}/{n}.mp4","-vf","select='between(n,%d,%d)'"%(f0,f1-1),"-vsync","0","-f","rawvideo","-pix_fmt","bgr24","-"],capture_output=True).stdout
F=np.frombuffer(raw,np.uint8).reshape(-1,1280,720,3); M=np.full((1280,720),255,np.uint8); M[270:440,425:]=0; M[810:990,:300]=0
for i in range(0,len(F),st): cv2.imwrite(f"{O}/im/{f0+i:05d}.png",F[i]); cv2.imwrite(f"{O}/mask/{f0+i:05d}.png.png",M)
pycolmap.set_random_seed(0)
eo=pycolmap.FeatureExtractionOptions(); eo.num_threads=1; eo.sift.max_num_features=4500; eo.sift.peak_threshold=.004
ro=pycolmap.ImageReaderOptions(); ro.mask_path=O+"/mask"; ro.camera_model="SIMPLE_RADIAL"
db=O+"/db.db"; pycolmap.extract_features(db,O+"/im",camera_mode=pycolmap.CameraMode.SINGLE,reader_options=ro,extraction_options=eo)
po=pycolmap.SequentialPairingOptions(); po.overlap=8; po.quadratic_overlap=True; mo=pycolmap.FeatureMatchingOptions(); mo.num_threads=1
pycolmap.match_sequential(db,pairing_options=po,matching_options=mo)
io=pycolmap.IncrementalPipelineOptions(); io.num_threads=1; io.min_model_size=8; io.max_num_models=3; os.makedirs(O+"/sp")
m=pycolmap.incremental_mapping(db,O+"/im",O+"/sp",options=io); tot=len(range(0,len(F),st))
for k,r in m.items(): c=list(r.cameras.values())[0]; print(tag,"model",k,"images",r.num_reg_images(),"/",tot,"pts",r.num_points3D(),"reproj %.2f"%r.compute_mean_reprojection_error(),"cam",c.model.name,np.round(c.params,3),"hfov %.1f vfov %.1f"%(2*np.degrees(np.arctan(360/c.params[0])),2*np.degrees(np.arctan(640/c.params[0]))),"%.0fs"%(time.time()-t),flush=True)
