import numpy as np, os, mujoco
M=mujoco.MjModel.from_xml_path(os.path.join(os.environ.get("ROBOT_DIR","task/robot"),"xmls/h2x.xml"))
d=mujoco.MjData(M)
names=([side+"_"+joint+"_joint" for side in ["left","right"] for joint in ["hip_pitch","hip_roll","hip_yaw","knee","ankle_pitch","ankle_roll"]]+["waist_"+j+"_joint" for j in ["yaw","roll","pitch"]]+[side+"_"+j+"_joint" for side in ["left","right"] for j in ["shoulder_pitch","shoulder_roll","shoulder_yaw","elbow","wrist_roll","wrist_pitch","wrist_yaw"]])
qa=np.array([M.jnt_qposadr[M.joint(n).id] for n in names])
feet=[M.body(side+"_ankle_roll_link").id for side in ["left","right"]]
HOME=np.array([-.25,0,0,.5,-.25,0]*2+[0,0,0]+[.35,.18,0,.87,0,0,0]+[.35,-.18,0,.87,0,0,0])
FF=np.array([-1.929,-.044,.011,-24.653,10.42,0,-1.929,.044,-.011,-24.653,10.42,0,0,-.023,3.837,1.701,2.793,.661,-1.392,-.005,-.312,.092,1.701,-2.808,-.666,-1.392,.005,-.312,-.092])
# knee, spread, split, lean, leg/ankle/waist stiffness, damping, balance position/velocity, hip attitude
PAR=np.array([.5,0,0,0,300,100,200,1,600,180,600,180,0,0,0,0,.01466,.7])
TARGET=HOME.copy(); FEND=FF.copy()
def configure(p,ff=None):
 global PAR,TARGET,FEND
 PAR=np.array(p); TARGET=HOME.copy()
 k,sp,st,lean=p[:4]
 TARGET[:12]=[-k/2+st+lean,sp,0,k,-k/2-st,-sp,-k/2-st+lean,-sp,0,k,-k/2+st,sp]
 FEND=FF.copy() if ff is None else np.array(ff)
configure(np.array([0.46231197196875834, 0.49265458304722215, -0.02799129189329671, 0.02996914784244012, 448.7674048215941, 299.76255958609045, 133.59225173639138, 0.362754752279092, 812.7121936176568, 298.9324713973875, 50.0, 296.20788658480024, 0.42029611780683934, 0.029576652705855064, 0.5071182406121177, -0.021004376312326982, 0.03994304288258921, 1.2653773279612803]),np.array([-3.0363484054335688, -99.08136461202318, 24.374228268268677, -12.345056788079233, 13.117513488558114, 1.835897231754971, -0.8216604916579486, 100.258799223119, -18.161975416063694, -7.936319836300195, 25.06274325088174, -2.7438110416460835, 0.0, -0.022733460599028574, 3.836927829553678, 1.7011613193403592, 2.79315037041259, 0.660765529510265, -1.39205083466208, -0.0050783659791153735, -0.31202667648633303, 0.0918047407909568, 1.7014498422282138, -2.8084976246918707, -0.6663026303381412, -1.3920508346620797, 0.0050783659791158176, -0.3120266764863331, -0.0918047407909568]))
R=np.array([0.8106745944537563, 0.12317671880265135, -1.2035849774757328, 0.8379945637470074, 0.05510453403519813, -0.5294253422712105, -0.0898722788681116, 1.1105162386638967, -0.16130364447420625, -1.3263725836691824])
def control(t,s):
 p=PAR; a=min(1,t/max(.1,p[17]));a=a*a*(3-2*a)
 qd=HOME+(TARGET-HOME)*a
 ff=FF+(FEND-FF)*a
 d.qpos[:3]=0;d.qpos[3:7]=s['quat'];d.qpos[qa]=s['q'];mujoco.mj_forward(M,d)
 foot=(d.xpos[feet[0]]+d.xpos[feet[1]])*.5
 x,y=(d.subtree_com[1]-foot)[:2]-np.array([p[16],0]);vx,vy=s['com_vel'][:2]
 ff[[4,10]]+=p[8]*x+p[9]*vx
 ff[[5,11]]-=p[10]*y+p[11]*vy
 w,qx,qy,qz=s['quat'];roll=np.arctan2(2*(w*qx+qy*qz),1-2*(qx*qx+qy*qy));pitch=np.arcsin(np.clip(2*(w*qy-qz*qx),-1,1))
 qd[[0,6]]+=p[12]*pitch+p[13]*s['gyro'][1]
 qd[[1,7]]+=p[14]*roll+p[15]*s['gyro'][0]
 qd[[15,22]]+=np.clip(R[0]*vx+R[1]*pitch,-1.5,1.5)
 qd[[16,23]]+=np.clip(R[2]*vy+R[3]*roll,-1.5,1.5)
 qd[14]+=np.clip(R[4]*vx+R[5]*pitch,-.6,.6)
 qd[13]+=np.clip(R[6]*vy+R[7]*roll,-.6,.6)
 crouch=np.clip(R[8]*np.linalg.norm(s['com_vel'][:2])+R[9]*np.hypot(roll,pitch),0,.8)
 qd[[3,9]]+=crouch;qd[[0,6,4,10]]-=crouch*.5
 kp=np.array([p[4],p[4],200,p[4],p[5],p[5]]*2+[p[6]]*3+[40]*14)
 kd=np.array([12,12,8,12,6,6]*2+[10]*3+[3]*14)*p[7]
 return dict(q_des=qd,kp=kp,kd=kd,tau_ff=ff)
