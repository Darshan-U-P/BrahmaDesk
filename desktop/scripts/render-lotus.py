"""Render the animated Brahma Desk mark offline. Requires NumPy, OpenCV and Pillow."""
from math import pi, sin, cos
from pathlib import Path
import numpy as np
import cv2
from PIL import Image

assets = Path(__file__).resolve().parents[1] / "src/assets"
size = 640
u, v = np.meshgrid(np.linspace(0,1,51),np.linspace(-1,1,21),indexing="ij")
cv2.setNumThreads(1)


def render(t):
    layers = []
    tilt = .42 + .05*sin(t)
    for row,(count,angle,length,width) in enumerate([(8,1.39,1.06,.34),(7,.91,1.02,.36),(5,.43,.96,.32)]):
        for i in range(count):
            a = i*2*pi/count + row*.4 + .19*sin(t)
            opening = angle + .13*sin(t-.46*row) + .05*cos(2*a)
            radius = length*u*np.sin(opening-.44*(1-u)) + .035
            span = (np.sin(pi*u)**.83)*width
            height = length*u*np.cos(opening-.44*(1-u)) + span*(.36*v*v-.12) + .055*row
            x = radius*sin(a)+span*v*cos(a)
            z = radius*cos(a)-span*v*sin(a)
            y = height*cos(tilt)-z*sin(tilt)
            depth = z*cos(tilt)+height*sin(tilt)
            points = np.stack([320+x*259/(1-.09*depth),383-y*259/(1-.09*depth)],axis=-1)
            xyz = np.stack([x,y,depth],axis=-1)
            normal = np.cross(np.gradient(xyz,axis=0),np.gradient(xyz,axis=1))
            normal /= np.maximum(.00001,np.linalg.norm(normal,axis=2,keepdims=True))
            light = np.array([.45*sin(t+1),-.38,.84])
            light /= np.linalg.norm(light)
            gloss = abs(normal@light)**14
            edge = abs(v)**4
            # Violet glass, cyan tips, a peach-white light in the heart.
            base = np.array([71,45,165]) + row*np.array([29,9,15])
            rgb = base + (u**2)[:,:,None]*[-38,110,52] + (1-u[:,:,None])**3*[150,99,52]
            rgb += edge[:,:,None]*[45,51,36] + gloss[:,:,None]*[94,103,62]
            rgb += (np.exp(-abs(v)*15)*np.sin(pi*u))[:,:,None]*[53,41,23]
            layers.append((depth[30,10],np.int32(points),np.uint8(rgb.clip(0,255))))
    canvas=np.zeros((size,size,4),np.uint8)
    for _,pts,colors in sorted(layers,key=lambda l:l[0]):
        petal=np.zeros_like(canvas)
        for j in range(50):
            for k in range(20):
                quad=pts[j:j+2,k:k+2].reshape(4,2)[[0,1,3,2]]
                cv2.fillConvexPoly(petal,quad,(*colors[j,k].tolist(),255))
        for side in [0,-1]:
            for j in range(50):
                cv2.line(petal,pts[j,side],pts[j+1,side],(int(254-116*j/50),int(166+88*j/50),255,255),4,cv2.LINE_AA)
        mask=petal[:,:,3]>0
        canvas[mask]=cv2.addWeighted(canvas,.27,petal,.82,0)[mask]
        canvas[:,:,3][mask]=255
    glow=cv2.GaussianBlur(canvas,(0,0),7)
    canvas=cv2.addWeighted(canvas,1,glow,.25,0)
    return Image.fromarray(canvas).resize((256,256),Image.Resampling.LANCZOS)


if __name__=="__main__":
    first=render(0)
    first.save(assets/"lotus-3d.png")
    frames=[render(i*2*pi/120) for i in range(1,120)]
    first.save(assets/"lotus-3d.webp",save_all=True,append_images=frames,loop=0,duration=50,quality=92,method=4)
