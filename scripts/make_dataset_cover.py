import numpy as np
from PIL import Image, ImageDraw, ImageFont
S=2; W,H=1280*S,640*S
bg=(16,20,28); fg=(236,238,242); mut=(140,148,162); acc=(94,176,255); acc2=(255,170,80)
im=Image.new('RGB',(W,H),bg); d=ImageDraw.Draw(im)
F=lambda p,s: ImageFont.truetype(p,s*S)
sans_b='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'; sans='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
zh='/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc'
d.text((56*S,40*S),"SiClink  Identify + Self-Train",font=F(sans_b,44),fill=fg)
d.text((56*S,98*S),"Mouse V1 spikes  →  64×64 Chinese characters   ·   Public LB 48.144",font=F(sans,22),fill=mut)
# raster
rng=np.random.default_rng(7); x0,y0,x1,y1=56,170,486,560
d.rounded_rectangle((x0*S,y0*S,x1*S,y1*S),radius=14*S,fill=(24,30,40))
n=36; T=x1-x0-40
burst=np.array([0.35,0.62])
for i in range(n):
    y=y0+20+i*(y1-y0-40)/(n-1)
    rate=rng.uniform(0.02,0.06); resp=rng.uniform(0.0,0.35)
    for t in range(T):
        u=t/T; p=rate+resp*(np.exp(-((u-burst[0])/0.04)**2)+0.6*np.exp(-((u-burst[1])/0.05)**2))
        if rng.random()<p*0.35:
            X=(x0+20+t)*S; d.line((X,(y-4)*S,X,(y+4)*S),fill=acc if resp>0.2 else (120,140,170),width=2*S)
d.text((x0*S,(y1+14)*S),"V1 population response (illustrative)",font=F(sans,18),fill=mut)
# arrow
ax0,ax1,ay=510,640,365
d.line((ax0*S,ay*S,(ax1-18)*S,ay*S),fill=acc2,width=6*S)
d.polygon([((ax1)*S,ay*S),((ax1-26)*S,(ay-16)*S),((ax1-26)*S,(ay+16)*S)],fill=acc2)
d.text((ax0*S,(ay-56)*S),"identify",font=F(sans_b,20),fill=fg)
d.text((ax0*S,(ay+22)*S),"+ self-train",font=F(sans,18),fill=mut)
# glyph grid
chars="光明水山月风花雨心天鸟云"
gx,gy,tile,gap=668,170,120,14
zf=ImageFont.truetype(zh,54)
for k,c in enumerate(chars):
    r,cc=divmod(k,4); X=gx+cc*(tile+gap); Y=gy+r*(tile+gap)
    g=Image.new('L',(64,64),0); gd=ImageDraw.Draw(g)
    bb=gd.textbbox((0,0),c,font=zf); gd.text(((64-(bb[2]-bb[0]))/2-bb[0],(64-(bb[3]-bb[1]))/2-bb[1]),c,font=zf,fill=255)
    g=g.point(lambda v:255 if v>=128 else 0).resize((tile*S,tile*S),Image.NEAREST)
    d.rounded_rectangle((X*S-4*S,Y*S-4*S,(X+tile)*S+4*S,(Y+tile)*S+4*S),radius=10*S,fill=(24,30,40))
    im.paste(Image.new('RGB',g.size,fg),(X*S,Y*S),g)
d.text((gx*S,(gy+3*(tile+gap)+4)*S),"crisp 64×64 reconstructions (font renders, illustrative)",font=F(sans,18),fill=mut)
im.resize((1280,640),Image.LANCZOS).save('/mnt/project-files/dataset_cover/siclink_dataset_cover.png')
