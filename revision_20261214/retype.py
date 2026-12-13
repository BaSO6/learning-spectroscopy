"""Regenerate editable final-size PDF labels from original vector masters.
PyMuPDF 1.26.7. Supply a directory containing Arial.ttf, Arial Bold.ttf and
Arial Italic.ttf via ARIAL_DIR. DejaVu Sans is used for math symbols only.
No raster scaling, interpolation or re-estimation of the data.
"""
import os,sys,re,math,fitz,csv
from pathlib import Path
from collections import Counter
root=Path(__file__).resolve().parent
out=root/'output';out.mkdir(exist_ok=True)
fonts=Path(os.getenv('ARIAL_DIR','/System/Library/Fonts/Supplemental'))
ff={'ar':fonts/'Arial.ttf','ab':fonts/'Arial Bold.ttf','ai':fonts/'Arial Italic.ttf'}
if not os.environ.get('MATH_FONT'):
 import matplotlib
 ff['sym']=Path(matplotlib.get_data_path())/'fonts/ttf/DejaVuSans.ttf'
else: ff['sym']=Path(os.environ['MATH_FONT'])
fonts2={key:fitz.Font(fontfile=str(value)) for key,value in ff.items()}
def getspans(p):
 return [(s,l['dir']) for b in p.get_text('dict',flags=fitz.TEXT_PRESERVE_SPANS)['blocks'] if 'lines' in b for l in b['lines'] for s in l['spans'] if s['text'].strip()]
def norm(s):return math.hypot(*s)
widths=[0,482,494,494,482,401,365,396,459,459,459,459]
offsets={
 1:{0:-.7,2:-.7,4:-.7,1:.5,3:.5,5:.5,7:-.7,9:-.7,8:.6,10:.6,33:-1,34:-.5,35:1.2,48:-.4,49:1,50:-.4,51:1,53:-1,54:.4,55:-1,56:.4,52:2,57:-1,156:-1,152:-1},
 2:{12:-4.5,13:-2.4,20:1,21:2.5,22:-2.4,23:-1,26:-.7,27:.4,51:-2,52:-.7,53:0,66:-.7,67:.7,68:-.7,69:.7,70:-.7,71:.7,72:-.7,73:.7,82:-.5,83:.5,121:-.1,122:1.15,128:.4,125:.4,130:.4},
 3:{95:-2,94:-.6,122:-2,121:-.6,66:-1,67:1,**{x:.9 for x in (149,151,153,155)},132:1},
 4:{**{x:-.6 for x in [65,67,69,71,91,92,93,94,118,120,122,124]}},
}
hoff={1:{43:-1,44:-1,45:-1,46:2,47:2,171:-1},2:{15:-2,18:-7,19:-3,16:14,12:-13,13:-13,77:2,79:2,75:2,81:2,74:-2,76:-2,78:-2,80:-2,116:-2,117:-2,118:2,119:2,120:-2,93:-2,111:-2},3:{59:-1.4,65:1.9,77:-.6,142:.35,162:-1.4,171:-1.2,172:2.4},4:{74:-1,75:-1,76:-1,99:4}}
override={
 1:{2:'Gradient',6:'Unknown update   ΔW = O(S, G·a)',9:'Readouts at multiple depths',10:'Δf₁, Δf₂, …, Δf_{R} on diagnostic prompts',11:'1   Infer update coordinates',33:'2   Fit the weighting rule and momentum',34:'Across episodes   u_{i} → ẑ_{i} → Û(u), λ̂',35:'Test on new trajectories',156:'c  Small-model transfer',57:'d  Ouro-1.4B receiver test'},
 2:{24:'a  Interaction   I_{f} = I_{learning} + I_{readout}',25:'b  Separating learning from readout curvature',26:'Calibrated',27:'inverse',51:'Invert, then',52:'differentiate',53:'Curved readout',54:'Raw · additive',55:'Flat response',56:'Inverted · additive',57:'Both effects',58:'Raw · coupled',59:'Interaction',60:'Inverted · coupled',82:'Size error',83:'68.3% → 9.6%',93:'Spurious mixed / first-order term',98:'d  Zero-interaction control',99:'Direct ratio',100:'Inverted ratio',121:'Qwen2.5-1.5B',122:'0.57% error',128:'R² = 0.994',129:'e  Finite-difference calibration',111:'p·c (spur.)'},
 3:{0:'a  Forward reads and backward writes in the shared core',29:'Call 4 changes the depth-1 readout on the next pass (s1, r4)',31:'Matched write/read',32:'Lower (s>r)',33:'Early write → deep read',34:'Upper (s<r)',35:'Late write → early read',52:'Calibrated M (64×28)',94:'Strong upper triangle',95:'Shared core',121:'Upper triangle = 0',122:'Untied layers',143:'27/27 paths correct   |   Mean cosine 0.9958',171:'GRPO-like (79.7M)',172:'Smooth 12D',176:'d  Recovery by core-call budget (Ouro-1.4B)'},
 4:{127:'Update error (24 items)',128:'Coefficient error',65:'21.72',67:'18.84',69:'20.05',71:'20.47',74:'Linear, autonomous',75:'Nonlinear, autonomous',76:'Nonlinear, fixed answers',99:'Unprepared, rank 6/7',90:'Estimated peer coefficient'},
 7:{31:'GN (σ = 0)',33:'GN (σ = 0.01)',15:'h   Prospective selection (σ = 0.01)',29:'i   Linear and damped Gauss–Newton fits'},
}
def render(n):
 d=fitz.open(root/'sources'/('plot%02d.pdf'%n));p=d[0];arr=getspans(p)
 w=widths[n];scale=w/459;conv=459/p.rect.width;hh=p.rect.height*conv
 gap=[(0,hh,0)] if n!=6 else [(0,175,0),(218,404,43),(410,hh,49)]
 h=(hh-gap[-1][-1])*scale
 # Remove the text-layer operators only, retaining axes, curves, symbols and other drawing paths.
 for ref in set(p.get_contents()+[x[0] for x in p.get_xobjects()]):
  st=d.xref_stream(ref)
  if not st:continue
  st=re.sub(rb'(?<!\S)BT\b.*?\bET(?!\S)',b' ',st,flags=re.S)
  d.update_stream(ref,st)
 doc=fitz.open();page=doc.new_page(width=w,height=h)
 for a,b,cut in gap:
  page.show_pdf_page(fitz.Rect(0,(a-cut)*scale,w,(b-cut)*scale),d,0,clip=fitz.Rect(0,a/conv,p.rect.width,b/conv))
 shape=page.new_shape();boxlist=[]
 def write(x,y,text,sz=5.13,font='ar',color=(.09,.15,.22),angle=0,align='center',idx=-1,limit=None):
  x*=scale;y=(y-(43 if n==6 and 210<y<410 else 49 if n==6 and y>=410 else 0))*scale
  # Superscripts and subscripts are moved on the baseline but stay legible.
  chunks=[];sub=0
  for s in re.split(r'([_^]\{.*?\})',text):
   if not s:continue
   sub=1 if s.startswith('_{') else -1 if s.startswith('^{') else 0
   if sub:s=s[2:-1]
   fs=max(5.10,sz*.80) if sub else sz
   for c in s:
    name=font if fonts2[font].has_glyph(ord(c)) else 'sym'
    if not fonts2[name].has_glyph(ord(c)):print('MISSING',n,idx,c)
    if chunks and chunks[-1][:3]==[name,fs,sub]:chunks[-1][-1]+=c
    else:chunks.append([name,fs,sub,c])
  length=sum(fonts2[k].text_length(t,fontsize=f) for k,f,r,t in chunks)
  if limit and length>limit*scale:print('WIDTH',n,idx,text,round(length,1),round(limit*scale,1))
  a=math.radians(angle);dx,dy=math.cos(a),-math.sin(a)
  dist=0 if align=='left' else -length if align=='right' else -length*.5
  if abs(angle)<.1:
   x=min(w-1-length-dist,max(1-dist,x))
   boxlist.append((idx,fitz.Rect(x+dist,y-sz*.73,x+dist+length,y+sz*.08),text))
  for name,fs,r,s in chunks:
   move=r*(1.5 if r>0 else 2.1)
   pt=fitz.Point(x+dx*dist-dy*move,y+dy*dist+dx*move)
   shape.insert_text(pt,s,fontsize=fs,fontname=name,fontfile=str(ff[name]),color=color,morph=(pt,fitz.Matrix(angle)) if angle else None)
   dist+=fonts2[name].text_length(s,fontsize=fs)
 for i,(s,l) in enumerate(arr):
  if n==2 and i in (121,122,128):continue
  if n==5 and 28<=i<=37:continue
  if n==9 and (13<=i<=21 or 41<=i<=51 or 73<=i<=77 or 105<=i<=108):continue
  if n==11 and (103<=i<=110 or i in [135,136]):continue
  if n==1 and (12<=i<=32 or 78<=i<=103 or 109<=i<=115 or 118<=i<=122 or 126<=i<=148 or 158<=i<=165):continue
  if n==2 and 28<=i<=50 or n==3 and 15<=i<=28:continue
  t=override.get(n,{}).get(i,s['text']).strip()
  ox,oy=[v*conv for v in s['origin']];size=s['size']*conv
  bold='Bold' in s['font']
  f='ab' if bold else 'ai' if 'Oblique' in s['font'] else 'ar'
  col=fitz.sRGB_to_pdf(s['color'])
  angle=-math.degrees(math.atan2(l[1],l[0]))
  x=(s['bbox'][0]+s['bbox'][2])*conv/2 if not angle else ox
  y=oy+offsets.get(n,{}).get(i,0);x+=hoff.get(n,{}).get(i,0)
  sz=min(6.97,max(5.12,size*scale))
  if n in (2,3) and not angle and size<4.35: y+=.33
  if n==3 and (37<=i<=51 or i==175):sz=5.1
  if n==1 and i in (53,54,55,56,171):x=313
  if n==2 and i in (66,67,68,69,70,71,72,73):x=32.9
  if n==2 and i in (53,55,57,59):x=287.9 if i in [53,57] else 412.3
  if n==4 and i in (65,67,69,71):x+=.15
  if n==4 and i in (65,69,71):y-=3.8
  if n==4 and i in (65,69,71):x+=3
  if n==4 and i in (118,120,122,124):x-=2.1
  if n==2 and i in (14,18,20,22,66,68,70):t=t.replace('I_U','I_{U}').replace('U_add','U_{add}').replace('I_readout','I_{readout}').replace('I_learning','I_{learning}').replace('∂_xy','∂_{xy}')
  if n==3 and i in (2,5,9,13):t='F_{W}(h_{'+str([2,5,9,13].index(i))+'})'
  align='left' if angle else 'right' if (n==2 and 66<=i<=73 or n==1 and i in [53,54,55,56,171]) else 'center'
  if n==7 and i in [16,17,30,31,32,33]:align='left';x=ox
  if n==4 and i in [16,17,18,19,20,47,48,49,50,74,75,76,101,102,127,128]:align='left';x=ox
  if n==2 and i in [99,100,123,124,125,130] or n==3 and i in [145,146,147,171,172]:align='left';x=ox
  if bold and re.match(r'^[a-i]\s{2,}',t):
   write(ox,y,t[0],8,'ab',col,align='left',idx=i)
   write(ox+9,y,t[1:].strip(),max(5.6,sz),'ab',col,align='left',idx=i)
   continue
  if bold and re.fullmatch('[a-i]',t):sz=8
  write(x,y,t,sz,f,col,angle,align,i)
 if n==1:
  write(131.6,263.6,'A = J_{Q}V     ẑ_{i} = (A^{T}A + αI)^{−1}A^{T}y_{i}',5.95)
  write(153.5,87.2,'A = softmax_{row}(Q_{h}K_{h}^{T}/√d_{k} + mask)',5.9)
  write(153.5,102.5,'O = AV_{h}W_{O}',6.6,'ai')
  write(271,86.5,'F = H_{g}W_{down}',6.5,'ai')
  write(362,50.3,'κ = ⟨j, g⟩',6.3,'ai')
  write(415,50,'Δf_{s,q}',6.35,'ai',(.0,.42,.4))
  write(391,107,'y_{s,q,1} ≃ (η/4) ∑_{i} b_{i} κ_{sqi}',6.18)
  write(391,118,'b_{i} = (1 − λ)a_{i}',6.12)
  for k,c in enumerate('VOKQ'):write(199,202+14*k,'W_{'+c+'}',6.1,'ai')
 if n==2:
  page.draw_rect(fitz.Rect(323.75*scale,210*scale,367.65*scale,224*scale),color=None,fill=(1,1,1))
  page.draw_rect(fitz.Rect(324.4*scale,208.5*scale,367.2*scale,225.8*scale),width=.4,color=(.25,.22,.72),fill=(.94,.94,1))
  for j,t in enumerate(['Qwen2.5-1.5B','R² = 0.994','0.57% error']):write(345.8,213.6+j*5.1,t,5.1,'ab',(.2,.2,.64))
  write(350,79,'ẑ(u) = A^{†}y(u)',5.65)
  write(350,87.2,'b = (s₂ − s₁) /',5.15)
  write(350,93.4,'(1 + tanh(s₁/2))',5.15)
 if n==3:write(106.6,100,'Shared update     ΔW = η ∑_{r=1}^{4} m_{r} B_{r} β',5.9,'ab',(.76,.21,0))
 if n==5:
  write(343,90.4,'P_{⊥} y = P_{⊥} Mβ + P_{⊥} ε',6.4)
  write(343,101.3,'Recovery is unique if and only if rank(P_{⊥} M) = dim(β).',6.0)
 if n==9:
  for x,y,t,c in [(72,35.3,'12D  8×6 (0.949)',(.02,.45,.42)),(72,46.5,'16D  8×6 (0.900)',(.48,.21,.59)),(72,141.2,'16D  Final×12 (0.294)',(.2,.29,.52)),(292,41.6,'8×6 (0.84 s, 4× faster)',(.02,.45,.42)),(355,60,'Final×48 (3.38 s)',(.77,.33,.02)),(292,135.4,'Final×12',(.77,.33,.02)),(78,293.8,'27/27 exact paths, median R² = 0.9986',(.02,.45,.42)),(346,254.6,'5/5 positive (P = 0.03125)',(.02,.45,.42))]:
   write(x,y,t,5.16,'ab',c,align='left')
 if n==11:
  write(142,251.7,'RBF-GP   R² = 0.9960 at t = 16',5.15,'ab',(.02,.45,.42))
  write(389,378.2,'Full-param cos ↑',5.14)
 shape.commit()
 for j,(idx,r,s) in enumerate(boxlist):
  for k,b,v in boxlist[:j]:
   inter=r&b
   if not inter.is_empty and inter.width>.38 and inter.height>1.1:print('OVERLAP',n,idx,k,s,v,round(inter.width,1),round(inter.height,1))
 doc.subset_fonts();doc.save(out/f'nfig{n:02d}.pdf',garbage=4,deflate=True,clean=True)
 if os.getenv('PREVIEW'):
  with fitz.open(out/f'nfig{n:02d}.pdf') as saved:saved[0].get_pixmap(matrix=fitz.Matrix(960/w,960/w)).save(f'new{n}.png')
 print('SIZE',n,w,round(h,1))
if __name__=='__main__':
 for i in (map(int,sys.argv[1:]) if len(sys.argv)>1 else range(1,12)):render(i)
