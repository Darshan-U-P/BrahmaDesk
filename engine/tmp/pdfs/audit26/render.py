from scan import *
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph,Table,TableStyle
from reportlab.lib.styles import ParagraphStyle
from html import escape
import io
def rd(f):return (work/f).read_text(encoding='utf-8-sig').strip()
def write(f,s):(out/f'BhramaEngine_{f}.md').write_text(s+'\n',encoding='utf8')
audit=sorted([x.split('|') for x in rd('find.txt').splitlines()],key=lambda r:['High','Medium','Low'].index(r[0]))
intro='Static findings, ordered by severity. Seven high, ten medium and two low. No critical defect was established. High denotes potential lifetime, availability, exposure or silent correctness impact. Medium covers conditional failure and reliability risks. Low identifies performance or validation gaps. No reproduction attempts were made.'
print(Counter(x[0] for x in audit))
def issue(i):
 sev,title,where,reason,when,fix=audit[i]
 return f'## F{i+1:02}   {sev}   /   {title}\n~{where}\n{reason}\n**Condition**  {when}\n**Recommendation**  {fix}\n'
review=''.join('# 28  Reliability audit   /   '+str(j+1)+' of 7\n'+(intro+'\n' if not j else '')+''.join(issue(i) for i in ids) for j,ids in enumerate([range(2),range(2,5),range(5,8),range(8,11),range(11,14),range(14,17),range(17,19)]))
review+='\n## Limits of static inspection\nNo general leak-free, race-free or deadlock-free guarantee is warranted. In particular, allocator high-water behavior, event failures, concurrent device ownership and abandoned requests require instrumentation. Header validation, scoped block pins, cache resets, checksum checks and worker joins already mitigate some failures.\n'
write('Audit_Findings',('# BhramaEngine reliability audit\n'+review).replace('\n~','\nSource: ').replace('\n','\n\n'))
status=rd('status.md')
write('Implementation_Status',re.sub(r'(?m)^([^\n|].*)$',r'\1\n',status.replace('\n~','\nEvidence: ')))
for name,file in [('R','segoeui'),('B','segoeuib'),('M','consola')]:
 pm.registerFont(TTFont(name,'C:/Windows/Fonts/'+file+'.ttf'))
W,H=595,842
navy='#10243A';teal='#007A76';blue='#3759B0';ink='#1D3449';slate='#455E72';light='#EDF4F7';white='#FFFFFF'
def col(c):return colors.HexColor(c)
def box(x,y,w,h,fill,r=0):
 c.setFillColor(col(fill));c.roundRect(x,y,w,h,r,fill=1,stroke=0)
def label(x,y,s,n=10,f='R',color=ink,right=False):
 c.setFillColor(col(color));c.setFont(f,n)
 (c.drawRightString if right else c.drawString)(x,y,str(s))
def para(s,n=10.6,font='R',color=ink,lead=1.39):
 s=escape(s).replace('**Condition**','<font name="B">Condition</font>').replace('**Recommendation**','<font name="B">Recommendation</font>')
 return Paragraph(s,ParagraphStyle('x',fontName=font,fontSize=n,leading=n*lead,textColor=col(color),splitLongWords=1))
def table(rows,small):
 size=len(rows[0]); fractions={2:[.30,.70],3:[.27,.33,.40],4:[.26,.17,.17,.40],6:[.235,.09,.15,.15,.16,.215]}.get(size,[1/size]*size)
 if rows[0][0]=='Line':fractions=[.10,.19,.71]
 if rows[0]==['Path','Lines']:fractions=[.84,.16]
 if rows[0][0]=='Priority':fractions=[.12,.35,.53]
 if rows[0][0]=='Directory':fractions=[.36,.11,.53]
 if rows[0][0]=='Option or variable':fractions=[.56,.44]
 data=[[para(t,8.45 if small else 9.25,'B' if not i or not j else 'R',white if not i else ink,1.27) for j,t in enumerate(row)] for i,row in enumerate(rows)]
 t=Table(data,colWidths=[509*f for f in fractions])
 t.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('BACKGROUND',(0,0),(-1,0),navy),('ROWBACKGROUNDS',(0,1),(-1,-1),[light,'#F8FAFC']),('LINEBELOW',(0,0),(-1,-1),.6,col(white)),('TOPPADDING',(0,0),(-1,-1),4.5),('BOTTOMPADDING',(0,0),(-1,-1),4.5)]))
 return t
def art(s,y):
 z=s.split('|')
 if z[0]=='@flow':
    label(43,y-12,z[1],10,'B',teal)
    for i in range(2,len(z),3):
        Y=y-48-33*((i-2)//3)
        for x,w,v in zip([43,183,364],[134,175,188],z[i:i+3]):
            box(x,Y,w,27,navy if x==43 else light,4)
            label(x+8,Y+10,v,min(9.3,(w-14)*10/pm.stringWidth(v,'B',10)),'B',white if x==43 else ink)
        label(357,Y+10,'>',8,'B',teal)
        if i+3<len(z):box(58,Y-6,2,6,teal)
 elif z[0]=='@chart':
    label(43,y-14,'DECODE   /   TOKENS PER SECOND',9,'B',teal)
    for k,(t,a,b) in enumerate([('640 MiB   /   16 tokens',14.925,14.031),('640 MiB   /   48 tokens',10.481,10.677),('256 MiB   /   32 tokens',1.828,1.828)]):
        Y=y-39-k*48
        label(43,Y-8,t,9.2,'B')
        for j,v in enumerate((a,b)):
            yy=Y-16*j
            label(165,yy,'ON' if j else 'OFF',8,'B',slate)
            box(190,yy-2,v*20,11,teal if j else blue,2);label(196+v*20,yy,str(v),8,'M')
 else:
    for j in range(3):
        x=43+j*172;box(x,y-72,165,72,light,5)
        label(x+12,y-33,z[1+j*2],23,'B',teal);label(x+12,y-55,z[2+j*2],9,'B')
def blocks(s,small=False):
 lines=s.splitlines();i=0
 while i<len(lines):
    l=lines[i].strip();i+=1
    if not l:continue
    if l.startswith('|'):
        arr=[l]
        while i<len(lines) and lines[i].startswith('|'):arr.append(lines[i]);i+=1
        rows=[[x.strip() for x in t.strip('|').split('|')] for t in arr if not t.startswith('|---')]
        for start in range(1,len(rows),20 if small else 40):
            t=table([rows[0]]+rows[start:start+(20 if small else 40)],small)
            yield (t,t.wrap(509,800)[1],9,False)
        continue
    if l.startswith('@'):
        height=180 if l=='@chart' else 22+33*((len(l.split('|'))-2)//3) if l.startswith('@flow') else 76
        yield(l,height,10,False);continue
    head=l.startswith('#')
    if head:p=para(l.lstrip('# '),11 if small else 13,'B',teal,1.22)
    elif l.startswith('~'):p=para(l[1:],8.8,'M',slate,1.27)
    elif l.startswith('- '):p=para('•  '+l[2:],10.6)
    else:p=para(l,9.25 if small else 10.7,'R',ink,1.34 if small else 1.39)
    yield (p,p.wrap(509,800)[1],5 if small else 8,head)
def header(title,section,idx):
 global page
 page+=1
 label(43,802,'BHRAMAENGINE     /     SYSTEMS REFERENCE',8.6,'B',teal)
 label(552,802,section.upper(),8.6,'B',slate,True)
 box(43,787,509,1,'#CDDBE1')
 label(43,748,title,min(23,5050/pm.stringWidth(title,'B',10)),'B',navy)
 box(43,48,509,.8,'#CCD8E0')
 label(43,29,'WORKING TREE     /     51f2bf5 + local changes     /     22 DEC 2026',8,'B',slate)
 label(552,28,f'{page:02}',10,'B',navy,True)
 if idx:
    c.bookmarkPage(idx);c.addOutlineEntry(title,idx)
    nav.append((title,page,idx))
def render(title,s,small=False):
 idx='S'+str(len(nav));section='Inventory' if small else 'Technical audit' if title.startswith('28') else 'Architecture and evidence'
 header(title,section,idx)
 bb=list(blocks(s,small))
 total=sum(h+g for _,h,g,_ in bb)
 scale=1 if small else min(1,668/total)
 if scale<.87:print('tight',title,scale)
 y=726
 for i,(obj,h,g,head) in enumerate(bb):
    if y-(h+g+(50 if head else 0))*scale<53 and small:
        c.showPage();header(title+'  /  continued',section,None);y=726
    if isinstance(obj,str):art(obj,y)
    else:
        c.saveState();c.translate(43,y);c.scale(1,scale);obj.drawOn(c,0,-h);c.restoreState()
    y-=(h+g)*scale
    if y<48:print('overflow',title,y)
 c.showPage()
def cover():
 box(0,0,W,H,navy);box(44,756,48,5,'#3DD6BF')
 label(44,720,'ENGINEERING   /   TECHNICAL REFERENCE',11,'B','#7AE4D4')
 label(41,613,'BhramaEngine',52,'B',white)
 label(44,570,'Architecture and implementation audit',23,'R','#E0EBF5')
 label(44,529,'Native inference     /     CUDA     /     BhramaFlashKV',13,'R','#97BFDB')
 for k,(t,n) in enumerate([('SSD',12),('RAM',8),('VRAM',5)]):
    y=364-k*56;label(45,y+9,t,11,'B',white)
    for j in range(n):
        box(118+j*36,y,30,28,'#40D4BF' if j in (1,3,4) else '#2B4866',4)
    if k<2:
        for j in [1,3,4]:box(132+j*36,y-28,2,28,'#40D4BF')
 label(44,126,'22 DECEMBER 2026     /     WORKING TREE 51f2bf5 + LOCAL CHANGES',10,'B','#8FE3D7')
 label(44,90,'Source review and archived measurements   •   No new inference runs',11,'R',white)
 c.showPage()
def toc(old):
 label(43,790,'BHRAMAENGINE     /     READER GUIDE',9,'B',teal)
 label(43,738,'Contents',30,'B',navy)
 label(43,709,'Select any entry to jump to its section. Appendix paths are relative to Main/engine.',10)
 items=[x for x in old if not x[0].startswith('28 ') or '1 of 7' in x[0]]
 for i,(t,num,idx) in enumerate(items):
    x=43+(i//19)*261;y=668-(i%19)*31
    t=t.replace('   /   1 of 7','')
    label(x,y,t,min(9.5,2120/pm.stringWidth(t,'B',10)),'B')
    label(x+239,y,str(num),9,'B',teal,True)
    box(x,y-10,239,.5,'#DCE6EA');c.linkRect('',idx,(x,y-7,x+240,y+13),relative=0,thickness=0)
 label(43,42,'The companion source inventory includes the full path and checksum ledger.',9,'R',slate)
 c.showPage()
content='\n'.join([rd('body.md'),review,status,rd('end.md')])
app=rd('appendix.md').split('\n## ')[1:]
old=[]
for passno in range(2):
 c=Canvas(io.BytesIO() if not passno else str(out/'BhramaEngine_Complete_Technical_Documentation.pdf'),pagesize=(W,H))
 c.setTitle('BhramaEngine | Complete technical documentation');c.setAuthor('BhramaEngine engineering audit')
 page=2;nav=[];cover();toc(old)
 for sect in re.split(r'(?m)^# ',content)[1:]:
    t,s=sect.split('\n',1);render(t,s)
 for i,x in enumerate(app):
    t,s=x.split('\n',1)
    render('Appendix '+chr(65+i)+'   /   '+t[3:],s,True)
 c.save();old=nav
print('pages',page,'sections',len(nav))

