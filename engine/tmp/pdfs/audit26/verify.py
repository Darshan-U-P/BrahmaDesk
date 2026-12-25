from scan import *
import pypdfium2 as pdf
from PIL import Image,ImageDraw
d=pdf.PdfDocument(str(next(out.glob('*.pdf'))))
canvas=Image.new('RGB',(9*135,((len(d)+8)//9)*195),'#ddd')
for i,page in enumerate(d):
    t=page.get_textpage().get_text_range()
    if len(t)<200:print('tiny',i+1,len(t))
    im=page.render(scale=0.225).to_pil()
    canvas.paste(im,((i%9)*135,i//9*195))
    if i+1 in [2,5,16,26,31,41,63]:
        page.render(scale=1.12).to_pil().save(work/f'p{i+1}.png')
canvas.save(work/'preview.png')
print(len(d),len(list(d.get_toc())))

