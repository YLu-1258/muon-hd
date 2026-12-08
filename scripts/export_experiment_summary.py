"""Export EXPERIMENT_SUMMARY.md, including its figures, to a standalone PDF."""
import html
import argparse
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('source',nargs='?',type=Path,default=Path('EXPERIMENT_SUMMARY.md'))
source=parser.parse_args().source
target=source.with_suffix('.pdf')
font_dir=next(Path('.venv/lib').glob('python*/site-packages/matplotlib/mpl-data/fonts/ttf'))
pdfmetrics.registerFont(TTFont('SummarySans',str(font_dir/'DejaVuSans.ttf')))
pdfmetrics.registerFont(TTFont('SummarySans-Bold',str(font_dir/'DejaVuSans-Bold.ttf')))
pdfmetrics.registerFontFamily('SummarySans',normal='SummarySans',bold='SummarySans-Bold',italic='SummarySans',boldItalic='SummarySans-Bold')
styles=getSampleStyleSheet()
for style in styles.byName.values():
    style.fontName='SummarySans'
styles['BodyText'].fontSize=9
styles['BodyText'].leading=13
styles['BodyText'].spaceAfter=7
styles['Heading1'].fontSize=18
styles['Heading2'].fontSize=12
cell=ParagraphStyle('cell',fontName='SummarySans',fontSize=7.6,leading=10)
temporary=target.with_suffix('.pdf.tmp')
doc=SimpleDocTemplate(str(temporary),pagesize=A4,rightMargin=38,leftMargin=38,topMargin=36,bottomMargin=36,
                      title='Llama experiments: summary and results',author='Muon hypergradient experiments')


def inline(text):
    text=re.sub(r'\[([^\]]+)\]\([^)]+\)',r'\1',text)
    text=html.escape(text)
    text=re.sub(r'\*\*(.+?)\*\*',r'<b>\1</b>',text)
    return re.sub(r'`([^`]+)`',r'<font name="Courier">\1</font>',text)


story=[]
lines=source.read_text().splitlines()
i=0
while i<len(lines):
    line=lines[i].strip()
    i+=1
    if not line: continue
    image=re.fullmatch(r'!\[([^\]]*)\]\(([^)]+)\)',line)
    if image:
        story.extend([PageBreak(),Paragraph(inline(image.group(1)),styles['Heading2']),Spacer(1,12)])
        picture=Image(str(source.parent/image.group(2)))
        scale=min(doc.width/picture.imageWidth,(doc.height-65)/picture.imageHeight)
        picture.drawWidth=picture.imageWidth*scale
        picture.drawHeight=picture.imageHeight*scale
        story.append(picture)
        continue
    if line.startswith('|'):
        block=[line]
        while i<len(lines) and lines[i].strip().startswith('|'):
            block.append(lines[i].strip());i+=1
        rows=[]
        for row in block:
            cells=[x.strip() for x in row.strip('|').split('|')]
            if all(re.fullmatch(r':?-+:?',x) for x in cells): continue
            rows.append([Paragraph(inline(x),cell) for x in cells])
        table=Table(rows,colWidths=[doc.width/len(rows[0])]*len(rows[0]),repeatRows=1,hAlign='LEFT')
        table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e8eef8')),
            ('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,0),.6,colors.HexColor('#94a3b8')),
            ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f8fafc')]),
            ('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),
            ('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
        story.extend([table,Spacer(1,10)])
    elif line.startswith('# '): story.append(Paragraph(inline(line[2:]),styles['Heading1']))
    elif line.startswith('## '): story.append(Paragraph(inline(line[3:]),styles['Heading2']))
    elif line.startswith('- '): story.append(Paragraph(inline(line[2:]),styles['BodyText'],bulletText='•'))
    else: story.append(Paragraph(inline(line),styles['BodyText']))


def footer(canvas,doc):
    canvas.setFont('SummarySans',8)
    canvas.setFillColor(colors.HexColor('#64748b'))
    canvas.drawString(38,20,'Llama 3.2 1B — experiment summary')
    canvas.drawRightString(A4[0]-38,20,str(doc.page))


doc.build(story,onFirstPage=footer,onLaterPages=footer)
temporary.replace(target)
print(target.resolve())
