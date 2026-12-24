"""Rebuild the two channel atlases directly from the published R10 bundle."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.backends.backend_pdf import PdfPages
import pymupdf as pdf

mpl.rcParams.update({'font.family':'Arial','pdf.fonttype':42,'svg.fonttype':'none','pdf.compression':6,'savefig.facecolor':'white'})



ink='#162f43'
gray='#425f72'
teal='#00786e'
muted='#d3dfe4'



eventmap=LinearSegmentedColormap.from_list('spike',['#ec9034','#ffce65','#66d1ac','#228a9b','#36598a','#263858'],N=30)
silent='#0f1c2f'

def montage(x,side,gap,fill):
    n,h,w=x.shape[:3]
    assert n==side*side and h==w
    a=np.full((side*(h+gap)-gap,)*2+x.shape[3:],fill,dtype=x.dtype)
    for ix,block in enumerate(x):
        r,c=divmod(ix,side)
        y=r*(h+gap);z=c*(h+gap)
        a[y:y+h,z:z+h]=block
    return a

lut=np.vstack([(np.array(mpl.colors.to_rgb(silent))*255).astype('uint8'),eventmap(np.arange(30),bytes=True)[:,:3]])

def detail(book,r,j,data):
    k=r['k']
    Wmm=173.8
    Hmm=201
    F=Figure(figsize=(Wmm/25.4,Hmm/25.4),dpi=150,facecolor='white')
    def txt(x,y,s,size=8,weight='normal',color=ink,ha='left'):
        F.text(x/Wmm,1-y/Hmm,s,ha=ha,va='center',fontsize=size,color=color,fontweight=weight)
    def ax(x,y,w,h):
        z=F.add_axes([x/Wmm,1-(y+h)/Hmm,w/Wmm,h/Hmm])
        z.set_axis_off()
        return z
    def rect(x,y,w,h,fc):
        F.add_artist(Rectangle((x/Wmm,1-(y+h)/Hmm),w/Wmm,h/Hmm,transform=F.transFigure,facecolor=fc,linewidth=0,zorder=1))
    def line(y):rect(6.5,y,Wmm-13,.20,muted)
    def raster(im,x,y,w,h):
        a=ax(x,y,w,h)
        a.imshow(im,interpolation='none',aspect='auto',origin='upper',resample=False)
    txt(6.5,6.2,f'Conv{j}     {len(data)} feature maps',10.5,'bold')
    txt(167.3,6.2,f"R10    /    {k}-class    /    {r['category'].capitalize()}    /    {r['split']}",8.5,'bold',teal,'right')
    orig='Recorded R10 events' if j==3 and r['noise']>0 else 'CPU reconstruction'
    note=f"{r['src'].split('/')[-1]}     /     {r['noise']}% replacement     /     {data.shape[-1]} \u00d7 {data.shape[-1]} sites per channel     /     {orig}"
    txt(6.5,12,note,8.25,color=gray)
    line(16)
    colors=lut[data]
    rgb=montage(colors,2 if j==1 else 20,{1:8,2:2,3:1}[j],255)
    left=13.6
    top=24
    size=153.7
    n=2 if j==1 else 20
    for i in range(n):
        offset=size*(i*(colors.shape[1]+(rgb.shape[0]-n*colors.shape[1])/(n-1))+.5*colors.shape[1])/rgb.shape[0]
        txt(left+offset,20.4,'+'+str(i),8,color=gray,ha='center')
        txt(11.8,top+offset,str(i*n),8,color=gray,ha='right')
    raster(rgb,left,top,size,size)
    txt(6.5,182.4,'Channel number = row label + column offset',8,color=gray)
    nactive=np.count_nonzero(np.any(data>0,axis=(1,2)))
    txt(167.3,182.4,f'{nactive} of {len(data)} channels fired',8,color=gray,ha='right')
    base=186.5
    line(base)
    txt(6.5,base+5.3,'First spike bin',9,'bold')
    rect(36,base+3.7,4.2,3.2,silent)
    txt(42,base+5.3,'Silent',8,color=gray)
    for t in range(30):
        rect(58+t*109/30,base+3.7,109/30+.01,3.2,eventmap(t))
    for b in [1,5,10,15,20,25,30]:
        txt(58+(b-.5)*109/30,base+10.2,str(b),8,color=gray,ha='center')
    book.savefig(F)
    F.clear()

def rebuild(k, archive, output):
    prefix = f"R10_{k}class"
    rows = list(csv.DictReader(archive.read(prefix + "_images.csv").decode().splitlines()))
    with np.load(io.BytesIO(archive.read(prefix + "_first_spike_bins.npz"))) as z:
        layers = [z[f"conv{j}"] for j in (1, 2, 3)]
    for layer, shape in zip(layers, [(4, 262), (400, 30), (400, 15)]):
        channels, width = shape
        if layer.shape != (7*k, channels, width, width) or layer.max() > 30:
            raise ValueError("Invalid layer array")
    if len(rows) != 7*k:
        raise ValueError("Unexpected number of image rows")
    for i, row in enumerate(rows):
        if int(row["map_index"]) != i:
            raise ValueError("Unexpected row order")
        row["noise"] = int(row["noise"])
    classes = list(dict.fromkeys(row["category"] for row in rows))
    mem=io.BytesIO()
    toc=[]
    count=0
    with PdfPages(mem,metadata={'Title':f'R10 / {k}-class / Clean and noisy / All 804 channels'}) as out:
        for c in classes:
            toc.append([1,c.capitalize(),count+1])
            for j in (1,2,3):
                toc.append([2,f'Conv{j}',count+1])
                for idx,r in enumerate(rows):
                    if r['category']!=c:continue
                    count+=1
                    toc.append([3,r['split']+' / '+(str(r['noise'])+'%' if r['noise'] else 'Clean'),count])
                    detail(out,r,j,layers[j-1][idx])
    with pdf.open(stream=mem.getvalue(),filetype='pdf') as doc:
        doc.set_toc(toc)
        doc.save(output/f'R10_{k}class_all_channels.pdf',garbage=4,deflate=True)
        print(k,len(doc),flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    metadata = Path(__file__).resolve().parents[1] / "metadata" / "release.json"
    expected = json.loads(metadata.read_text())["R10_corrected_figures.zip"]["sha256"]
    if hashlib.sha256(args.bundle.read_bytes()).hexdigest() != expected:
        raise ValueError("Bundle checksum mismatch")
    args.output.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.bundle) as archive:
        for task in (3, 4):
            rebuild(task, archive, args.output)
