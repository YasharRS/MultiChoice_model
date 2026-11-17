"""Replot saved numeric results with Persian numbered keys and direct callouts."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import unicodedata
os.environ['MPLBACKEND']='Agg'
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch
import numpy as np


def fa(text):
    """Visual RTL shaping for short, all-Persian labels, without mixed digits.

    Presentation forms come from Unicode compatibility mappings. Numeric badges
    are separate text objects, so this helper need not implement mixed bidi text.
    """
    forms={}
    for start,end in ((0xFB50,0xFE00),(0xFE70,0xFF00)):
        for code in range(start,end):
            glyph=chr(code);name=unicodedata.name(glyph,'')
            base=unicodedata.normalize('NFKC',glyph)
            for kind in ('ISOLATED','FINAL','INITIAL','MEDIAL'):
                if len(base)==1 and name.endswith(kind+' FORM'):
                    forms.setdefault(base,{})[kind]=glyph
    result=[]
    for i,char in enumerate(text):
        available=forms.get(char,{})
        before=forms.get(text[i-1],{}) if i else {}
        after=forms.get(text[i+1],{}) if i+1<len(text) else {}
        left=('INITIAL' in before and 'FINAL' in available)
        right=('INITIAL' in available and 'FINAL' in after)
        kind='MEDIAL' if left and right else 'FINAL' if left else 'INITIAL' if right else 'ISOLATED'
        result.append(available.get(kind,char))
    return ''.join(result)[::-1]


def pin(path):
    return dict(path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--report',type=Path,required=True)
    cli.add_argument('--output',type=Path,required=True)
    args=cli.parse_args()
    if args.output.exists() or args.output.with_suffix('.json').exists():
        raise FileExistsError('Preserve existing displays')
    report=json.loads(args.report.read_bytes())
    if report['schema']!='threeway_human_preprocessing_frozen_native_comparison_v1':
        raise ValueError('Unexpected saved comparison')
    font=FontProperties(fname='C:/Windows/Fonts/tahoma.ttf')
    colors={'one':'#d8790c','two':'#23344b','three':'#9749b7','model':'#008b91','subset':'#81858a'}
    fig,axes=plt.subplots(2,4,figsize=(16,11.8))
    x=np.array([68,74,80,86,92])
    specs=[('accuracy','accuracy_percent',100,'دقت انتخاب',(0,100)),
           ('DT','DT_ms',1000,'زمان تصمیم',None),('RT',None,1000,'زمان واکنش انسان',None),
           ('C','C',1,'اطمینان',(0,100))]
    fig.suptitle(fa('تعریف سه روش پاکسازی و مقایسه با مدل ونگ'),fontproperties=font,fontsize=20,y=.986)
    cards=[(.04,'1','اقتباس از روش روشن','one',[
                'تصاویر با بیشترین واریانس اطمینان بین افراد',
                'بیست و دو و نیم درصد تصاویر غربال شدند',
                'سه گزینه: صد و بیست و دو تصویر',
                'چهار گزینه: صد و شصت و دو تصویر',
                'فقط اطمینان این تصاویر از تحلیل کنار گذاشته شد',
                'انتخاب و زمان تصمیم و واکنش حفظ شدند']),
           (.355,'2','فقط اطمینان نامعتبر','two',[
                'فقط اطمینان گمشده یا غیرعددی',
                'خارج از بازه یا دارای خطای مستند ثبت نامعتبر است',
                'اطمینان کم یا زیاد و پاسخ غلط حفظ شدند',
                'اختلاف بین افراد باعث حذف نشد',
                'کندی زمان تصمیم به تنهایی دلیل حذف اطمینان نیست',
                'نتیجه: هیچ مقدار اطمینانی نامعتبر نبود']),
           (.67,'3','حذف کل ترایال','three',[
                'چهار خروجی: زمان تصمیم و واکنش و انتخاب و اطمینان',
                'نامعتبر بودن هر کدام یا زمان بسیار کند',
                'باعث حذف کل ترایال و هر چهار خروجی آن شد',
                'پاسخ غلط و اطمینان مجاز آوتلایر حساب نشدند',
                'زمان ها جداگانه برای هر فرد غربال شدند',
                'حذف بیست ترایال در سه گزینه و صد و یازده در چهار گزینه'])]
    for left,n,title,color,lines in cards:
        fig.add_artist(FancyBboxPatch((left,.715),.29,.235,transform=fig.transFigure,
            boxstyle='round,pad=.008',fc=colors[color],ec=colors[color],alpha=.06,zorder=-1))
        fig.text(left+.022,.922,n,fontsize=17,ha='center',va='center',color='white',
                 bbox=dict(boxstyle='circle,pad=.4',fc=colors[color],ec='none'))
        fig.text(left+.165,.922,fa(title),fontproperties=font,fontsize=14,ha='center',color=colors[color])
        for line,y in zip(lines,(.884,.856,.828,.8,.772,.744)):
            fig.text(left+.145,y,fa(line),fontproperties=font,fontsize=10.3,ha='center',color='#364554')
    fig.text(.29,.682,r'$\log(t)>Q_3+3\,IQR$',fontsize=12,ha='center',color='#526072')
    fig.text(.66,.682,fa('قاعده زمان بسیار کند در روش سوم برای هر فرد و هر تکلیف'),
             fontproperties=font,fontsize=11,ha='center',color='#526072')
    fig.text(.19,.644,'M',color=colors['model'],fontsize=13,weight='bold')
    fig.text(.31,.644,fa('مدل ونگ ثابت'),fontproperties=font,fontsize=12,ha='center',color=colors['model'])
    fig.text(.56,.644,'M*',color=colors['subset'],fontsize=13,weight='bold')
    fig.text(.74,.644,fa('همان مدل روی تصاویر باقی مانده روش روشن'),fontproperties=font,fontsize=12,ha='center',color=colors['subset'])
    for row,task in enumerate(('3class','4class')):
        t=report['tasks'][task];branches=t['branches']
        for col,(field,mfield,scale,title,limits) in enumerate(specs):
            ax=axes[row,col]
            human={}
            for branch,key,marker,ls in [('invalid_C_only','two','o','-'),
                    ('roshan_variance_C_only','one','^',':'),('any_endpoint_whole_trial','three','s','--')]:
                y=np.asarray(branches[branch]['human'][field]).mean(0)*scale
                human[key]=y
                if key!='one' or field=='C':
                    ax.plot(x,y,color=colors[key],marker=marker,ls=ls,lw=2,ms=4)
            if mfield:
                model=np.asarray(branches['raw']['model']['candidate'][mfield]).mean(0)
                ax.plot(x,model,color=colors['model'],marker='D',lw=2.2,ms=4)
                ax.annotate('M',xy=(x[1],model[1]),xytext=(-3,14),textcoords='offset points',
                            color=colors['model'],fontsize=11,weight='bold')
                if field=='C':
                    selected=np.asarray(branches['roshan_variance_C_only']['model']['candidate'][mfield]).mean(0)
                    ax.plot(x,selected,color=colors['subset'],marker='x',ls=':',lw=2,ms=4)
                    ax.annotate('M*',xy=(x[3],selected[3]),xytext=(-12,10),textcoords='offset points',
                                color=colors['subset'],fontsize=10,weight='bold')
            else:
                ax.text(.04,.93,fa('این ستون فقط انسان است'),transform=ax.transAxes,
                        fontproperties=font,fontsize=10,color='#657080',va='top')
            if field=='C':
                calls=[('1','one',28,24),('2','two',28,0),('3','three',28,-24)]
            else:
                calls=[('1 = 2','two',27,20),('3','three',27,-12)]
            for label,key,dx,dy in calls:
                ax.annotate(label,xy=(x[-1],human[key][-1]),xytext=(dx,dy),textcoords='offset points',
                    color=colors[key],ha='center',va='center',fontsize=10,weight='bold',
                    bbox=dict(boxstyle='round,pad=.22',fc='white',ec=colors[key],alpha=.96),
                    arrowprops=dict(arrowstyle='-',color=colors[key],lw=.9))
            ax.set_title(fa(title),fontproperties=font,fontsize=12)
            ax.set_xlim(67,97);ax.set_xticks(x);ax.grid(alpha=.16)
            ax.spines[['top','right']].set_visible(False)
            if limits:ax.set_ylim(limits)
            else:
                lo,hi=ax.get_ylim();ax.set_ylim(lo-(hi-lo)*.08,hi+(hi-lo)*.08)
            if col==0:
                ax.set_ylabel(fa('سه گزینه' if row==0 else 'چهار گزینه'),fontproperties=font,fontsize=14)
            if row==1:ax.set_xlabel(fa('درصد نویز تصویر'),fontproperties=font,fontsize=11)
            if field in ('DT','RT'):ax.text(.03,.025,'ms',transform=ax.transAxes,fontsize=9,color='#657080')
    fig.text(.5,.057,fa('در دقت و زمان روش روشن با حالت دوم یکی است چون فقط اطمینان را غربال کرده است'),fontproperties=font,fontsize=11,ha='center')
    fig.text(.5,.03,fa('این نمودار فقط میانگین نتایج قبلی را نشان می دهد و مدل دوباره برازش نشده است'),fontproperties=font,fontsize=10,ha='center',color='#657080')
    fig.subplots_adjust(left=.05,right=.975,top=.595,bottom=.117,hspace=.36,wspace=.29)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output,dpi=160,facecolor='white');plt.close(fig)
    receipt=dict(schema='detailed_Persian_preprocessing_display_v1',report=pin(args.report),
        code=pin(Path(__file__)),figure=pin(args.output),
        labels={'1':'Human Roshan confidence-only image screen','2':'Human invalid-confidence-only equals raw',
                '3':'Human any-endpoint whole-trial removal','M':'Fixed native candidate full corpus',
                'M*':'Same native candidate with Roshan confidence image mask'},new_fits=0,new_masks=0)
    with args.output.with_suffix('.json').open('x',encoding='utf-8') as f:
        json.dump(receipt,f,indent=2);f.write('\n')
    print(args.output.resolve())


if __name__=='__main__':main()
