"""Render manuscript Figure 5 from the hourly proportions and endpoint histories."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

CORE = '#0072B2'
SECOND_CORE = '#795489'
TEAL = '#007E69'
BACKGROUND = '#A45619'
UNAVAILABLE = '#6B7785'
INK = '#27333D'
GRID = '#DCE3E9'
HISTORY_COLORS = (SECOND_CORE, '#409889', '#C7CBD8', BACKGROUND, '#8E969D')
HISTORY_HATCHES = ('', '', '//', '', '//')
KEYS = ('initial','final','continuous','bg_return','u_only_return','final_bg','final_u','new_from_bg','new_from_u')

TEXT = {
    'font': 'DejaVu Sans',
    'time': 'Time after TTX washout (h)',
    'current': 'Currently in the linked core',
    'persistent': 'Uninterrupted participation: $P_\\pi(t)$',
    'curve_title': '(a) Equal observed spans, different participation histories',
    'span': 'All five paths reach the window boundary: $T_\\pi=96$ h',
    'frac': 'Fraction of the initial core',
    'history_title': '(b) Initial-member histories at the endpoint',
    'new_title': '(c) Final-core members\noutside the initial cohort',
    'new_sub': 'Counts by initial state',
    'bg': 'BG',
    'u': 'U',
    'hist': ('Continuous', 'BG return', 'U-only return', 'Final BG', 'Final U'),
    'hist_note': 'Hatching marks U-only return or final U. U is not an observed departure.',
}


def style():
    return {
      'font.family':TEXT['font'], 'font.size':10,
      'axes.titlesize':11,'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9,
      'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#7C8994',
      'axes.linewidth':.65,'text.color':INK,'axes.labelcolor':INK,
      'xtick.color':INK,'ytick.color':INK,'pdf.fonttype':42,'ps.fonttype':42,
      'axes.unicode_minus':False,
    }


def history_figure(rows, pdf):
    t = TEXT
    with plt.rc_context(style()):
        fig=plt.figure(figsize=(8.45,6.10))
        outer=fig.add_gridspec(2,1,left=.105,right=.975,top=.825,bottom=.15,
                              height_ratios=(1,.98),hspace=.66)
        top=outer[0].subgridspec(1,5,wspace=.20)
        for i,row in enumerate(rows):
            ax=fig.add_subplot(top[i])
            x=np.asarray(row['times']); n=row['initial']
            ax.plot(x,np.asarray(row['current'])/n,color=CORE,lw=1.4)
            ax.step(x,np.asarray(row['persistent'])/n,color=SECOND_CORE,lw=1.6,where='post')
            ax.plot(x[-1],row['continuous']/n,'o',color=SECOND_CORE,ms=3)
            ax.axvline(120,color=UNAVAILABLE,lw=.9,ls=':')
            ax.set(xlim=(24,122),ylim=(0,1.03),xticks=(24,72,120),yticks=(0,.5,1))
            ax.grid(axis='y',color=GRID,lw=.65)
            ax.set_title(row['recording'],fontweight='bold',pad=7)
            if i==0:ax.set_ylabel(t['frac'])
            else:ax.tick_params(labelleft=False)
        fig.text(.105,.965,t['curve_title'],fontweight='bold',fontsize=11.5)
        fig.text(.105,.924,t['span'],fontsize=10.3)
        fig.legend([Line2D([],[],color=CORE,lw=1.6),Line2D([],[],color=SECOND_CORE,lw=1.6)],
                   [t['current'],t['persistent']],frameon=False,ncols=2,loc='upper left',
                   bbox_to_anchor=(.10,.912),fontsize=9.2,handlelength=2.4,labelspacing=.32)
        fig.text(.54,.46,t['time'],ha='center',fontsize=10)

        bottom=outer[1].subgridspec(1,2,width_ratios=(2.35,1),wspace=.24)
        bars=fig.add_subplot(bottom[0]); new=fig.add_subplot(bottom[1])
        for i,row in enumerate(rows):
            left=0
            for j,key in enumerate(KEYS[2:7]):
                width=row[key]/row['initial']
                bars.barh(i,width,left=left,height=.62,color=HISTORY_COLORS[j],
                          edgecolor='white',linewidth=.6,hatch=HISTORY_HATCHES[j])
                if j==0:
                    bars.text(left+width/2,i,f'{100*width:.1f}%',ha='center',va='center',
                              fontsize=9.0,color='white',fontweight='bold')
                left+=width
            assert np.isclose(left,1)
        bars.set(xlim=(0,1),ylim=(4.6,-.6),xticks=(0,.5,1),
                 xticklabels=('0','0.5','1.0'),yticks=range(5),
                 yticklabels=[f"{r['recording']}\n$n_0={r['initial']}$" for r in rows],xlabel=t['frac'])
        bars.set_title(t['history_title'],loc='left',fontweight='bold',pad=12,fontsize=10.6)
        bars.spines['left'].set_visible(False)
        bars.tick_params(axis='y',length=0,pad=5)
        new.set(xlim=(-.5,1.5),ylim=(4.6,-.6),xticks=(0,1),xticklabels=(t['bg'],t['u']),yticks=[])
        new.xaxis.tick_top();new.tick_params(axis='x',length=0,pad=4,labelsize=10)
        for i,row in enumerate(rows):
            new.text(0,i,str(row['new_from_bg']),ha='center',va='center',fontsize=11,color=TEAL)
            new.text(1,i,str(row['new_from_u']),ha='center',va='center',fontsize=11,color=UNAVAILABLE)
            new.axhline(i+.48,color=GRID,lw=.5)
        for s in new.spines.values():s.set_visible(False)
        new.set_title(t['new_title'], loc='left', fontweight='bold', pad=28,
                      fontsize=10.6, linespacing=1.06)
        new.text(.5,-.20,t['new_sub'],transform=new.transAxes,ha='center',fontsize=9)
        handles=[Patch(facecolor=c,edgecolor='white',hatch=h,label=l)
                 for c,h,l in zip(HISTORY_COLORS,HISTORY_HATCHES,t['hist'])]
        fig.legend(handles=handles,frameon=False,ncols=5,loc='lower left',
                   bbox_to_anchor=(.10,.024),fontsize=9.1,columnspacing=1.3,handlelength=1.5)
        fig.text(.105,.012,t['hist_note'],fontsize=8.9,color=UNAVAILABLE)
        fig.savefig(pdf, facecolor="white")
        plt.close(fig)


def render(scn_dir, pdf):
    """Build all three panels from results recomputed by src.scn.run."""
    scn_dir, pdf = Path(scn_dir), Path(pdf)
    with (scn_dir / "baseline_summary.csv").open(encoding="utf-8", newline="") as stream:
        rows = [{**{key: int(line[key]) for key in KEYS}, "recording": line["recording"],
                 "times": [], "current": [], "persistent": []} for line in csv.DictReader(stream)]
    by_recording = {row["recording"]: row for row in rows}
    with (scn_dir / "trajectories.csv").open(encoding="utf-8", newline="") as stream:
        for line in csv.DictReader(stream):
            row = by_recording[line["recording"]]
            row["times"].append(float(line["time_after_wash_h"]))
            row["current"].append(int(line["initial_current"]))
            row["persistent"].append(int(line["persistent"]))
    for row in rows:
        np.testing.assert_array_equal(row["times"], np.arange(24, 121))
        assert row["persistent"][-1] == row["continuous"]
    pdf.parent.mkdir(parents=True, exist_ok=True)
    history_figure(rows, pdf)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scn-dir", type=Path, default=Path("results/scn"))
    parser.add_argument("--output", type=Path, default=Path("results/figures/figure5.pdf"))
    args = parser.parse_args()
    render(args.scn_dir, args.output)
