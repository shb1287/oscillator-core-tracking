"""Circular extrema and elder-rule prominence; exported without numerical changes."""
import numpy as np
TWOPI = 2 * np.pi
TOLERANCES = dict(numerical_height_abs=5e-7, grid_main_prominence=1e-3)

def angle(u,g):return float((u/g*TWOPI)%TWOPI-np.pi)


def extrema(f):
 """Max/min plateaus, midpoint coordinate and first directed run vertex."""
 f=np.asarray(f,float);g=len(f)
 if not np.isfinite(f).all():raise ValueError('Finite density required')
 starts=np.flatnonzero(f!=np.roll(f,1))
 if not len(starts):return [],[],True
 runs=[]
 for j,s in enumerate(starts):
  length=int((starts[(j+1)%len(starts)]-s)%g)
  runs.append((int(s),length,float(f[s])))
 high=[];low=[]
 for j,(s,n,h) in enumerate(runs):
  before=runs[j-1][2];after=runs[(j+1)%len(runs)][2]
  d=dict(index=s,position_index=float((s+(n-1)/2)%g),position_rad=angle(s+(n-1)/2,g),
   height=h,plateau_vertices=n,plateau=True if n>1 else False,plateau_width_rad=float(max(0,n-1)*TWOPI/g),
   plateau_crosses_seam=bool(s+n>g))
  if h>before and h>after:high.append(d)
  elif h<before and h<after:low.append(d)
 high.sort(key=lambda x:x['index']);low.sort(key=lambda x:x['index'])
 return high,low,False


def _tree(f,peaks,valleys):
 g=len(f);m=len(peaks);nodes=[];parents=list(range(m));current={};elder=list(range(m));deaths={};tieflags={}
 def find(x):
  while parents[x]!=x:parents[x]=parents[parents[x]];x=parents[x]
  return x
 for j,p in enumerate(peaks):
  nid=f'B{len(nodes)+1:03d}';current[j]=nid
  nodes.append(dict(branch_id=nid,node_kind='mode_birth',birth_level=p['height'],merge_level=None,parent_id='',child_ids='',
   enclosed_modes=p['mode_id'],mode_count=1,representative_peak_index=p['index'],equal_height_event=False))
 if m:
  edges=[]
  for j,p in enumerate(peaks):
   end=peaks[(j+1)%m]['index'];ar=(p['index']+np.arange((end-p['index'])%g+1))%g
   if m==1:ar=np.arange(g)
   hh=float(np.min(f[ar]));edges.append((hh,j,(j+1)%m))
  for level in sorted({e[0] for e in edges},reverse=True):
   involved=[e for e in edges if e[0]==level];adj={}
   for _,a,b in involved:
    a=find(a);b=find(b)
    if a!=b:adj.setdefault(a,set()).add(b);adj.setdefault(b,set()).add(a)
   seen=set()
   for seed in sorted(adj):
    if seed in seen:continue
    todo=[seed];group=[];seen.add(seed)
    while todo:
     v=todo.pop();group.append(v)
     for w in adj[v]:
      if w not in seen:seen.add(w);todo.append(w)
    if len(group)<2:continue
    leads=[elder[v] for v in group];win=min(leads,key=lambda a:(-peaks[a]['height'],peaks[a]['index']))
    tied=sum(peaks[a]['height']==peaks[win]['height'] for a in leads)>1
    for a in leads:
     if a!=win:deaths[a]=level;tieflags[a]=tied
    child=sorted(current[v] for v in group);mods=[]
    for n in nodes:
     if n['branch_id'] in child:
      n['parent_id']=f'B{len(nodes)+1:03d}';n['merge_level']=level;mods.extend(n['enclosed_modes'].split(';'))
    nid=f'B{len(nodes)+1:03d}'
    nodes.append(dict(branch_id=nid,node_kind='component_merge',birth_level=level,merge_level=None,parent_id='',child_ids=';'.join(child),
     enclosed_modes=';'.join(sorted(mods)),mode_count=len(mods),representative_peak_index=peaks[win]['index'],equal_height_event=bool(len(involved)>1 or tied)))
    base=min(group)
    for v in group:parents[v]=base
    current[base]=nid;elder[base]=win
  top=current[find(0)];win=elder[find(0)];deaths[win]=float(f.min());tieflags[win]=sum(p['height']==peaks[win]['height'] for p in peaks)>1
  for n in nodes:
   if n['branch_id']==top:n['parent_id']='ROOT';n['merge_level']=float(f.min())
 else:top='';win=-1
 nodes.append(dict(branch_id='ROOT',node_kind='full_circle_root',birth_level=float(f.min()),merge_level=float('-inf'),parent_id='',child_ids=top,
  enclosed_modes=';'.join(p['mode_id'] for p in peaks),mode_count=m,representative_peak_index=0,equal_height_event=not m))
 for j,p in enumerate(peaks):
  p['branch_merge_level']=float(deaths[j]);p['prominence']=float(p['height']-deaths[j]);p['elder_equal_height_ambiguous']=bool(tieflags[j]);p['global_survivor']=j==win
  p['structural_first_merge_level']=float(next(n['merge_level'] for n in nodes if n['branch_id']==f'B{j+1:03d}'))
  p['numerically_unresolved']=bool(p['prominence']<=TOLERANCES['numerical_height_abs'])
  p['grid_main_feature']=bool(p['prominence']>TOLERANCES['grid_main_prominence'])
 return nodes


