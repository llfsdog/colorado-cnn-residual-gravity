#!/usr/bin/env python3
"""Cache invariant interpolants in an isolated copy; retain equations and grids."""
from pathlib import Path
import difflib
import hashlib
import json
import numpy as np
import pandas as pd

from settings import ROOT as root, DATA, SPLITS, CODE, INPUTS, REDUCTION, GGM_DATA, GRAFLAB, TGF
source = TGF / 'TC_GUI.m'
original = source.read_text()
text = original.replace('function TC_GUI (', 'function TC_GUI_cached (', 1)
start = text.index('            if itype==103 | itype==104 | itype==4')
marker = text.index('% compute all xi, eta and dg', start)
end = text.rfind('\n', start, marker)+1
block = text[start:end]
constructors = [
    ("F=griddedInterpolant(xt',yt',zt','cubic');", 'h2=F(lon2,lat2);', 'Ht', 'h2=Ht(lon2,lat2);'),
    ("F=griddedInterpolant(xt',yt',zt_ref','cubic');", 'ref_2=F(lon2,lat2);', 'Rt', 'ref_2=Rt(lon2,lat2);'),
    ("F=griddedInterpolant(xt',yt',e_t','cubic');", 'e_2=F(lon2,lat2);', 'Et', 'e_2=Et(lon2,lat2);'),
    ("F=griddedInterpolant(x2',y2',z2','cubic');", 'h3=F(lon3,lat3);', 'Hc', 'h3=Hc(lon3,lat3);'),
    ("F=griddedInterpolant(x2',y2',z2_ref','cubic');", 'ref3=F(lon3,lat3);', 'Rc', 'ref3=Rc(lon3,lat3);'),
    ("F=griddedInterpolant(x2',y2',e_c','cubic');", 'e3=F(lon3,lat3);', 'Ec', 'e3=Ec(lon3,lat3);')]
hoist = '                % Cached invariant interpolants; original coordinates, values and cubic method.\n'
hoist += '                cached_lon=x1(1,:); cached_lat=y1(:,1); cached_nrows=size(x1,1);\n'
hoist += '                if r3>r2\n'
for expr, use, name, replacement in constructors[:3]:
    assert block.count(expr)==1 and block.count(use)==1
    hoist += '                    '+expr.replace('F=',name+'=')+'\n'
hoist += '                end\n                if extend_x4>extend_x3 && extend_y4>extend_y3\n'
for expr, use, name, replacement in constructors[3:]:
    assert block.count(expr)==1 and block.count(use)==1
    hoist += '                    '+expr.replace('F=',name+'=')+'\n'
hoist += '                end\n'
for expr, use, name, replacement in constructors:
    block = block.replace(expr, '% Invariant interpolant constructed before the station loop.', 1)
    block = block.replace(use, replacement, 1)
dense = 'n=find(x1<=lon+extend_x2 & x1>=lon-extend_x2 & y1<=lat+extend_y2 & y1>=lat-extend_y2);'
assert block.count(dense)==1
indexed = (
    'col_idx=find(cached_lon<=lon+extend_x2 & cached_lon>=lon-extend_x2);\n'
    '                    row_idx=find(cached_lat<=lat+extend_y2 & cached_lat>=lat-extend_y2);\n'
    "                    n=reshape(row_idx(:)+(col_idx(:)'-1)*cached_nrows,[],1);\n"
    '                    if i<=4\n'
    '                        dense_n=find(x1<=lon+extend_x2 & x1>=lon-extend_x2 & y1<=lat+extend_y2 & y1>=lat-extend_y2);\n'
    "                        assert(isequal(n,dense_n),'Separable-grid indices differ from dense predicate');\n"
    '                    end')
block = block.replace(dense,indexed,1)
needle = '                for i=1:size_com\n'
assert block.count(needle)==1
block = block.replace(needle, hoist+needle, 1)
needle2 = '                end\n                 V=V1+V2+V3+Vm+V11+V4;'
assert block.count(needle2)==1
block = block.replace(needle2,
    "                    if mod(i,50)==0 || i==size_com\n"
    "                        fprintf('[cached RTM] %d/%d points; %.1f seconds\\n', i, size_com, etime(clock,t1));\n"
    "                    end\n"+needle2, 1)
text = text[:start]+block+text[end:]
dest = root / 'cached_tgf/TC_GUI_cached.m'
dest.parent.mkdir(exist_ok=True)
dest.write_text(text)
(root / 'audit/cached_tgf.diff').write_text(''.join(difflib.unified_diff(original.splitlines(True), text.splitlines(True),
    fromfile=str(source), tofile=str(dest))))
(root / 'audit/cached_tgf_provenance.json').write_text(json.dumps(dict(
    source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    derived=str(dest), derived_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
    changes=['Rename entry point', 'Construct six fixed griddedInterpolant objects once per call',
             'Reuse unchanged cubic interpolants at identical query points',
             'Evaluate the same inclusive rectangle predicate on the meshgrid axes and form identical column-major linear indices',
             'Assert exact agreement with dense indices at the first four points of each call', 'Progress logging'],
    required_validation='Compare native and cached engines at both baseline and changed heights before production use'),indent=2))

d = pd.read_csv(root / 'outputs/subset_inputs.csv').set_index('row_index')
choices = [d.H_original.idxmin(), d.H_original.idxmax(), d.roughness.idxmax(), d.delta_H_navd88.abs().idxmax()]
pilot = list(dict.fromkeys(choices))
for i in d.index:
    if len(pilot)>=4:break
    if i not in pilot:pilot.append(i)
pilot = d.loc[pilot]
def pts(part, height):
    return np.column_stack([part.index.values+1,part.longitude,part.latitude,part[height]])
p = np.vstack([pts(pilot,'H_original'),pts(pilot,'H_navd88_in_EGM96')])
np.savetxt(root/'points/cache_pilot.dat', p, fmt=['%d','%.9f','%.9f','%.9f'])
np.savetxt(root/'points/cache_pilot_expected_rtm.dat',pilot.rtm_baseline.values,fmt='%.12f')
# Preserve the 64 baseline checks from the existing chunk design.
checks = pd.concat([d.loc[np.loadtxt(root/f'points/rows_{i}.txt',dtype=int)[:8]] for i in range(8)])
p = np.vstack([pts(checks,'H_original'),pts(d,'H_navd88_in_EGM96')])
np.savetxt(root/'points/rtm_cached_full.dat',p,fmt=['%d','%.9f','%.9f','%.9f'])
print('Isolated cached implementation and equivalence-test points prepared.')
