% Author RTM driver: supplied orthometric H; source datum unspecified.
% Set CRG_RTM_RESULTS, CRG_DATA, TGF_DIR and SIS_DIR. See docs/REPRODUCING.md.
% Optional RTM_POINTS, RTM_REGION_POINTS, RTM_TAG, RTM_MAX_POINTS, RTM_WORK_DIR, RTM_OUT_DIR.
clear all
close all

%% [orthoH] configuration -------------------------------------------------------------
root_dir = getenv('CRG_RTM_RESULTS');
assert(~isempty(root_dir), 'Set CRG_RTM_RESULTS');
lib_dir = getenv('TGF_DIR');
assert(~isempty(lib_dir), 'Set TGF_DIR');

points_file = getenv('RTM_POINTS');
if isempty(points_file), points_file = fullfile(root_dir, 'points', 'stations_H.txt'); end
region_file = getenv('RTM_REGION_POINTS');
if isempty(region_file), region_file = fullfile(root_dir, 'points', 'stations_H.txt'); end
tag = getenv('RTM_TAG');
if isempty(tag), tag = 'orthoH'; end
max_points = str2double(getenv('RTM_MAX_POINTS'));
if isnan(max_points), max_points = inf; end
work_dir = getenv('RTM_WORK_DIR');
if isempty(work_dir), work_dir = fullfile(root_dir, 'matlab', ['work_' tag]); end
out_dir = getenv('RTM_OUT_DIR');
if isempty(out_dir), out_dir = fullfile(root_dir, 'output'); end
allow_overwrite = strcmp(getenv('RTM_OVERWRITE'), '1');

forbidden = getenv('CRG_DATA');
assert(~isempty(forbidden), 'Set CRG_DATA to the read-only data root');
if strncmp(work_dir, forbidden, length(forbidden)) || strncmp(out_dir, forbidden, length(forbidden))
    error('[orthoH] refusing to write under %s', forbidden);
end
if any(out_dir == '.') || any(tag == '.') || any(tag == '/')
    error('[orthoH] RTM_OUT_DIR/RTM_TAG must not contain ''.'' (TC_GUI cuts outname at the first dot)');
end
if ~exist(fullfile(work_dir, 'COM'), 'dir'), mkdir(fullfile(work_dir, 'COM')); end
if ~exist(fullfile(work_dir, 'DEM_MASS'), 'dir'), mkdir(fullfile(work_dir, 'DEM_MASS')); end
if ~exist(out_dir, 'dir'), mkdir(out_dir); end

addpath(lib_dir, '-begin');   % local copies of TC_GUI, boxmean, getfilename, nansum, Write_DEM, mex
fprintf('[orthoH] TC_GUI resolved to: %s\n', which('TC_GUI'));
fprintf('[orthoH] polyhedron_g_gx resolved to: %s\n', which('polyhedron_g_gx'));
fprintf('[orthoH] points=%s\n[orthoH] region=%s\n[orthoH] tag=%s max_points=%g\n[orthoH] work=%s\n[orthoH] out=%s\n', ...
    points_file, region_file, tag, max_points, work_dir, out_dir);

cd(work_dir)
path=pwd;    % = work_dir; same role as in the original script

%% computation point
xx = load(points_file);                     % row_id lon lat height ('%' lines are comments)
if isfinite(max_points)
    xx = xx(1:min(size(xx,1), max_points), :);
end
n = size(xx,1);
row_id  = xx(:,1); %#ok<NASGU>
com_lon = xx(:,2);
com_lat = xx(:,3);
com_h   = xx(:,4);                          % [orthoH] orthometric H for the production run
ix = com_lon > 180;  com_lon(ix) = com_lon(ix) - 360;
N = (1:n)';
fprintf('[orthoH] %d points; height range %.2f .. %.2f m\n', n, min(com_h), max(com_h));

ComPoints = strcat(path,'/COM/','ComPoints.bin');
com=[N(:) com_lat(:) com_lon(:) com_h(:)]; % N, lat, lon, height
fid = fopen(ComPoints,'w');
fwrite(fid,com,'double','native');
fclose(fid)

%% parameter definitation  (identical to test_GUI_YM_Pl.m)
ikind = 2;  % 2 = RTM gravitational field
itype = 104; %104 geoid height, Dovs and gravity anomaly
idensity = 0;  % constant density
rzones = [0.00, 0.03, 0.15, 0.8];  % zone radii [deg]
e = 2.67; % density g/cm^3
path=pwd;
vstpar='RUN'
CoarseDensity =[];
MassDensity =[];
TessDensity=[];
flag_earth1=1; %#ok<NASGU> (unused in the original as well)

% [orthoH] DEM window from the region file (identical integers for subset and full runs)
rr = load(region_file);
reg_lon = rr(:,2); reg_lon(reg_lon > 180) = reg_lon(reg_lon > 180) - 360;
reg_lat = rr(:,3);
minlon1=floor(min(reg_lon));
maxlon1=ceil(max(reg_lon));
minlat1=floor(min(reg_lat));
maxlat1=ceil(max(reg_lat));
clear rr reg_lon reg_lat
if min(com_lon) < minlon1 || max(com_lon) > maxlon1 || min(com_lat) < minlat1 || max(com_lat) > maxlat1
    error('[orthoH] computation points fall outside the region window');
end

cd(path)
filename=getfilename(minlat1,minlon1);                     % e.g. W110N35_dg.dat
filename = strrep(filename, '_dg.dat', ['_dg_' tag '.dat']); % [orthoH] W110N35_dg_<tag>.dat
outname=strcat(out_dir,'/',filename);
if exist(outname, 'file') && ~allow_overwrite
    error('[orthoH] %s exists; set RTM_OVERWRITE=1 to overwrite', outname);
end
fprintf('[orthoH] output file: %s\n', outname);
dot_pos = find(outname=='.');
if ~isempty(dot_pos) && dot_pos(1) > 1
    output_report=outname(1:(dot_pos(1)-1));
else
    output_report=outname;
end
output_report=strcat(output_report,'_report.txt');
fid=fopen(output_report,'w');
p='=========================    TC_GUI project report   =========================';
formatSpec='%s\n';
fprintf(fid,formatSpec,p);
fprintf(fid,'\n');
fprintf(fid,'%30s','Generating_data:');
fprintf(fid,'%14s\n',datestr(now,1));
fprintf(fid,'%30s','Product_type:');
if ikind==1
    fprintf(fid,'%35s\n','topographic gravitational field');
else if ikind==2
        fprintf(fid,'%26s\n','RTM gravitational field');
     end
end
fprintf(fid,'%30s','Functional:');
fprintf(fid,'%9s %d %s\n','itype=',itype,'(please refer to handbook)');
fprintf(fid,'%30s','Four zones radius [deg]:');
fprintf(fid,'%7.2f, %7.2f, %7.2f, %7.2f\n',rzones);
fprintf(fid,'\n');
p='----------------------  computation point information  -----------------------';
formatSpec='%s\n';
fprintf(fid,formatSpec,p);
fprintf(fid,'\n');
fprintf(fid,'%30s%10.4f\n','comlat_min:',minlat1);
fprintf(fid,'%30s%10.4f\n','comlat_max:',maxlat1);
fprintf(fid,'%30s%10.4f\n','comlon_min:',minlon1);
fprintf(fid,'%30s%10.4f\n','comlon_max:',maxlon1);
fprintf(fid,'\n');
fclose(fid)
% (TC_GUI re-creates this report with 'w' and appends run information)

%% DEM -- read DEM  (read-only access to the SIS database, as in the original)
cd(getenv('SIS_DIR'))
set(0,'DefaultAxesFontSize',20);
set(0,'DefaultAxesLineWidth',1.2);
set(0,'DefaultLineLineWidth',1.2);

pathSIS = fullfile(getenv('SIS_DIR'), 'DEMs_Earth');
addpath(fullfile(getenv('SIS_DIR'), 'DEMs_Earth'))
B1=max(rzones);
R1=3;
res_lon=R1/3600;
res_lat=R1/3600;

minlon=minlon1;
maxlon=maxlon1;
minlat=minlat1;
maxlat=maxlat1;

minlon1=floor(minlon)-B1-0.1;   maxlon1=floor(maxlon)+1+B1+0.1;
minlat1=floor(minlat)-B1-0.1;   maxlat1=floor(maxlat)+1+B1+0.1;

facX=R1/3; facY=R1/3; method     = 'linear'; sea        = 0   %
curr_dir = pwd

dem_name='MERIT_2017R1';
[x1,y1,z1] = dem2017YM_MERIT_R1(dem_name,    minlon1,maxlon1,minlat1,maxlat1,facX,facY,pathSIS,sea,method);

%% REF
ref_name='MERIT_2160';
[x1_ref,y1_ref,z1_ref] = dem2017YM_MERIT_R1(ref_name,    minlon1,maxlon1,minlat1,maxlat1,facX,facY,pathSIS,sea,method);
H_REF = interp2(x1_ref,y1_ref,z1_ref,x1,y1,'cubic'); % cubic interpolation
z1_ref=H_REF;

n=find(z1==0);
z1_ref(n)=0;


%% coarse DEM by box mean (point-mass zone)
cd(path)       % path of boxmean function (now on the path via lib_dir)
sf=20;                          % smoothing factor
res_lat2=sf*res_lat;
res_lon2=sf*res_lon;
x2=boxmean(x1,sf);
y2=boxmean(y1,sf);
z2=boxmean(z1,sf);
z2_ref=boxmean(z1_ref,sf);

%%
r3=max(rzones(1:3));
r2=max(rzones(1:2));

%detailed DEM xd yd zd
n1=(B1-(r3+0.1))/R1*3600
n2p=floor((maxlat+(r3+0.1)-min(y1(:)))/R1*3600);
n2l=floor((maxlon+(r3+0.1)-min(x1(:)))/R1*3600);
xd=x1(n1:n2p,n1:n2l);
yd=y1(n1:n2p,n1:n2l);
zd=z1(n1:n2p,n1:n2l);
zd_ref=z1_ref(n1:n2p,n1:n2l);


% tess_DEM
cd(path)
res_lat_tess=res_lat;
res_lon_tess=res_lon;

Rt=R1;
n1=(B1-(r3+0.1))/Rt*3600;
n2p=floor((maxlat+(r3+0.1)-min(y1(:)))/Rt*3600);
n2l=floor((maxlon+(r3+0.1)-min(x1(:)))/Rt*3600);
x1=x1(n1:n2p,n1:n2l);
y1=y1(n1:n2p,n1:n2l);
z1=z1(n1:n2p,n1:n2l);
z1_ref=z1_ref(n1:n2p,n1:n2l);



DetailedDEM = strcat(path,'/DEM_MASS/','DetailedDEM.bin');
DetailedREF = strcat(path,'/DEM_MASS/','DetailedREF.bin');
TessDEM = strcat(path,'/DEM_MASS/','TessDEM.bin');
TessREF = strcat(path,'/DEM_MASS/','TessREF.bin');
CoarseDEM = strcat(path,'/DEM_MASS/','CoarseDEM.bin');
CoarseREF = strcat(path,'/DEM_MASS/','CoarseREF.bin');
GlobalDEM= strcat(path,'/DEM_MASS/','GlobalDEM.bin');   % not used for ikind=2 (never opened)
GlobalREF= strcat(path,'/DEM_MASS/','GlobalREF.bin');   % not used for ikind=2 (never opened)


path_DEM=strcat(path,'/DEM_MASS');
cd(path_DEM)
miny=min(yd(:));
maxy=max(yd(:));
minx=min(xd(:));
maxx=max(xd(:));
Write_DEM(miny,maxy,minx,maxx,res_lat,res_lon,zd,DetailedDEM);
Write_DEM(miny,maxy,minx,maxx,res_lat,res_lon,zd_ref,DetailedREF);


miny=min(y1(:));
maxy=max(y1(:));
minx=min(x1(:));
maxx=max(x1(:));
Write_DEM(miny,maxy,minx,maxx,res_lat_tess,res_lon_tess,z1,TessDEM);
Write_DEM(miny,maxy,minx,maxx,res_lat_tess,res_lon_tess,z1_ref,TessREF);


miny=min(y2(:));
maxy=max(y2(:));
minx=min(x2(:));
maxx=max(x2(:));
Write_DEM(miny,maxy,minx,maxx,res_lat2,res_lon2,z2,CoarseDEM);
Write_DEM(miny,maxy,minx,maxx,res_lat2,res_lon2,z2_ref,CoarseREF);


cd(path)
flag_earth=0;
t_start = tic;
TC_GUI(vstpar,ComPoints, DetailedDEM, DetailedREF, MassDensity, TessDEM, TessREF, TessDensity,CoarseDEM, CoarseREF, CoarseDensity,GlobalDEM,GlobalREF, outname,ikind, itype,idensity, flag_earth, rzones, e);
fprintf('[orthoH] TC_GUI finished in %.2f h; output %s\n', toc(t_start)/3600, outname);
