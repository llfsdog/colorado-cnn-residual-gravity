% Paired height sensitivity: original GrafLab and TC_GUI numerical engines.
% Inputs and cached terrain rasters are read-only; outputs are isolated.
clear;
close all;
maxNumCompThreads(1);
root = getenv('CRG_HEIGHT_RESULTS');
assert(~isempty(root), 'Set CRG_HEIGHT_RESULTS');
cache = getenv('RTM_CACHE_DIR');
assert(~isempty(cache), 'Set RTM_CACHE_DIR');
glab = getenv('GRAFLAB_DIR');
assert(~isempty(glab), 'Set GRAFLAB_DIR');
chunk = str2double(getenv('SLURM_ARRAY_TASK_ID'));
if isnan(chunk), error('SLURM_ARRAY_TASK_ID must be set'); end
outdir = fullfile(root, 'outputs', sprintf('chunk_%d', chunk));
if ~exist(outdir, 'dir'), mkdir(outdir); end
cd(outdir);
addpath(glab);
addpath(getenv('TGF_DIR'), '-begin');

%% GGM: three matched groups, at unchanged horizontal coordinates.
coords = fullfile(root, 'points', sprintf('ggm_%d.dat', chunk));
p = load(coords);
prefix = fullfile(outdir, 'ggm_all');
if exist([prefix '.txt'], 'file'), error('Refusing to overwrite existing GGM result'); end
fprintf('HEIGHT_SENSITIVITY chunk=%d GGM_start n=%d\n', chunk, size(p,1));
tggm = tic;
GrafLab('OK', 3986004.415E+8, 6378137, 0, 2159, 0, 2, ...
    getenv('GL_GGM'), 0, 1, ...
    min(p(:,1))-.05, 5/60, max(p(:,1))+.05001, ...
    min(p(:,2))-.05, 5/60, max(p(:,2))+.05001, ...
    1, coords, 1, 1, 1, prefix, 0, [17], 3, '', 1, 1, 1, 0, [], [], [], [], 0);
fprintf('HEIGHT_SENSITIVITY GGM_complete seconds=%.3f\n', toc(tggm));
clear p;

%% RTM: cached DEM/REF binaries were made by the production orthoH driver.
% TC_GUI reads these files. It only writes ComPoints and its output/report.
% Avoid regenerating/regridding terrain, preserving exactly the old window.
pp = load(fullfile(root, 'points', sprintf('rtm_%d.dat', chunk)));
com = [(1:size(pp,1))', pp(:,3), pp(:,2), pp(:,4)];
compath = fullfile(outdir, 'ComPoints.bin');
fid = fopen(compath, 'w');
assert(fid >= 0);
fwrite(fid, com, 'double', 'native');
fclose(fid);

outname = fullfile(outdir, 'rtm_all.dat');
if exist(outname, 'file'), error('Refusing to overwrite existing RTM result'); end
fprintf('HEIGHT_SENSITIVITY RTM_start n=%d cache=%s\n', size(pp,1), cache);
trtm = tic;
TC_GUI('RUN', compath, ...
    fullfile(cache, 'DetailedDEM.bin'), fullfile(cache, 'DetailedREF.bin'), [], ...
    fullfile(cache, 'TessDEM.bin'), fullfile(cache, 'TessREF.bin'), [], ...
    fullfile(cache, 'CoarseDEM.bin'), fullfile(cache, 'CoarseREF.bin'), [], ...
    fullfile(cache, 'GlobalDEM.bin'), fullfile(cache, 'GlobalREF.bin'), ...
    outname, 2, 104, 0, 0, [0 .03 .15 .8], 2.67);
fprintf('HEIGHT_SENSITIVITY RTM_complete seconds=%.3f\n', toc(trtm));
fid = fopen(fullfile(outdir, 'SUCCESS'), 'w');
fprintf(fid, 'chunk=%d\n', chunk);
fclose(fid);
