% Validate reuse of fixed interpolation objects, then compute the same RTM points.
clear;
close all;
threads = str2double(getenv('SLURM_CPUS_PER_TASK'));
if isnan(threads), threads=1; end
maxNumCompThreads(threads);
setenv('OMP_NUM_THREADS',sprintf('%d',threads));
setenv('MKL_NUM_THREADS',sprintf('%d',threads));
setenv('OPENBLAS_NUM_THREADS',sprintf('%d',threads));
root = getenv('CRG_HEIGHT_RESULTS');
assert(~isempty(root), 'Set CRG_HEIGHT_RESULTS');
cache = getenv('RTM_CACHE_DIR');
assert(~isempty(cache), 'Set RTM_CACHE_DIR');
addpath(getenv('TGF_DIR'),'-begin');
addpath(fullfile(root,'cached_tgf'),'-begin');
out=fullfile(root,'outputs','cached_rtm');
if ~exist(out,'dir'), mkdir(out); end
cd(out);

demargs={fullfile(cache,'DetailedDEM.bin'),fullfile(cache,'DetailedREF.bin'),[], ...
    fullfile(cache,'TessDEM.bin'),fullfile(cache,'TessREF.bin'),[], ...
    fullfile(cache,'CoarseDEM.bin'),fullfile(cache,'CoarseREF.bin'),[], ...
    fullfile(cache,'GlobalDEM.bin'),fullfile(cache,'GlobalREF.bin')};
settings={2,104,0,0,[0,.03,.15,.8],2.67};
p=load(fullfile(root,'points','cache_pilot.dat'));
com=[(1:size(p,1))',p(:,3),p(:,2),p(:,4)];
comfile=fullfile(out,'pilot_points.bin');
fid=fopen(comfile,'w'); fwrite(fid,com,'double','native'); fclose(fid);
native=fullfile(out,'pilot_native.dat');
fast=fullfile(out,'pilot_cached.dat');
assert(~exist(native,'file') && ~exist(fast,'file'),'Refusing to overwrite pilot results');
fprintf('CACHE_VALIDATION native_start n=%d threads=%d\n',size(p,1),threads);
tt=tic;
TC_GUI('RUN',comfile,demargs{:},native,settings{:});
native_seconds=toc(tt);
fprintf('CACHE_VALIDATION native_done seconds=%.3f\n',native_seconds);
tt=tic;
TC_GUI_cached('RUN',comfile,demargs{:},fast,settings{:});
cached_seconds=toc(tt);
a=load(native); b=load(fast);
err=max(abs(a(:)-b(:)));
expected=load(fullfile(root,'points','cache_pilot_expected_rtm.dat'));
baseline_err=max(abs(a(1:4,7)-expected));
assert(err<2e-5,'Cached interpolation failed equivalence check');
assert(baseline_err<2e-5,'Native pilot failed original-baseline check');
check=struct('n_pilot',size(p,1),'n_baseline',4,'n_changed_height',4, ...
    'max_abs_difference_all_output_columns',err,'baseline_max_error_mGal',baseline_err, ...
    'native_seconds',native_seconds,'cached_seconds',cached_seconds,'threads',threads);
fid=fopen(fullfile(root,'audit','cached_equivalence.json'),'w');
fprintf(fid,'%s\n',jsonencode(check)); fclose(fid);
fprintf('CACHE_VALIDATION PASSED maxdiff=%.12g baseline_error=%.12g\n',err,baseline_err);

p=load(fullfile(root,'points','rtm_cached_full.dat'));
com=[(1:size(p,1))',p(:,3),p(:,2),p(:,4)];
comfile=fullfile(out,'full_points.bin');
fid=fopen(comfile,'w'); fwrite(fid,com,'double','native'); fclose(fid);
result=fullfile(out,'rtm_all.dat');
assert(~exist(result,'file'),'Refusing to overwrite full RTM result');
fprintf('CACHED_RTM full_start n=%d\n',size(p,1));
tt=tic;
TC_GUI_cached('RUN',comfile,demargs{:},result,settings{:});
fprintf('CACHED_RTM full_done seconds=%.3f\n',toc(tt));
fid=fopen(fullfile(out,'SUCCESS'),'w'); fprintf(fid,'validated cached interpolation\n'); fclose(fid);
