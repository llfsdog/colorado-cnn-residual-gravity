%% GrafLab (no GUI), load-data (point) mode, EIGEN-6C4, WGS84, ellipsoidal coordinates.
% Environment variables:
%   GL_IN    input file: lat(deg) lon(deg, 0..360) height(m)  [ellipsoidal-coordinate input as for the stations]
%   GL_OUT   output path without suffix (GrafLab adds .txt / _Report.txt / .mat)
%   GL_FUN   GrafLab functional code (17 = Gravity_sa [mGal], 22 = Height_anomaly_ell [m])
%   GL_NMAX  maximum degree (2159 for 17, 2190 for 22, as for the stations)
%   GL_GGM   path of the EIGEN-6C4 coefficient file (eigen-6c4.gfc, from ICGEM)
% GrafLab.m (Bucha and Janak, 2013) must be on the MATLAB path; the settings match those used
% for the station values.
in_file = getenv('GL_IN');
out_path = getenv('GL_OUT');
Functional = str2double(getenv('GL_FUN'));
nmax = str2double(getenv('GL_NMAX'));
if exist([out_path '.txt'], 'file'); error('output exists: %s', out_path); end

GM   = 3986004.415E+8;
R    = 6378137;
nmin = 0;
use_nmax_GGM = 0;
ellipsoid = 2;   % WGS84
GGM_path = getenv('GL_GGM');
coord = 0;       % ellipsoidal
point_type = 1;  % load data

xx = load(in_file);
lat_min = min(xx(:,1)) - 0.05; lat_max = max(xx(:,1)) + 0.05;
lon_min = min(xx(:,2)) - 0.05; lon_max = max(xx(:,2)) + 0.05;
lat_step = 5/60; lon_step = 5/60;
fprintf('points=%d fun=%d nmax=%d in=%s\n', size(xx,1), Functional, nmax, in_file);

Functional_or_Commission = 0;
fnALFs = 3;      % extended-range arithmetic
DTM_path = '';
Export_data_txt = 1; Export_report = 1; Export_data_mat = 0; Display_data = 0;
Graphic_format = []; Colormap = []; Number_of_colors = []; DPI = []; Status_bar = 1;

t0 = tic;
GrafLab('OK', GM, R, nmin, nmax, use_nmax_GGM, ellipsoid, GGM_path, coord, ...
    point_type, lat_min, lat_step, lat_max + 1e-5, lon_min, lon_step, lon_max + 1e-5, ...
    1, in_file, 1, 1, 1, out_path, Functional_or_Commission, Functional, ...
    fnALFs, DTM_path, Export_data_txt, Export_report, Export_data_mat, Display_data, ...
    Graphic_format, Colormap, Number_of_colors, DPI, Status_bar);
fprintf('GRAFLAB_DONE %s %.1f s\n', out_path, toc(t0));
