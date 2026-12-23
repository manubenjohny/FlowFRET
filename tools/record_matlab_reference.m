function record_matlab_reference(programFolder, dataFolder, files, tags, outFile)
%RECORD_MATLAB_REFERENCE  Run the original FlowFRET.m and store its numbers.
%   compare_with_matlab.py checks the Python engine against them.
%
%   programFolder  folder with FlowFRET.m
%   dataFolder     folder with the FCS files
%   files, tags    cell arrays: file names and their categories (Background,
%                  Acceptor, Donor, Dimers, Spurious_FRET, Constructs); three
%                  Constructs or more
%   outFile        for example 'ref.json'
%
%   Example:
%     record_matlab_reference('C:\FlowFRET','C:\data', ...
%       {'Calib_unst.fcs','Calib_ven.fcs','Calib_cer.fcs','Dimers_1.fcs', ...
%        'Dimers_2.fcs','Calib_sp.fcs','A.fcs','B.fcs','C.fcs'}, ...
%       {'Background','Acceptor','Donor','Dimers','Dimers','Spurious_FRET', ...
%        'Constructs','Constructs','Constructs'}, 'ref.json')
global DATASTRUCT
work = tempname; mkdir(work);             % a copy, so the original stays untouched
source = fileread(fullfile(programFolder,'FlowFRET.m'));
source = regexprep(source,'^function FlowFRET\(varargin\)', ...
    'function varargout = FlowFRET(varargin)','once');
source = strrep(source,'    feval(varargin{:});','    [varargout{1:nargout}] = feval(varargin{:});');
fid = fopen(fullfile(work,'FlowFRET.m'),'w'); fwrite(fid,source); fclose(fid);
if exist(fullfile(programFolder,'FlowFRET_Settings.mat'),'file')
    copyfile(fullfile(programFolder,'FlowFRET_Settings.mat'), work);
end
addpath(work); clear FlowFRET
set(0,'DefaultFigureVisible','off');
restore = onCleanup(@() cleanup(work));
rng(1);                                   % the automatic gates use random k-means
files = cellfun(@(f) fullfile(dataFolder,f), files, 'uni', 0);
O = struct(); O.files = files; O.tags = tags;

FlowFRET();
for t = unique(tags,'stable')
    k = 0; names = {};
    for i = find(strcmp(tags,t{1}))
        e = FlowFRET('loadOneFile', files{i}); k = k+1;
        if k == 1, DATASTRUCT.(t{1}).File = e; else, DATASTRUCT.(t{1}).File(k) = e; end
        [~,names{k}] = fileparts(files{i});
    end
    set(DATASTRUCT.Handles.(t{1}).FileList,'String',names,'Value',1);
end
O.settings = DATASTRUCT.SETTINGS;
H = DATASTRUCT.Handles;
current = @() FlowFRET('getPARAMETERS',H);
allTags = {'Background','Acceptor','Donor','Dimers','Spurious_FRET','Constructs'};

% Automatic gate of each file, then the consensus gate
set(H.Constructs.FileList,'Value',1); set(H.Ax(1),'UserData','Constructs');
FlowFRET('OpenGatingWindow'); GF = DATASTRUCT.Handles.GateFig;
for t = allTags
    for k = 1:numel(DATASTRUCT.(t{1}).File)
        GH = get(GF,'UserData'); GH.Tag = t{1}; GH.Idx = k; set(GF,'UserData',GH);
        for j = 1:3, FlowFRET('GatingAutoROI',j,true); end
        O.auto.(t{1}){k} = {DATASTRUCT.(t{1}).File(k).Gating.ROI.Edge};
    end
end
C = FlowFRET('computeConsensusGates',allTags); O.consensus = C;
for t = allTags
    for k = 1:numel(DATASTRUCT.(t{1}).File)
        for j = 1:3
            DATASTRUCT.(t{1}).File(k).Gating.ROI(j).Edge.X = C(j).X;
            DATASTRUCT.(t{1}).File(k).Gating.ROI(j).Edge.Y = C(j).Y;
        end
        FlowFRET('applyGatingToFile',t{1},k);
        O.nkept.(t{1})(k) = sum(DATASTRUCT.(t{1}).File(k).Gating.Mask);
    end
end

% Calibration, with every combination of its two options
FlowFRET('SetupBackground',1);
O.BG = DATASTRUCT.PARAMETERS.BG; O.mask = DATASTRUCT.MASKPARAMS;
for robust = [true false]
    for med = [true false]
        ratios(robust, med);
        n = sprintf('r%dm%d',robust,med); P = DATASTRUCT.PARAMETERS;
        O.cal.(n) = struct('RA1',P.RA1,'RD1',P.RD1,'RD2',P.RD2,'in',current());
        FlowFRET('SetupDimers',1); O.cal.(n).out = current();
    end
end
ratios(true, true); FlowFRET('SetupDimers',1);
O.spur.in = current(); FlowFRET('SetupSpurious',1); P = DATASTRUCT.PARAMETERS;
O.spur.RD1 = P.RD1; O.spur.EASlope = P.EASlope; O.spur.EDSlope = P.EDSlope;
FlowFRET('SetupDimers',1); FlowFRET('SetupSpurious',1,1);
O.final = current();

% Fits: every mode, with single options and with all of them
opts = [0 0 0 0; 1 0 0 0; 0 1 0 0; 0 0 1 0; 0 0 0 1; 1 1 1 1];
modes = {'Free Fit','Kd Only','Emax Only'};
fp0 = DATASTRUCT.Constructs.File(1).FitParams; n = 0;
for i = 1:3
    for m = 1:3
        for q = 1:size(opts,1)
            if i > 1 && q > 1 && q < 6, continue, end
            o = opts(q,:) > 0; n = n+1;
            opt = struct('JointKd',o(1),'LogKd',o(2),'BalancedWeights',o(3), ...
                'CleanCells',o(4),'EWindowLo',-0.2,'EWindowHi',1);
            DATASTRUCT.Constructs.File(i).FitParams = fp0; tic;
            [ok,msg,out] = FlowFRET('fitOneConstruct',i,O.final,modes{m},[],opt);
            O.fit(n) = struct('i',i,'mode',modes{m},'opt',double(o),'ok',ok,'msg',msg, ...
                'out',out,'CI',DATASTRUCT.Constructs.File(i).FitParams.CI,'t',toc);
        end
    end
end
fid = fopen(outFile,'w'); fprintf(fid,'%s',jsonencode(O)); fclose(fid);
fprintf('Wrote %s\n', outFile);
end

function cleanup(work)
set(0,'DefaultFigureVisible','on');
rmpath(work);
rmdir(work,'s');
end

function ratios(robust, med)
global DATASTRUCT
DATASTRUCT.SETTINGS.Calib.RobustRatio = robust;
DATASTRUCT.SETTINGS.Calib.DimerMedian = med;
DATASTRUCT.WORKFLOW.bRASet = 0; DATASTRUCT.WORKFLOW.bRDSet = 0;
FlowFRET('SetupRA',1); FlowFRET('SetupRD',1);
end
