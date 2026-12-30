; Setup wizard that lets an installed LanePulse train on an NVIDIA GPU (Inno Setup 6).
; LanePulse-Setup carries the processor-only PyTorch: the CUDA build is about 3 GB and does not fit next to everything
; else in one Setup (4.2 GB at most). This one carries the CUDA build of the same PyTorch version and runs
; install-gpu-training.ps1, which puts it into LanePulse, checks that PyTorch then sees the GPU, and keeps it for every
; later LanePulse update. It can be removed on its own (the processor-only build comes back). Nothing is downloaded.
;
; Built by .github/workflows/bundle.yml:
;   iscc /DGpuDir=<folder with wheels\, gpu.json, SHA256SUMS, install-gpu-training.ps1> /DAppVersion=<version> /DOutDir=<folder> packaging\gpu-training.iss

#ifndef GpuDir
  #error Pass /DGpuDir=<GPU training folder>
#endif
#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef OutDir
  #define OutDir "dist"
#endif
; LanePulse's own Setup (setup.iss): its uninstall entry says where it is installed.
#define LanePulseKey "Software\Microsoft\Windows\CurrentVersion\Uninstall\{6C1E3F0A-7A51-4E0B-9C8E-1F2B7D9A4E21}_is1"

[Setup]
AppId={{E7C3A1D5-92B4-4C6F-8E1A-3D5B7F9C2A61}
AppName=LanePulse GPU training
AppVersion={#AppVersion}
AppVerName=LanePulse GPU training {#AppVersion}
DefaultDirName={code:LanePulseDir}
UsePreviousAppDir=no
DisableDirPage=yes
DisableProgramGroupPage=yes
CreateUninstallRegKey=yes
Uninstallable=yes
PrivilegesRequired=lowest
OutputDir={#OutDir}
OutputBaseFilename=LanePulse-GPU-Training-{#AppVersion}
; The wheels are zip files already: compressing them again takes long and gains nothing.
Compression=none
SolidCompression=no
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayName=LanePulse GPU training
SetupIconFile=lanepulse.ico
SetupLogging=yes

[Files]
Source: "{#GpuDir}\*"; DestDir: "{tmp}\gpu-training"; Flags: recursesubdirs createallsubdirs ignoreversion
; Kept for the uninstall.
Source: "{#GpuDir}\install-gpu-training.ps1"; DestDir: "{app}"; Flags: ignoreversion

[UninstallRun]
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\install-gpu-training.ps1"" -Target ""{app}"" -Uninstall"; Flags: runhidden waituntilterminated; RunOnceId: "RemoveGpuTraining"

[UninstallDelete]
Type: files; Name: "{app}\install-gpu-training.ps1"

[Code]
var
  Failed: Boolean;

function LanePulseDir(Param: String): String;
begin
  if RegQueryStringValue(HKCU, '{#LanePulseKey}', 'InstallLocation', Result) and (Result <> '') then
    Result := RemoveBackslashUnlessRoot(Result)
  else
    Result := ExpandConstant('{localappdata}\TrafficWorkbench');
end;

function InitializeSetup: Boolean;
begin
  Result := FileExists(LanePulseDir('') + '\current.txt');
  if not Result then
    SuppressibleMsgBox('LanePulse is not installed on this computer for this user.' + #13#10 + #13#10 +
      'Install LanePulse first (LanePulse-Setup), then run this again.', mbError, MB_OK, IDOK);
end;

function Quote(S: String): String;
begin
  StringChangeEx(S, '''', '''''', True);
  Result := '''' + S + '''';
end;

procedure RunInstaller;
var
  Log, Cmd, Problem: String;
  Reason: AnsiString;
  Code: Integer;
begin
  ForceDirectories(ExpandConstant('{app}\logs'));
  Log := ExpandConstant('{app}\logs\install-gpu-training.log');
  Problem := ExpandConstant('{app}\logs\install-gpu-training-problem.txt');
  DeleteFile(Problem);
  Cmd := '$env:PSModulePath=[Environment]::GetEnvironmentVariable(''PSModulePath'',''Machine''); ' +
    '$ErrorActionPreference=''Stop''; try { & ' + Quote(ExpandConstant('{tmp}\gpu-training\install-gpu-training.ps1')) +
    ' -Target ' + Quote(ExpandConstant('{app}')) + ' -From ' + Quote(ExpandConstant('{tmp}\gpu-training')) +
    ' *>&1 | Out-File -Encoding utf8 ' + Quote(Log) + '; exit 0 } catch { $_ | Out-File -Append -Encoding utf8 ' + Quote(Log) +
    '; [IO.File]::WriteAllText(' + Quote(Problem) + ', $_.Exception.Message); exit 1 }';
  WizardForm.StatusLabel.Caption := 'Installing PyTorch for the NVIDIA GPU and checking that it sees the card. This takes a few minutes...';
  WizardForm.ProgressGauge.Style := npbstMarquee;
  try
    if not Exec('powershell.exe', '-NoProfile -ExecutionPolicy Bypass -Command "' + Cmd + '"', '',
                SW_HIDE, ewWaitUntilTerminated, Code) then
      Code := -1;
  finally
    WizardForm.ProgressGauge.Style := npbstNormal;
  end;
  if Code <> 0 then
  begin
    if LoadStringFromFile(Problem, Reason) and (Trim(String(Reason)) <> '') then
      Reason := #13#10 + #13#10 + 'Reason: ' + Reason
    else
      Reason := '';
    SuppressibleMsgBox('LanePulse still trains on the processor (code ' + IntToStr(Code) + ').' + String(Reason) + #13#10 + #13#10 +
      'Details are in:' + #13#10 + Log + #13#10 + #13#10 + 'LanePulse itself is unchanged and keeps working.', mbError, MB_OK, IDOK);
    Failed := True;
  end;
end;

function GetCustomSetupExitCode: Integer;
begin
  if Failed then Result := 1 else Result := 0;
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then RunInstaller;
end;

procedure CurPageChanged(CurPageID: Integer);
begin
  if CurPageID = wpFinished then
  begin
    if Failed then
      WizardForm.FinishedLabel.Caption := 'LanePulse still trains on the processor. Details are in ' +
        ExpandConstant('{app}\logs\install-gpu-training.log') + '.'
    else
      WizardForm.FinishedLabel.Caption := 'LanePulse now trains on the NVIDIA GPU. Restart LanePulse if it is running ' +
        '(close its window and open it again). LanePulse updates keep this.';
  end;
end;
