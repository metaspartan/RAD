#ifndef MyAppVersion
  #define MyAppVersion "0.35.0"
#endif
#ifndef SourceDir
  #define SourceDir "..\..\dist\rad-win-installer"
#endif
#ifndef OutputDir
  #define OutputDir "..\..\dist"
#endif

[Setup]
AppId={{8F6C3B4E-7D2A-4D7E-A28E-93E5C21B4D91}
AppName=RAD
AppVersion={#MyAppVersion}
AppPublisher=metaspartan
AppPublisherURL=https://github.com/metaspartan/RAD
AppSupportURL=https://github.com/metaspartan/RAD/issues
DefaultDirName={autopf}\RAD
DefaultGroupName=RAD
DisableProgramGroupPage=yes
LicenseFile=..\..\LICENSE
OutputDir={#OutputDir}
OutputBaseFilename=rad-{#MyAppVersion}-windows-x86_64-setup
Compression=lzma2/max
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
ChangesEnvironment=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
WizardStyle=modern

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Types]
Name: "full"; Description: "Full installation (Universal auto-detect CUDA + ROCm)"
Name: "cuda"; Description: "NVIDIA CUDA only"
Name: "rocm"; Description: "AMD ROCm HIP only"
Name: "custom"; Description: "Custom installation"; Flags: iscustom

[Components]
Name: "core"; Description: "RAD CLI and Server (rad.exe)"; Types: full cuda rocm custom; Flags: fixed
Name: "cuda"; Description: "NVIDIA CUDA Backend (lib\cuda\rad_ops.dll)"; Types: full cuda
Name: "rocm"; Description: "AMD ROCm HIP Backend (lib\rocm\rad_ops.dll)"; Types: full rocm

[Tasks]
Name: "addpath"; Description: "Add RAD to PATH environment variable"; GroupDescription: "System integration:"; Flags: checkedonce

[Files]
Source: "{#SourceDir}\rad.exe"; DestDir: "{app}"; Components: core; Flags: ignoreversion
Source: "{#SourceDir}\README.md"; DestDir: "{app}"; Components: core; Flags: ignoreversion
Source: "{#SourceDir}\LICENSE"; DestDir: "{app}"; Components: core; Flags: ignoreversion
Source: "{#SourceDir}\lib\cuda\rad_ops.dll"; DestDir: "{app}\lib\cuda"; Components: cuda; Flags: ignoreversion skipifsourcedoesntexist
Source: "{#SourceDir}\lib\rocm\rad_ops.dll"; DestDir: "{app}\lib\rocm"; Components: rocm; Flags: ignoreversion skipifsourcedoesntexist

[Icons]
Name: "{group}\RAD Shell"; Filename: "{cmd}"; Parameters: "/k cd /d ""{app}"" && rad --help"; WorkingDir: "{app}"
Name: "{group}\Uninstall RAD"; Filename: "{uninstallexe}"

[Code]
procedure AddToPath(NewPath: string);
var
  OrigPath: string;
  RootKey: Integer;
  SubKey: string;
begin
  if IsAdminInstallMode then begin
    RootKey := HKEY_LOCAL_MACHINE;
    SubKey := 'SYSTEM\CurrentControlSet\Control\Session Manager\Environment';
  end else begin
    RootKey := HKEY_CURRENT_USER;
    SubKey := 'Environment';
  end;
  if not RegQueryStringValue(RootKey, SubKey, 'Path', OrigPath) then
    OrigPath := '';
  if Pos(';' + Uppercase(NewPath) + ';', ';' + Uppercase(OrigPath) + ';') > 0 then
    exit;
  if (OrigPath <> '') and (OrigPath[Length(OrigPath)] <> ';') then
    OrigPath := OrigPath + ';';
  OrigPath := OrigPath + NewPath;
  RegWriteExpandStringValue(RootKey, SubKey, 'Path', OrigPath);
end;

procedure RemoveFromPath(OldPath: string);
var
  OrigPath, UpperOrig, UpperOld: string;
  P, RootKey: Integer;
  SubKey: string;
begin
  if IsAdminInstallMode then begin
    RootKey := HKEY_LOCAL_MACHINE;
    SubKey := 'SYSTEM\CurrentControlSet\Control\Session Manager\Environment';
  end else begin
    RootKey := HKEY_CURRENT_USER;
    SubKey := 'Environment';
  end;
  if not RegQueryStringValue(RootKey, SubKey, 'Path', OrigPath) then
    exit;
  UpperOrig := ';' + Uppercase(OrigPath) + ';';
  UpperOld := ';' + Uppercase(OldPath) + ';';
  P := Pos(UpperOld, UpperOrig);
  if P > 0 then begin
    Delete(OrigPath, P, Length(OldPath) + 1);
    if (Length(OrigPath) > 0) and (OrigPath[Length(OrigPath)] = ';') then
      Delete(OrigPath, Length(OrigPath), 1);
    RegWriteExpandStringValue(RootKey, SubKey, 'Path', OrigPath);
  end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if (CurStep = ssPostInstall) and WizardIsTaskSelected('addpath') then
    AddToPath(ExpandConstant('{app}'));
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usPostUninstall then
    RemoveFromPath(ExpandConstant('{app}'));
end;
