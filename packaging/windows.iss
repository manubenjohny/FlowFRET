; Setup program for Windows, from the folder that PyInstaller made:
;   iscc /DVersion=1.0.0 packaging\windows.iss
; Installs for the current user, without administrator rights. For all users: /ALLUSERS

#ifndef Version
  #error Give the version: /DVersion=1.0.0
#endif

[Setup]
; Never change AppId: it is how an update finds the installed program
AppId={{600200B4-7E49-4AFA-BF34-A93A21F4BFA1}
AppName=FlowFRET
AppVersion={#Version}
AppPublisher=Manu Ben-Johny
AppPublisherURL=https://github.com/manubenjohny/FlowFRET
VersionInfoVersion={#Version}
DefaultDirName={autopf}\FlowFRET
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=commandline
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763
DisableProgramGroupPage=yes
DisableReadyPage=yes
WizardStyle=modern
SetupIconFile=icon.ico
UninstallDisplayIcon={app}\FlowFRET.exe
UninstallDisplayName=FlowFRET
ChangesAssociations=yes
CloseApplications=yes
RestartApplications=no
Compression=lzma2
SolidCompression=yes
OutputDir=..\dist
OutputBaseFilename=FlowFRET-Windows-Setup

[Tasks]
Name: desktopicon; Description: "{cm:CreateDesktopIcon}"

[InstallDelete]
; Libraries of an older version must not stay behind
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\dist\FlowFRET\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion
Source: "..\LICENSE"; DestDir: "{app}"; DestName: "LICENSE.txt"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\FlowFRET"; Filename: "{app}\FlowFRET.exe"
Name: "{autodesktop}\FlowFRET"; Filename: "{app}\FlowFRET.exe"; Tasks: desktopicon

[Registry]
; A double click opens a project
Root: HKA; Subkey: "Software\Classes\.ffproj\OpenWithProgids"; ValueType: string; ValueName: "FlowFRET.Project"; ValueData: ""; Flags: uninsdeletevalue uninsdeletekeyifempty
Root: HKA; Subkey: "Software\Classes\FlowFRET.Project"; ValueType: string; ValueData: "FlowFRET project"; Flags: uninsdeletekey
Root: HKA; Subkey: "Software\Classes\FlowFRET.Project\DefaultIcon"; ValueType: string; ValueData: "{app}\FlowFRET.exe,0"
Root: HKA; Subkey: "Software\Classes\FlowFRET.Project\shell\open\command"; ValueType: string; ValueData: """{app}\FlowFRET.exe"" ""%1"""

[Run]
Filename: "{app}\FlowFRET.exe"; Description: "{cm:LaunchProgram,FlowFRET}"; Flags: nowait postinstall skipifsilent
